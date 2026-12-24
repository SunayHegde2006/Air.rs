// Air.rs v2.0.0 — Tree Attention Verification CUDA Kernel
// Target Architecture: NVIDIA Ampere sm_86 (RTX 3060)
// Evaluates K=4 draft candidate tokens in a single forward pass with a 4x4 tree mask
// Uses full head_dim dot-product reduction and numerically stable online softmax.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

#define DRAFT_K 4
#define TREE_BLOCK_SIZE 256
#define TREE_WARPS (TREE_BLOCK_SIZE / 32)
#define MAX_D_PER_THREAD 4  // Supports head_dim up to 1024

__device__ const bool TREE_MASK[4][4] = {
    {true,  false, false, false},
    {true,  true,  false, false},
    {true,  true,  true,  false},
    {true,  true,  true,  true },
};

__device__ __forceinline__ float block_reduce_sum(float val, float* s_warp, int warp_id, int lane_id) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    if (lane_id == 0) {
        s_warp[warp_id] = val;
    }
    __syncthreads();

    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < TREE_WARPS; w++) {
        total += s_warp[w];
    }
    __syncthreads();
    return total;
}

extern "C" __global__ void tree_attention_verify_kernel(
    const half* __restrict__ Q_draft,       // [DRAFT_K, head_dim] — draft queries
    const half* __restrict__ K_cache,       // [seq_len, head_dim] — context KV cache
    const half* __restrict__ V_cache,       // [seq_len, head_dim] — context KV cache
    const half* __restrict__ K_draft,       // [DRAFT_K, head_dim] — draft KV cache
    const half* __restrict__ V_draft,       // [DRAFT_K, head_dim] — draft KV cache
    half* __restrict__ O_verify,            // [DRAFT_K, head_dim] — verified attention output
    int seq_len,
    int head_dim
) {
    const int draft_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    if (draft_idx >= DRAFT_K || head_dim <= 0) return;

    __shared__ float s_warp[TREE_WARPS];
    const float scale = rsqrtf((float)head_dim);

    float q_reg[MAX_D_PER_THREAD];
    float acc_o[MAX_D_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < MAX_D_PER_THREAD; i++) {
        int d = tid + i * TREE_BLOCK_SIZE;
        q_reg[i] = (d < head_dim) ? __half2float(__ldg(&Q_draft[draft_idx * head_dim + d])) : 0.0f;
        acc_o[i] = 0.0f;
    }

    float m_prev = -1e20f;
    float l_prev = 0.0f;

    // Step 1: Attend over full historical KV cache
    for (int t = 0; t < seq_len; ++t) {
        float partial_dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_D_PER_THREAD; i++) {
            int d = tid + i * TREE_BLOCK_SIZE;
            if (d < head_dim) {
                partial_dot += q_reg[i] * __half2float(__ldg(&K_cache[t * head_dim + d]));
            }
        }
        // Handle head_dim > 1024 if ever passed
        for (int d = tid + MAX_D_PER_THREAD * TREE_BLOCK_SIZE; d < head_dim; d += TREE_BLOCK_SIZE) {
            partial_dot += __half2float(__ldg(&Q_draft[draft_idx * head_dim + d])) *
                           __half2float(__ldg(&K_cache[t * head_dim + d]));
        }

        float dot = block_reduce_sum(partial_dot, s_warp, warp_id, lane_id);
        float score = dot * scale;

        float m_curr = fmaxf(m_prev, score);
        float alpha = (l_prev > 0.0f) ? expf(m_prev - m_curr) : 0.0f;
        float p_val = expf(score - m_curr);
        l_prev = l_prev * alpha + p_val;
        m_prev = m_curr;

        #pragma unroll
        for (int i = 0; i < MAX_D_PER_THREAD; i++) {
            int d = tid + i * TREE_BLOCK_SIZE;
            if (d < head_dim) {
                float v_val = __half2float(__ldg(&V_cache[t * head_dim + d]));
                acc_o[i] = acc_o[i] * alpha + p_val * v_val;
            }
        }
    }

    // Step 2: Attend over preceding draft tokens according to 4x4 tree mask
    for (int prev = 0; prev <= draft_idx; ++prev) {
        if (!TREE_MASK[draft_idx][prev]) continue;

        float partial_dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_D_PER_THREAD; i++) {
            int d = tid + i * TREE_BLOCK_SIZE;
            if (d < head_dim) {
                partial_dot += q_reg[i] * __half2float(__ldg(&K_draft[prev * head_dim + d]));
            }
        }
        for (int d = tid + MAX_D_PER_THREAD * TREE_BLOCK_SIZE; d < head_dim; d += TREE_BLOCK_SIZE) {
            partial_dot += __half2float(__ldg(&Q_draft[draft_idx * head_dim + d])) *
                           __half2float(__ldg(&K_draft[prev * head_dim + d]));
        }

        float dot = block_reduce_sum(partial_dot, s_warp, warp_id, lane_id);
        float score = dot * scale;

        float m_curr = fmaxf(m_prev, score);
        float alpha = (l_prev > 0.0f) ? expf(m_prev - m_curr) : 0.0f;
        float p_val = expf(score - m_curr);
        l_prev = l_prev * alpha + p_val;
        m_prev = m_curr;

        #pragma unroll
        for (int i = 0; i < MAX_D_PER_THREAD; i++) {
            int d = tid + i * TREE_BLOCK_SIZE;
            if (d < head_dim) {
                float v_val = __half2float(__ldg(&V_draft[prev * head_dim + d]));
                acc_o[i] = acc_o[i] * alpha + p_val * v_val;
            }
        }
    }

    // Step 3: Write normalized attention response
    #pragma unroll
    for (int i = 0; i < MAX_D_PER_THREAD; i++) {
        int d = tid + i * TREE_BLOCK_SIZE;
        if (d < head_dim) {
            float final_out = (l_prev > 0.0f) ? (acc_o[i] / l_prev) : 0.0f;
            O_verify[draft_idx * head_dim + d] = __float2half(final_out);
        }
    }
}

extern "C" void launch_tree_attention_verify(
    const half* Q_draft,
    const half* K_cache,
    const half* V_cache,
    const half* K_draft,
    const half* V_draft,
    half* O_verify,
    int seq_len,
    int head_dim,
    cudaStream_t stream
) {
    if (head_dim <= 0) return;
    dim3 grid(DRAFT_K);
    dim3 block(TREE_BLOCK_SIZE);
    tree_attention_verify_kernel<<<grid, block, 0, stream>>>(
        Q_draft, K_cache, V_cache, K_draft, V_draft, O_verify, seq_len, head_dim
    );
}
