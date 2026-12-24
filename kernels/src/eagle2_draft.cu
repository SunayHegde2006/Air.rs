// Air.rs v2.0.0 — EAGLE-2 Autoregressive Drafter CUDA Kernel
// Target Architecture: NVIDIA Ampere sm_86 (RTX 3060)
// Full hidden_dim projection, full vocab_size dot-product argmax + exact softmax probability.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

#define DRAFT_K 4
#define EAGLE_BLOCK_SIZE 256
#define EAGLE_WARPS (EAGLE_BLOCK_SIZE / 32)
#define MAX_SMEM_HIDDEN 8192

extern "C" __global__ void eagle2_draft_kernel(
    const half* __restrict__ target_hidden,   // [hidden_dim] hidden state from target model
    const half* __restrict__ eagle_proj_w,    // [hidden_dim, hidden_dim] projection matrix
    const half* __restrict__ eagle_lm_head,   // [vocab_size, hidden_dim] LM head weights
    int32_t* __restrict__ draft_tokens,       // [DRAFT_K] output draft tokens
    float* __restrict__ draft_probs,          // [DRAFT_K] output draft probabilities
    int hidden_dim,
    int vocab_size
) {
    __shared__ float s_h[MAX_SMEM_HIDDEN];
    __shared__ float s_warp_max[EAGLE_WARPS];
    __shared__ float s_warp_sum[EAGLE_WARPS];
    __shared__ int s_warp_tok[EAGLE_WARPS];
    __shared__ float s_warp_norm[EAGLE_WARPS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int eff_hidden = (hidden_dim < MAX_SMEM_HIDDEN) ? hidden_dim : MAX_SMEM_HIDDEN;

    if (hidden_dim <= 0 || vocab_size <= 0) return;

    // Step 1: Project full target hidden state: h_pred = eagle_proj_w * target_hidden
    for (int col = tid; col < eff_hidden; col += EAGLE_BLOCK_SIZE) {
        float accum = 0.0f;
        const half* w_row = eagle_proj_w + (size_t)col * (size_t)hidden_dim;
        for (int k = 0; k < hidden_dim; ++k) {
            accum += __half2float(__ldg(&target_hidden[k])) * __half2float(__ldg(&w_row[k]));
        }
        s_h[col] = accum;
    }
    __syncthreads();

    // Step 2: Autoregressive drafting loop for K=4 tokens over full vocab_size
    for (int step = 0; step < DRAFT_K; ++step) {
        float local_max = -1e30f;
        float local_sum = 0.0f;
        int local_best = 0;

        for (int v = tid; v < vocab_size; v += EAGLE_BLOCK_SIZE) {
            const half* lm_row = eagle_lm_head + (size_t)v * (size_t)hidden_dim;
            float logit = 0.0f;
            for (int d = 0; d < eff_hidden; ++d) {
                logit += s_h[d] * __half2float(__ldg(&lm_row[d]));
            }

            if (logit > local_max) {
                float scale = (local_sum > 0.0f) ? expf(local_max - logit) : 0.0f;
                local_sum = local_sum * scale + 1.0f;
                local_max = logit;
                local_best = v;
            } else {
                local_sum += expf(logit - local_max);
            }
        }

        // Warp-level online softmax + argmax reduction
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float other_max = __shfl_xor_sync(0xffffffff, local_max, mask);
            float other_sum = __shfl_xor_sync(0xffffffff, local_sum, mask);
            int other_tok = __shfl_xor_sync(0xffffffff, local_best, mask);

            if (other_sum > 0.0f) {
                float new_max = fmaxf(local_max, other_max);
                float my_scale = (local_sum > 0.0f) ? expf(local_max - new_max) : 0.0f;
                float ot_scale = expf(other_max - new_max);
                local_sum = local_sum * my_scale + other_sum * ot_scale;
                if (other_max > local_max || (other_max == local_max && other_tok < local_best)) {
                    local_best = other_tok;
                }
                local_max = new_max;
            }
        }

        if (lane_id == 0) {
            s_warp_max[warp_id] = local_max;
            s_warp_sum[warp_id] = local_sum;
            s_warp_tok[warp_id] = local_best;
        }
        __syncthreads();

        // Block-level merge across 8 warps
        if (tid == 0) {
            float g_max = -1e30f;
            float g_sum = 0.0f;
            int g_tok = 0;
            for (int w = 0; w < EAGLE_WARPS; w++) {
                if (s_warp_sum[w] > 0.0f) {
                    float new_max = fmaxf(g_max, s_warp_max[w]);
                    float sc_g = (g_sum > 0.0f) ? expf(g_max - new_max) : 0.0f;
                    float sc_w = expf(s_warp_max[w] - new_max);
                    g_sum = g_sum * sc_g + s_warp_sum[w] * sc_w;
                    if (s_warp_max[w] > g_max || (s_warp_max[w] == g_max && s_warp_tok[w] < g_tok)) {
                        g_tok = s_warp_tok[w];
                    }
                    g_max = new_max;
                }
            }
            draft_tokens[step] = (int32_t)g_tok;
            draft_probs[step] = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
            s_warp_tok[0] = g_tok;
        }
        __syncthreads();

        // Recurrent hidden state update for next draft step using selected token embedding + RMSNorm
        if (step + 1 < DRAFT_K) {
            int best_tok = s_warp_tok[0];
            const half* tok_emb = eagle_lm_head + (size_t)best_tok * (size_t)hidden_dim;
            float sq_sum = 0.0f;
            for (int d = tid; d < eff_hidden; d += EAGLE_BLOCK_SIZE) {
                float updated = s_h[d] + __half2float(__ldg(&tok_emb[d]));
                s_h[d] = updated;
                sq_sum += updated * updated;
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                sq_sum += __shfl_xor_sync(0xffffffff, sq_sum, mask);
            }
            if (lane_id == 0) s_warp_norm[warp_id] = sq_sum;
            __syncthreads();

            float total_sq = 0.0f;
            for (int w = 0; w < EAGLE_WARPS; w++) total_sq += s_warp_norm[w];
            float inv_rms = rsqrtf(total_sq / (float)eff_hidden + 1e-6f);
            for (int d = tid; d < eff_hidden; d += EAGLE_BLOCK_SIZE) {
                s_h[d] *= inv_rms;
            }
            __syncthreads();
        }
    }
}

extern "C" void launch_eagle2_draft(
    const half* target_hidden,
    const half* eagle_proj_w,
    const half* eagle_lm_head,
    int32_t* draft_tokens,
    float* draft_probs,
    int hidden_dim,
    int vocab_size,
    cudaStream_t stream
) {
    if (hidden_dim <= 0 || vocab_size <= 0) return;
    dim3 grid(1);
    dim3 block(EAGLE_BLOCK_SIZE);
    eagle2_draft_kernel<<<grid, block, 0, stream>>>(
        target_hidden, eagle_proj_w, eagle_lm_head,
        draft_tokens, draft_probs, hidden_dim, vocab_size
    );
}
