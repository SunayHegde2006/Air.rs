// Air.rs Register-File KV Cache CUDA Kernel (NOVEL OPTIMIZATION 7.4)
// Target: NVIDIA RTX 3060 12GB (sm_86)
// Loads KV chunks into thread registers and reduces full HEAD_DIM dot product across 4 warps.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define REG_CHUNK 32
#define HEAD_DIM 128

__global__ void register_kv_attention_kernel(
    const half* __restrict__ K, // [seq_len, HEAD_DIM]
    const half* __restrict__ V, // [seq_len, HEAD_DIM]
    const half* __restrict__ Q, // [HEAD_DIM]
    half* __restrict__ O,       // [HEAD_DIM]
    const int seq_len,
    const float sm_scale
) {
    const int tid = threadIdx.x; // 0..127 (4 warps)
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    __shared__ float s_warp[4];

    const float q_val = (tid < HEAD_DIM) ? __half2float(__ldg(&Q[tid])) : 0.0f;
    float m_prev = -1e20f;
    float l_prev = 0.0f;
    float acc_o = 0.0f;

    half k_reg[REG_CHUNK];
    half v_reg[REG_CHUNK];

    for (int t_base = 0; t_base < seq_len; t_base += REG_CHUNK) {
        // Load a chunk of REG_CHUNK tokens into thread registers once
        #pragma unroll
        for (int i = 0; i < REG_CHUNK; i++) {
            int t = t_base + i;
            if (t < seq_len && tid < HEAD_DIM) {
                k_reg[i] = __ldg(&K[t * HEAD_DIM + tid]);
                v_reg[i] = __ldg(&V[t * HEAD_DIM + tid]);
            } else {
                k_reg[i] = __float2half(0.0f);
                v_reg[i] = __float2half(0.0f);
            }
        }

        // Compute attention exclusively from register-cached K/V
        for (int i = 0; i < REG_CHUNK && (t_base + i) < seq_len; i++) {
            float partial_dot = q_val * __half2float(k_reg[i]);

            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                partial_dot += __shfl_xor_sync(0xffffffff, partial_dot, mask);
            }
            if (lane_id == 0 && warp_id < 4) {
                s_warp[warp_id] = partial_dot;
            }
            __syncthreads();

            float full_dot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
            float score = full_dot * sm_scale;

            float m_curr = fmaxf(m_prev, score);
            float alpha = (l_prev > 0.0f) ? expf(m_prev - m_curr) : 0.0f;
            float p_val = expf(score - m_curr);

            l_prev = l_prev * alpha + p_val;
            acc_o = acc_o * alpha + p_val * __half2float(v_reg[i]);
            m_prev = m_curr;

            __syncthreads();
        }
    }

    if (tid < HEAD_DIM) {
        O[tid] = (l_prev > 0.0f) ? __float2half(acc_o / l_prev) : __float2half(0.0f);
    }
}

extern "C" {
    void launch_register_kv_attention(
        const void* K, const void* V, const void* Q, void* O,
        int seq_len, float sm_scale, cudaStream_t stream
    ) {
        dim3 grid(1);
        dim3 block(HEAD_DIM);
        register_kv_attention_kernel<<<grid, block, 0, stream>>>(
            (const half*)K, (const half*)V, (const half*)Q, (half*)O,
            seq_len, sm_scale
        );
    }
}
