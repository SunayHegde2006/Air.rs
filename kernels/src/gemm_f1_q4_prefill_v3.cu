// kernels/src/gemm_f1_q4_prefill_v3.cu
// Air.rs Tensor Core Q4 Prefill GEMM v3 (sm_86 RTX 3060 / compute_80 portable PTX)
// Fixes v2: BLOCK_SIZE=256 (8 warps = WARPS_M * WARPS_N), full K-loop, all 8 N-tiles,
// and exact PTX ISA mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 fragment mapping.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define TILE_M 64
#define TILE_N 128
#define TILE_K 32
#define WARPS_M 4
#define WARPS_N 2
#define BLOCK_SIZE 256

__device__ __forceinline__ unsigned pack_half2(half lo, half hi) {
    half2 h = __halves2half2(lo, hi);
    return *reinterpret_cast<unsigned*>(&h);
}

__global__ void __launch_bounds__(BLOCK_SIZE, 4)
gemm_f1_q4_prefill_v3(
    const half* __restrict__ A,
    const uint8_t* __restrict__ B_packed,
    const half* __restrict__ B_scales,
    const half* __restrict__ B_mins,
    half* __restrict__ C,
    const int M, const int N, const int K
) {
    __shared__ half sA[TILE_M][TILE_K + 1];
    __shared__ half sB[TILE_K][TILE_N + 1];

    const int bm = blockIdx.y * TILE_M;
    const int bn = blockIdx.x * TILE_N;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp % WARPS_M;
    const int wn = warp / WARPS_M;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;

    const int packed_stride = (K + 1) >> 1;
    const int scale_stride = (K + 31) >> 5;

    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            acc[i][j] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < K; k0 += TILE_K) {
        // Cooperative load of A tile [TILE_M, TILE_K] into sA[64][33]
        #pragma unroll
        for (int idx = tid; idx < TILE_M * TILE_K; idx += BLOCK_SIZE) {
            int lm = idx / TILE_K;
            int lk = idx % TILE_K;
            int gm = bm + lm;
            int gk = k0 + lk;
            sA[lm][lk] = (gm < M && gk < K) ? __ldg(&A[gm * K + gk]) : __float2half(0.0f);
        }

        // Cooperative Q4 dequantization of B tile [TILE_N, TILE_K] transposed into sB[32][129]
        #pragma unroll
        for (int idx = tid; idx < TILE_K * TILE_N; idx += BLOCK_SIZE) {
            int lk = idx / TILE_N;
            int ln = idx % TILE_N;
            int gn = bn + ln;
            int gk = k0 + lk;
            if (gn < N && gk < K) {
                uint8_t byte_val = __ldg(&B_packed[gn * packed_stride + (gk >> 1)]);
                int q = (gk & 1) ? ((byte_val >> 4) & 0x0F) : (byte_val & 0x0F);
                int si = gn * scale_stride + (gk >> 5);
                half sc = __ldg(&B_scales[si]);
                half mn = (B_mins != nullptr) ? __ldg(&B_mins[si]) : __float2half(0.0f);
                sB[lk][ln] = __hadd(__hmul(__int2half_rn(q), sc), mn);
            } else {
                sB[lk][ln] = __float2half(0.0f);
            }
        }

        __syncthreads();

        const int a_row0 = wm * 16 + group_id;
        const int a_row1 = a_row0 + 8;

        #pragma unroll
        for (int kk = 0; kk < TILE_K; kk += 16) {
            const int a_col0 = kk + tid_in_group * 2;
            const int a_col1 = a_col0 + 8;

            unsigned a_frag[4];
            a_frag[0] = pack_half2(sA[a_row0][a_col0], sA[a_row0][a_col0 + 1]);
            a_frag[1] = pack_half2(sA[a_row1][a_col0], sA[a_row1][a_col0 + 1]);
            a_frag[2] = pack_half2(sA[a_row0][a_col1], sA[a_row0][a_col1 + 1]);
            a_frag[3] = pack_half2(sA[a_row1][a_col1], sA[a_row1][a_col1 + 1]);

            const int b_k0 = kk + tid_in_group * 2;
            const int b_k1 = b_k0 + 8;

            #pragma unroll
            for (int nn = 0; nn < 64; nn += 8) {
                const int b_col = wn * 64 + nn + group_id;
                unsigned b_frag[2];
                b_frag[0] = pack_half2(sB[b_k0][b_col], sB[b_k0 + 1][b_col]);
                b_frag[1] = pack_half2(sB[b_k1][b_col], sB[b_k1 + 1][b_col]);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(acc[nn >> 3][0]), "+f"(acc[nn >> 3][1]),
                      "+f"(acc[nn >> 3][2]), "+f"(acc[nn >> 3][3])
                    : "r"(a_frag[0]), "r"(a_frag[1]),
                      "r"(a_frag[2]), "r"(a_frag[3]),
                      "r"(b_frag[0]), "r"(b_frag[1])
                );
            }
        }

        __syncthreads();
    }

    const int c_row0 = bm + wm * 16 + group_id;
    const int c_row1 = c_row0 + 8;
    const int c_col_base = bn + wn * 64 + tid_in_group * 2;

    #pragma unroll
    for (int t = 0; t < 8; t++) {
        int c_col = c_col_base + t * 8;
        if (c_row0 < M) {
            if (c_col < N)     C[c_row0 * N + c_col]     = __float2half(acc[t][0]);
            if (c_col + 1 < N) C[c_row0 * N + c_col + 1] = __float2half(acc[t][1]);
        }
        if (c_row1 < M) {
            if (c_col < N)     C[c_row1 * N + c_col]     = __float2half(acc[t][2]);
            if (c_col + 1 < N) C[c_row1 * N + c_col + 1] = __float2half(acc[t][3]);
        }
    }
}

extern "C" void launch_gemm_f1_q4_prefill_v3(
    const void* A, const void* B_packed, const void* B_scales,
    const void* B_mins, void* C, int M, int N, int K, cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 grid((N + TILE_N - 1) / TILE_N, (M + TILE_M - 1) / TILE_M);
    dim3 block(BLOCK_SIZE);
    gemm_f1_q4_prefill_v3<<<grid, block, 0, stream>>>(
        (const half*)A, (const uint8_t*)B_packed,
        (const half*)B_scales, (const half*)B_mins,
        (half*)C, M, N, K
    );
}
