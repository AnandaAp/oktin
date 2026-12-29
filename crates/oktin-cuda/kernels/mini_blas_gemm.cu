#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#include <cuda_bf16.h>
typedef __nv_bfloat16 mini_bf16_t;
#else
#include <cuda_runtime.h>
#include <stdint.h>
typedef uint16_t mini_bf16_t;
#endif
#include <cuda_runtime.h>
#include <stdint.h>

// Portable BF16 -> FP32 conversion matching oktin_kernels.cu (sm_61+ safe).
static __device__ __forceinline__ float mini_blas_bf16_to_f32(mini_bf16_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat162float(v);
#else
    return __uint_as_float((uint32_t)v << 16);
#endif
}

// Hardware __dp4a helper for Pascal+ (sm_61+); Maxwell/GP100 use the FP32 FFMA prefill path.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
static __device__ __forceinline__ int mini_blas_dp4a(int a, int b, int c) {
    return __dp4a(a, b, c);
}
#endif

// ============================================================================
// Oktin Mini-LLM-BLAS (Clean-Room, Zero cuBLAS)
//
// Q4_G64 layout matches crates/oktin-cuda/kernels/oktin_kernels.cu exactly:
//   - w_q4:     [N, K / 2] uint8_t, 2 symmetric 4-bit weights per byte:
//                 low nibble  = (q0 + 8)      -> even k = 2*j
//                 high nibble = (q1 + 8) << 4 -> odd  k = 2*j + 1
//   - w_scales: [N, K / 64] __nv_bfloat16, 1 BF16 scale per 64 weights
//   - x:        [M, K] float (row-major)
//   - out:      [M, N] float (row-major)
// ============================================================================

// ----------------------------------------------------------------------------
// Regime 3 (M >= 64): Double-buffered tiled prefill GEMM
// Tile: BM=64, BN=64, BK=32, 256 threads (16x16), 4x4 register micro-tile
// Static smem: x_tile[2][32][64] (16 KB) + w_tile[2][32][64] (16 KB) = 32 KB/block
// Fits within default 48 KB smem limit on sm_75+ (including RTX 3050 sm_86).
// ----------------------------------------------------------------------------
static constexpr int PREFILL_BM = 64;
static constexpr int PREFILL_BN = 64;
static constexpr int PREFILL_BK = 32;

__device__ __forceinline__ void load_x_tile_prefill(
    float (&x_tile)[PREFILL_BK][PREFILL_BM],
    const float* __restrict__ x,
    int m0,
    int k0,
    int M,
    int K,
    int tid
) {
    for (int idx = tid; idx < PREFILL_BM * PREFILL_BK; idx += 256) {
        int ml = idx / PREFILL_BK;
        int kl = idx % PREFILL_BK;
        int mg = m0 + ml;
        int kg = k0 + kl;
        x_tile[kl][ml] = (mg < M && kg < K) ? x[(size_t)mg * K + kg] : 0.0f;
    }
}

__device__ __forceinline__ void load_w_bf16_tile_prefill(
    float (&w_tile)[PREFILL_BK][PREFILL_BN],
    const mini_bf16_t* __restrict__ w_bf16,
    int n0,
    int k0,
    int N,
    int K,
    int tid
) {
    for (int idx = tid; idx < PREFILL_BN * PREFILL_BK; idx += 256) {
        int nl = idx / PREFILL_BK;
        int kl = idx % PREFILL_BK;
        int ng = n0 + nl;
        int kg = k0 + kl;
        w_tile[kl][nl] = (ng < N && kg < K)
            ? mini_blas_bf16_to_f32(w_bf16[(size_t)ng * K + kg])
            : 0.0f;
    }
}

__global__ void kernel_mini_blas_bf16_prefill_gemm(
    const mini_bf16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ out,
    int M,
    int N,
    int K
) {
    __shared__ float x_tile[2][PREFILL_BK][PREFILL_BM];
    __shared__ float w_tile[2][PREFILL_BK][PREFILL_BN];

    const int tid = threadIdx.x;
    const int tx = tid & 15;           // 0..15 -> n_base = tx * 4
    const int ty = tid >> 4;           // 0..15 -> m_base = ty * 4

    const int m0 = blockIdx.y * PREFILL_BM;
    const int n0 = blockIdx.x * PREFILL_BN;
    const int m_base = ty * 4;
    const int n_base = tx * 4;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    const int num_tiles = (K + PREFILL_BK - 1) / PREFILL_BK;
    if (num_tiles <= 0) return;

    int cur = 0;
    load_x_tile_prefill(x_tile[cur], x, m0, 0, M, K, tid);
    load_w_bf16_tile_prefill(w_tile[cur], w_bf16, n0, 0, N, K, tid);
    __syncthreads();

    for (int t = 0; t < num_tiles; ++t) {
        int nxt = cur ^ 1;
        if (t + 1 < num_tiles) {
            int k_next = (t + 1) * PREFILL_BK;
            load_x_tile_prefill(x_tile[nxt], x, m0, k_next, M, K, tid);
            load_w_bf16_tile_prefill(w_tile[nxt], w_bf16, n0, k_next, N, K, tid);
        }

        #pragma unroll 8
        for (int k = 0; k < PREFILL_BK; ++k) {
            float a[4];
            float b[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = x_tile[cur][k][m_base + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = w_tile[cur][k][n_base + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
                }
            }
        }

        __syncthreads();
        cur = nxt;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int mg = m0 + m_base + i;
        if (mg < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ng = n0 + n_base + j;
                if (ng < N) {
                    out[(size_t)mg * N + ng] = acc[i][j];
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Regime 3 (DP4A): Double-buffered SMEM-tiled Q4_G64 x Q8_G64 __dp4a prefill GEMM
//
// Matches oktin_quantize_q8_g64_batch & kernel_q4_gemm_dp4a_prefill layout 100%:
//   - w_q4:     [N, K / 2]  uint8_t (low nibble = even k, high nibble = odd k, +8 biased)
//   - w_scales: [N, K / 64] __nv_bfloat16
//   - x_pairs:  [M, K / 8]  int2 (reinterpreted as [M, K / 16] int4)
//   - x_scales: [M, K / 64] float
//   - x_bias:   [M, K / 64] float (-8 * sum(q_x[0..63]) * x_scale)
//   - out:      [M, N]      float
//
// Tile: BM=64, BN=64, BK=64 (1 full Q4_G64 group per K-step), 256 threads (16x16),
// 4x4 register micro-tile. Accumulates all 4 col8 chunks (64 elems) in pure INT32
// via __dp4a before applying ONE fused scale/bias FMA per group.
// Double-buffered smem: ~13.5 KB/block (fits comfortably on sm_75+ including sm_86).
// ----------------------------------------------------------------------------
static constexpr int DP4A_BM = 64;
static constexpr int DP4A_BN = 64;
static constexpr int DP4A_C = 4; // 64 weights / 16 weights per uint2 = 4

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
__device__ __forceinline__ void load_dp4a_x_tile(
    int4 (&s_x)[DP4A_C][DP4A_BM + 1],
    float (&s_xs)[DP4A_BM],
    float (&s_xb)[DP4A_BM],
    const int4* __restrict__ x_i4,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    int m0,
    int g,
    int M,
    int packed_u64,
    int groups_k,
    int tid
) {
    // Load 64 * 4 = 256 int4 vectors (1 per thread)
    int ml = tid >> 2;  // 0..63
    int c = tid & 3;    // 0..3
    int mg = m0 + ml;
    s_x[c][ml] = (mg < M)
        ? __ldg(&x_i4[(size_t)mg * packed_u64 + g * DP4A_C + c])
        : make_int4(0, 0, 0, 0);

    if (tid < DP4A_BM) {
        int m_s = m0 + tid;
        if (m_s < M) {
            size_t xg = (size_t)m_s * groups_k + g;
            s_xs[tid] = __ldg(&x_scales[xg]);
            s_xb[tid] = __ldg(&x_bias[xg]);
        } else {
            s_xs[tid] = 0.0f;
            s_xb[tid] = 0.0f;
        }
    }
}

__device__ __forceinline__ void load_dp4a_w_tile(
    uint2 (&s_w)[DP4A_C][DP4A_BN + 1],
    float (&s_ws)[DP4A_BN],
    const uint2* __restrict__ w_u64,
    const mini_bf16_t* __restrict__ w_scales,
    int n0,
    int g,
    int N,
    int packed_u64,
    int groups_k,
    int tid
) {
    // Load 64 * 4 = 256 uint2 vectors (1 per thread)
    int nl = tid >> 2;  // 0..63
    int c = tid & 3;    // 0..3
    int ng = n0 + nl;
    s_w[c][nl] = (ng < N)
        ? __ldg(&w_u64[(size_t)ng * packed_u64 + g * DP4A_C + c])
        : make_uint2(0u, 0u);

    if (tid < DP4A_BN) {
        int n_s = n0 + tid;
        s_ws[tid] = (n_s < N)
            ? mini_blas_bf16_to_f32(__ldg(&w_scales[(size_t)n_s * groups_k + g]))
            : 0.0f;
    }
}
#endif

__global__ void kernel_mini_blas_q4_dp4a_prefill(
    const uint8_t* __restrict__ w_q4,
    const mini_bf16_t* __restrict__ w_scales,
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    float* __restrict__ out,
    int M,
    int N,
    int K
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    __shared__ int4 s_x[2][DP4A_C][DP4A_BM + 1];
    __shared__ uint2 s_w[2][DP4A_C][DP4A_BN + 1];
    __shared__ float s_xs[2][DP4A_BM];
    __shared__ float s_xb[2][DP4A_BM];
    __shared__ float s_ws[2][DP4A_BN];

    const int tid = threadIdx.x;
    const int tx = tid & 15; // 0..15 -> n_base = tx * 4
    const int ty = tid >> 4; // 0..15 -> m_base = ty * 4

    const int m0 = blockIdx.y * DP4A_BM;
    const int n0 = blockIdx.x * DP4A_BN;
    const int m_base = ty * 4;
    const int n_base = tx * 4;

    const int packed_u64 = K >> 4; // 16 Q4 weights per uint2
    const int groups_k = K >> 6;   // 64 Q4 weights per group
    const uint2* w_u64 = reinterpret_cast<const uint2*>(w_q4);
    const int4* x_i4 = reinterpret_cast<const int4*>(x_pairs);

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    if (groups_k <= 0) return;

    int cur = 0;
    load_dp4a_x_tile(s_x[cur], s_xs[cur], s_xb[cur], x_i4, x_scales, x_bias, m0, 0, M, packed_u64, groups_k, tid);
    load_dp4a_w_tile(s_w[cur], s_ws[cur], w_u64, w_scales, n0, 0, N, packed_u64, groups_k, tid);
    __syncthreads();

    for (int g = 0; g < groups_k; ++g) {
        int nxt = cur ^ 1;
        if (g + 1 < groups_k) {
            load_dp4a_x_tile(s_x[nxt], s_xs[nxt], s_xb[nxt], x_i4, x_scales, x_bias, m0, g + 1, M, packed_u64, groups_k, tid);
            load_dp4a_w_tile(s_w[nxt], s_ws[nxt], w_u64, w_scales, n0, g + 1, N, packed_u64, groups_k, tid);
        }

        int idot[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                idot[i][j] = 0;
            }
        }

        #pragma unroll
        for (int c = 0; c < DP4A_C; ++c) {
            int4 xv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                xv[i] = s_x[cur][c][m_base + i];
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint2 pw = s_w[cur][c][n_base + j];
                int w_lo0 = (int)(pw.x & 0x0F0F0F0Fu);
                int w_hi0 = (int)((pw.x >> 4) & 0x0F0F0F0Fu);
                int w_lo1 = (int)(pw.y & 0x0F0F0F0Fu);
                int w_hi1 = (int)((pw.y >> 4) & 0x0F0F0F0Fu);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int d = mini_blas_dp4a(w_lo0, xv[i].x, idot[i][j]);
                    d = mini_blas_dp4a(w_hi0, xv[i].y, d);
                    d = mini_blas_dp4a(w_lo1, xv[i].z, d);
                    d = mini_blas_dp4a(w_hi1, xv[i].w, d);
                    idot[i][j] = d;
                }
            }
        }

        float xs[4];
        float xb[4];
        float ws[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            xs[i] = s_xs[cur][m_base + i];
            xb[i] = s_xb[cur][m_base + i];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            ws[j] = s_ws[cur][n_base + j];
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = fmaf((float)idot[i][j] * xs[i] + xb[i], ws[j], acc[i][j]);
            }
        }

        __syncthreads();
        cur = nxt;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int mg = m0 + m_base + i;
        if (mg < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ng = n0 + n_base + j;
                if (ng < N) {
                    out[(size_t)mg * N + ng] = acc[i][j];
                }
            }
        }
    }
#else
    // Maxwell/GP100 (sm_50/52/60) lack hardware __dp4a; unpack Q4/INT8 tiles into double-buffered
    // 16-byte-aligned FP32 shared memory and run native FFMA (exact for integer |sum| <= 2^24;
    // max |sum| = 122,880 for K=64) with 1 barrier per BK=16 step and explicit float4 LDS.128 loads.
    // Scales/bias stay prefetched in shared memory (192 reqs/block/group, 4-step window) at 3 blk/SM
    // to avoid the 16x __ldg L1/Tex amplification and zero-headroom 64-reg cap of __launch_bounds__(256,4).
    constexpr int BK_F = 16;
    static_assert(DP4A_BM == 64 && DP4A_BN == 64 && DP4A_C == 4 && BK_F == 16,
                  "sm_50 FFMA float4 LDS.128 indexing assumes 64x64 tile, BK_F=16, DP4A_C=4");
    __shared__ __align__(16) float s_x[2][BK_F][DP4A_BM];
    __shared__ __align__(16) float s_w[2][BK_F][DP4A_BN];
    __shared__ float s_xs[2][DP4A_BM];
    __shared__ float s_xb[2][DP4A_BM];
    __shared__ float s_ws[2][DP4A_BN];

    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int m0 = blockIdx.y * DP4A_BM;
    const int n0 = blockIdx.x * DP4A_BN;
    const int m_base = ty * 4;
    const int n_base = tx * 4;
    const int packed_u64 = K >> 4;
    const int groups_k = K >> 6;
    const int n_steps = groups_k * DP4A_C;
    if (groups_k <= 0) return;

    const uint2* w_u64 = reinterpret_cast<const uint2*>(w_q4);
    const int4* x_i4 = reinterpret_cast<const int4*>(x_pairs);

    auto stage_step = [&](int buf, int step) {
        int g = step >> 2;
        if (tid < DP4A_BM) {
            int ml = tid;
            int mg = m0 + ml;
            int4 xv = (mg < M)
                ? __ldg(&x_i4[(size_t)mg * packed_u64 + step])
                : make_int4(0, 0, 0, 0);
            uint32_t ux0 = (uint32_t)xv.x, uy0 = (uint32_t)xv.y;
            uint32_t ux1 = (uint32_t)xv.z, uy1 = (uint32_t)xv.w;
            s_x[buf][0][ml]  = (float)(int8_t)ux0;
            s_x[buf][1][ml]  = (float)(int8_t)(ux0 >> 8);
            s_x[buf][2][ml]  = (float)(int8_t)(ux0 >> 16);
            s_x[buf][3][ml]  = (float)(int8_t)(ux0 >> 24);
            s_x[buf][4][ml]  = (float)(int8_t)uy0;
            s_x[buf][5][ml]  = (float)(int8_t)(uy0 >> 8);
            s_x[buf][6][ml]  = (float)(int8_t)(uy0 >> 16);
            s_x[buf][7][ml]  = (float)(int8_t)(uy0 >> 24);
            s_x[buf][8][ml]  = (float)(int8_t)ux1;
            s_x[buf][9][ml]  = (float)(int8_t)(ux1 >> 8);
            s_x[buf][10][ml] = (float)(int8_t)(ux1 >> 16);
            s_x[buf][11][ml] = (float)(int8_t)(ux1 >> 24);
            s_x[buf][12][ml] = (float)(int8_t)uy1;
            s_x[buf][13][ml] = (float)(int8_t)(uy1 >> 8);
            s_x[buf][14][ml] = (float)(int8_t)(uy1 >> 16);
            s_x[buf][15][ml] = (float)(int8_t)(uy1 >> 24);
            if ((step & 3) == 0) {
                int sbuf = g & 1;
                if (mg < M) {
                    size_t xg = (size_t)mg * groups_k + g;
                    s_xs[sbuf][ml] = __ldg(&x_scales[xg]);
                    s_xb[sbuf][ml] = __ldg(&x_bias[xg]);
                } else {
                    s_xs[sbuf][ml] = 0.0f;
                    s_xb[sbuf][ml] = 0.0f;
                }
            }
        } else if (tid < DP4A_BM + DP4A_BN) {
            int nl = tid - DP4A_BM;
            int ng = n0 + nl;
            uint2 pw = (ng < N)
                ? __ldg(&w_u64[(size_t)ng * packed_u64 + step])
                : make_uint2(0u, 0u);
            uint32_t lo0 = pw.x & 0x0F0F0F0Fu;
            uint32_t hi0 = (pw.x >> 4) & 0x0F0F0F0Fu;
            uint32_t lo1 = pw.y & 0x0F0F0F0Fu;
            uint32_t hi1 = (pw.y >> 4) & 0x0F0F0F0Fu;
            s_w[buf][0][nl]  = (float)(lo0 & 0xFFu);
            s_w[buf][1][nl]  = (float)((lo0 >> 8) & 0xFFu);
            s_w[buf][2][nl]  = (float)((lo0 >> 16) & 0xFFu);
            s_w[buf][3][nl]  = (float)((lo0 >> 24) & 0xFFu);
            s_w[buf][4][nl]  = (float)(hi0 & 0xFFu);
            s_w[buf][5][nl]  = (float)((hi0 >> 8) & 0xFFu);
            s_w[buf][6][nl]  = (float)((hi0 >> 16) & 0xFFu);
            s_w[buf][7][nl]  = (float)((hi0 >> 24) & 0xFFu);
            s_w[buf][8][nl]  = (float)(lo1 & 0xFFu);
            s_w[buf][9][nl]  = (float)((lo1 >> 8) & 0xFFu);
            s_w[buf][10][nl] = (float)((lo1 >> 16) & 0xFFu);
            s_w[buf][11][nl] = (float)((lo1 >> 24) & 0xFFu);
            s_w[buf][12][nl] = (float)(hi1 & 0xFFu);
            s_w[buf][13][nl] = (float)((hi1 >> 8) & 0xFFu);
            s_w[buf][14][nl] = (float)((hi1 >> 16) & 0xFFu);
            s_w[buf][15][nl] = (float)((hi1 >> 24) & 0xFFu);
            if ((step & 3) == 0) {
                int sbuf = g & 1;
                s_ws[sbuf][nl] = (ng < N)
                    ? mini_blas_bf16_to_f32(__ldg(&w_scales[(size_t)ng * groups_k + g]))
                    : 0.0f;
            }
        }
    };

    float acc[4][4];
    float fdot[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
            fdot[i][j] = 0.0f;
        }
    }

    int cur = 0;
    stage_step(cur, 0);
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        int nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            stage_step(nxt, step + 1);
        }

        #pragma unroll
        for (int k = 0; k < BK_F; ++k) {
            float4 x4 = *reinterpret_cast<const float4*>(&s_x[cur][k][m_base]);
            float4 w4 = *reinterpret_cast<const float4*>(&s_w[cur][k][n_base]);
            fdot[0][0] = fmaf(x4.x, w4.x, fdot[0][0]);
            fdot[0][1] = fmaf(x4.x, w4.y, fdot[0][1]);
            fdot[0][2] = fmaf(x4.x, w4.z, fdot[0][2]);
            fdot[0][3] = fmaf(x4.x, w4.w, fdot[0][3]);
            fdot[1][0] = fmaf(x4.y, w4.x, fdot[1][0]);
            fdot[1][1] = fmaf(x4.y, w4.y, fdot[1][1]);
            fdot[1][2] = fmaf(x4.y, w4.z, fdot[1][2]);
            fdot[1][3] = fmaf(x4.y, w4.w, fdot[1][3]);
            fdot[2][0] = fmaf(x4.z, w4.x, fdot[2][0]);
            fdot[2][1] = fmaf(x4.z, w4.y, fdot[2][1]);
            fdot[2][2] = fmaf(x4.z, w4.z, fdot[2][2]);
            fdot[2][3] = fmaf(x4.z, w4.w, fdot[2][3]);
            fdot[3][0] = fmaf(x4.w, w4.x, fdot[3][0]);
            fdot[3][1] = fmaf(x4.w, w4.y, fdot[3][1]);
            fdot[3][2] = fmaf(x4.w, w4.z, fdot[3][2]);
            fdot[3][3] = fmaf(x4.w, w4.w, fdot[3][3]);
        }

        if ((step & 3) == 3) {
            int sbuf = (step >> 2) & 1;
            float xs[4];
            float xb[4];
            float ws[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                xs[i] = s_xs[sbuf][m_base + i];
                xb[i] = s_xb[sbuf][m_base + i];
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                ws[j] = s_ws[sbuf][n_base + j];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(fdot[i][j] * xs[i] + xb[i], ws[j], acc[i][j]);
                    fdot[i][j] = 0.0f;
                }
            }
        }

        __syncthreads();
        cur = nxt;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int mg = m0 + m_base + i;
        if (mg < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ng = n0 + n_base + j;
                if (ng < N) {
                    out[(size_t)mg * N + ng] = acc[i][j];
                }
            }
        }
    }
#endif
}

extern "C" {

int oktin_mini_blas_bf16_prefill_gemm(
    const void* w_bf16,
    const float* x,
    float* out,
    int M,
    int N,
    int K,
    void* stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (!w_bf16 || !x || !out) return (int)cudaErrorInvalidValue;
    dim3 grid(
        ((unsigned int)N + (unsigned int)PREFILL_BN - 1u) / (unsigned int)PREFILL_BN,
        ((unsigned int)M + (unsigned int)PREFILL_BM - 1u) / (unsigned int)PREFILL_BM
    );
    cudaStream_t s = (cudaStream_t)stream;
    kernel_mini_blas_bf16_prefill_gemm<<<grid, 256, 0, s>>>(
        (const mini_bf16_t*)w_bf16,
        x,
        out,
        M,
        N,
        K
    );
    return (int)cudaGetLastError();
}

int oktin_mini_blas_q4_dp4a_prefill(
    const uint8_t* w_q4,
    const void* w_scales_bf16,
    const void* x_pairs,
    const float* x_scales,
    const float* x_bias,
    float* out,
    int M,
    int N,
    int K,
    void* stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (!w_q4 || !w_scales_bf16 || !x_pairs || !x_scales || !x_bias || !out) {
        return (int)cudaErrorInvalidValue;
    }
    if ((K & 63) != 0) return (int)cudaErrorInvalidValue;
    if ((((uintptr_t)w_q4 & 7u) != 0) || (((uintptr_t)x_pairs & 15u) != 0)) {
        return (int)cudaErrorInvalidValue;
    }
    dim3 grid(
        ((unsigned int)N + (unsigned int)DP4A_BN - 1u) / (unsigned int)DP4A_BN,
        ((unsigned int)M + (unsigned int)DP4A_BM - 1u) / (unsigned int)DP4A_BM
    );
    kernel_mini_blas_q4_dp4a_prefill<<<grid, 256, 0, (cudaStream_t)stream>>>(
        w_q4,
        (const mini_bf16_t*)w_scales_bf16,
        (const int2*)x_pairs,
        x_scales,
        x_bias,
        out,
        M,
        N,
        K
    );
    return (int)cudaGetLastError();
}

} // extern "C"
