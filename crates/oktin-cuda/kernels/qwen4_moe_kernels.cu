// Clean-room CUDA kernels for Qwen4-MoE (Qwen/Qwen4-35B-A3B, model_type: "qwen4_moe").
// Zero cuBLAS dependency. Device kernels require Ampere+ (__CUDA_ARCH__ >= 800), while
// host launchers compile cleanly on sm_50/sm_75 and return OKTIN_ERR_UNSUPPORTED_ARCH (-99)
// at runtime on devices with compute capability major < 8.
//
// Reuses existing GDN kernels in oktin_kernels.cu:
// - oktin_launch_causal_conv1d_silu_f32
// - oktin_launch_deltanet_recurrent_step_f32

#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define OKTIN_ERR_UNSUPPORTED_ARCH (-99)

namespace {

static inline int oktin_check_sm80_arch() {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) {
        return (int)err;
    }
    int cc_major = 0;
    err = cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);
    if (err != cudaSuccess) {
        return (int)err;
    }
    if (cc_major < 8) {
        return OKTIN_ERR_UNSUPPORTED_ARCH;
    }
    return 0;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ float qwen4_bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t qwen4_f32_to_bf16_bits(float v) {
    uint32_t bits = __float_as_uint(v);
    uint32_t exp = (bits >> 23) & 0xFFu;
    if (exp == 0xFFu) {
        if ((bits & 0x007FFFFFu) != 0u) {
            return (uint16_t)((bits >> 16) | 0x0040u);
        }
        return (uint16_t)(bits >> 16);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounding_bias = 0x00007FFFu + lsb;
    return (uint16_t)((bits + rounding_bias) >> 16);
}

__device__ __forceinline__ float qwen4_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float qwen4_silu(float x) {
    if (x < -88.0f) {
        return 0.0f;
    }
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float qwen4_pytorch_sign(float x) {
    if (x > 0.0f) {
        return 1.0f;
    }
    if (x < 0.0f) {
        return -1.0f;
    }
    return 0.0f;
}

__device__ __forceinline__ float qwen4_warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float qwen4_warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float qwen4_block_reduce_sum_256(float val, float* warp_smem) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    val = qwen4_warp_reduce_sum(val);
    if (lane == 0) {
        warp_smem[warp_id] = val;
    }
    __syncthreads();
    float out = 0.0f;
    if (warp_id == 0) {
        out = (lane < 8) ? warp_smem[lane] : 0.0f;
        out = qwen4_warp_reduce_sum(out);
        if (lane == 0) {
            warp_smem[0] = out;
        }
    }
    __syncthreads();
    float res = warp_smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float qwen4_block_reduce_max_256(float val, float* warp_smem) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    val = qwen4_warp_reduce_max(val);
    if (lane == 0) {
        warp_smem[warp_id] = val;
    }
    __syncthreads();
    float out = -FLT_MAX;
    if (warp_id == 0) {
        out = (lane < 8) ? warp_smem[lane] : -FLT_MAX;
        out = qwen4_warp_reduce_max(out);
        if (lane == 0) {
            warp_smem[0] = out;
        }
    }
    __syncthreads();
    float res = warp_smem[0];
    __syncthreads();
    return res;
}

// Q4_G64 BF16-scale dot product matching oktin_kernels.cu nibble layout:
// group_size = 64 -> 32 packed bytes + 1 BF16 scale per group.
// Even column (2*b): (byte & 0x0F) - 8; odd column (2*b+1): ((byte >> 4) & 0x0F) - 8.
__device__ __forceinline__ float qwen4_q4_dot_row_f32_warp(
    const uint8_t* __restrict__ w_row,
    const uint16_t* __restrict__ s_row,
    const float* __restrict__ x,
    int in_dim,
    int lane
) {
    int half_dim = in_dim >> 1;
    float sum = 0.0f;
    for (int b = lane; b < half_dim; b += 32) {
        uint8_t byte = __ldg(&w_row[b]);
        int col = b << 1;
        float s = qwen4_bf16_bits_to_f32(__ldg(&s_row[col >> 6]));
        float w0 = (float)((int)(byte & 0x0Fu) - 8) * s;
        float w1 = (float)((int)((byte >> 4) & 0x0Fu) - 8) * s;
        sum = fmaf(w0, x[col], sum);
        sum = fmaf(w1, x[col + 1], sum);
    }
    return qwen4_warp_reduce_sum(sum);
}

__device__ __forceinline__ float qwen4_q4_dot_row_bf16_warp(
    const uint8_t* __restrict__ w_row,
    const uint16_t* __restrict__ s_row,
    const uint16_t* __restrict__ x_bf16,
    int in_dim,
    int lane
) {
    int half_dim = in_dim >> 1;
    float sum = 0.0f;
    for (int b = lane; b < half_dim; b += 32) {
        uint8_t byte = __ldg(&w_row[b]);
        int col = b << 1;
        float s = qwen4_bf16_bits_to_f32(__ldg(&s_row[col >> 6]));
        float w0 = (float)((int)(byte & 0x0Fu) - 8) * s;
        float w1 = (float)((int)((byte >> 4) & 0x0Fu) - 8) * s;
        float x0 = qwen4_bf16_bits_to_f32(__ldg(&x_bf16[col]));
        float x1 = qwen4_bf16_bits_to_f32(__ldg(&x_bf16[col + 1]));
        sum = fmaf(w0, x0, sum);
        sum = fmaf(w1, x1, sum);
    }
    return qwen4_warp_reduce_sum(sum);
}

__device__ __forceinline__ float qwen4_q4_dot_row_f32_thread(
    const uint8_t* __restrict__ w_row,
    const uint16_t* __restrict__ s_row,
    const float* __restrict__ x,
    int in_dim
) {
    int half_dim = in_dim >> 1;
    float sum = 0.0f;
    for (int b = 0; b < half_dim; ++b) {
        uint8_t byte = __ldg(&w_row[b]);
        int col = b << 1;
        float s = qwen4_bf16_bits_to_f32(__ldg(&s_row[col >> 6]));
        float w0 = (float)((int)(byte & 0x0Fu) - 8) * s;
        float w1 = (float)((int)((byte >> 4) & 0x0Fu) - 8) * s;
        sum = fmaf(w0, x[col], sum);
        sum = fmaf(w1, x[col + 1], sum);
    }
    return sum;
}

#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// -----------------------------------------------------------------------------
// 1. Hyper-Connections 4-stream pre-block mix (and final collapse when inject_q4 == nullptr)
// -----------------------------------------------------------------------------
__global__ void kernel_hc_pre_mix_f32(
    const float* __restrict__ hyper,
    const float* __restrict__ hc_norm,
    const uint8_t* __restrict__ mix_down_q4,
    const uint16_t* __restrict__ mix_down_s,
    const uint8_t* __restrict__ mix_up_q4,
    const uint16_t* __restrict__ mix_up_s,
    const uint8_t* __restrict__ inject_q4,
    const uint16_t* __restrict__ inject_s,
    float* __restrict__ mixed_out,
    float* __restrict__ inj_w_out,
    int seq,
    int hc_count,
    int hidden,
    int lowrank,
    float eps
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int s = (int)blockIdx.x;
    if (s >= seq) {
        return;
    }

    extern __shared__ float smem[];
    float* s_warp = smem;                     // [8]
    float* s_inv_rms = smem + 8;              // [hc_count]
    float* s_down = s_inv_rms + hc_count;     // [lowrank]

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int hc_hidden = hc_count * hidden;
    int hc_half = hc_hidden >> 1;
    int hc_groups = hc_hidden >> 6;
    int lr_half = lowrank >> 1;
    int lr_groups = lowrank >> 6;
    float inv_hc = 1.0f / (float)hc_count;
    const float* h_tok = hyper + (size_t)s * hc_hidden;

    // Step 1: per-stream RMS inverse for grouped unit-offset RMSNorm.
    for (int c = 0; c < hc_count; ++c) {
        const float* stream_ptr = h_tok + (size_t)c * hidden;
        float sq = 0.0f;
        for (int d = tid; d < hidden; d += 256) {
            float v = stream_ptr[d];
            sq = fmaf(v, v, sq);
        }
        float total_sq = qwen4_block_reduce_sum_256(sq, s_warp);
        if (tid == 0) {
            s_inv_rms[c] = rsqrtf(total_sq / (float)hidden + eps);
        }
        __syncthreads();
    }

    // Step 2: low-rank down projection: s_down[r] = silu(dot(h_norm, mix_down[r]) / hc_count).
    for (int r = warp_id; r < lowrank; r += 8) {
        const uint8_t* w_row = mix_down_q4 + (size_t)r * hc_half;
        const uint16_t* s_row = mix_down_s + (size_t)r * hc_groups;
        float sum = 0.0f;
        for (int b = lane; b < hc_half; b += 32) {
            uint8_t byte = __ldg(&w_row[b]);
            int col0 = b << 1;
            int col1 = col0 + 1;
            float sc = qwen4_bf16_bits_to_f32(__ldg(&s_row[col0 >> 6]));
            int c0 = col0 / hidden;
            int c1 = col1 / hidden;
            float hn0 = h_tok[col0] * s_inv_rms[c0] * (1.0f + __ldg(&hc_norm[col0]));
            float hn1 = h_tok[col1] * s_inv_rms[c1] * (1.0f + __ldg(&hc_norm[col1]));
            sum = fmaf((float)((int)(byte & 0x0Fu) - 8) * sc, hn0, sum);
            sum = fmaf((float)((int)((byte >> 4) & 0x0Fu) - 8) * sc, hn1, sum);
        }
        sum = qwen4_warp_reduce_sum(sum);
        if (lane == 0) {
            s_down[r] = qwen4_silu(sum * inv_hc);
        }
    }
    __syncthreads();

    // Step 3: up projection + gated stream average into mixed_out[s, d].
    float* out_tok = mixed_out + (size_t)s * hidden;
    for (int d = tid; d < hidden; d += 256) {
        float acc = 0.0f;
        for (int c = 0; c < hc_count; ++c) {
            int row = c * hidden + d;
            const uint8_t* w_row = mix_up_q4 + (size_t)row * lr_half;
            const uint16_t* s_row = mix_up_s + (size_t)row * lr_groups;
            float up_val = qwen4_q4_dot_row_f32_thread(w_row, s_row, s_down, lowrank);
            float hn = h_tok[row] * s_inv_rms[c] * (1.0f + __ldg(&hc_norm[row]));
            acc = fmaf(qwen4_sigmoid(up_val), hn, acc);
        }
        out_tok[d] = acc * inv_hc;
    }

    // Step 4: optional injection weights inj_w_out[s, c] = 2 * sigmoid(dot(h_norm, inject[c]) / hc_count).
    if (inject_q4 != nullptr && inject_s != nullptr && inj_w_out != nullptr) {
        for (int c = warp_id; c < hc_count; c += 8) {
            const uint8_t* w_row = inject_q4 + (size_t)c * hc_half;
            const uint16_t* s_row = inject_s + (size_t)c * hc_groups;
            float sum = 0.0f;
            for (int b = lane; b < hc_half; b += 32) {
                uint8_t byte = __ldg(&w_row[b]);
                int col0 = b << 1;
                int col1 = col0 + 1;
                float sc = qwen4_bf16_bits_to_f32(__ldg(&s_row[col0 >> 6]));
                int c0 = col0 / hidden;
                int c1 = col1 / hidden;
                float hn0 = h_tok[col0] * s_inv_rms[c0] * (1.0f + __ldg(&hc_norm[col0]));
                float hn1 = h_tok[col1] * s_inv_rms[c1] * (1.0f + __ldg(&hc_norm[col1]));
                sum = fmaf((float)((int)(byte & 0x0Fu) - 8) * sc, hn0, sum);
                sum = fmaf((float)((int)((byte >> 4) & 0x0Fu) - 8) * sc, hn1, sum);
            }
            sum = qwen4_warp_reduce_sum(sum);
            if (lane == 0) {
                inj_w_out[(size_t)s * hc_count + c] = 2.0f * qwen4_sigmoid(sum * inv_hc);
            }
        }
    }
#else
    (void)hyper;
    (void)hc_norm;
    (void)mix_down_q4;
    (void)mix_down_s;
    (void)mix_up_q4;
    (void)mix_up_s;
    (void)inject_q4;
    (void)inject_s;
    (void)mixed_out;
    (void)inj_w_out;
    (void)seq;
    (void)hc_count;
    (void)hidden;
    (void)lowrank;
    (void)eps;
#endif
}

// -----------------------------------------------------------------------------
// 2. Hyper-Connections post-block residual inject
// -----------------------------------------------------------------------------
__global__ void kernel_hc_post_inject_f32(
    float* __restrict__ hyper,
    const float* __restrict__ block_out,
    const float* __restrict__ inj_w,
    int seq,
    int hc_count,
    int hidden
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int s = (int)blockIdx.x;
    int c = (int)blockIdx.y;
    if (s >= seq || c >= hc_count) {
        return;
    }
    float scale = inj_w[(size_t)s * hc_count + c];
    const float* b_tok = block_out + (size_t)s * hidden;
    float* h_stream = hyper + ((size_t)s * hc_count + c) * hidden;
    for (int d = (int)threadIdx.x; d < hidden; d += 256) {
        h_stream[d] = fmaf(b_tok[d], scale, h_stream[d]);
    }
#else
    (void)hyper;
    (void)block_out;
    (void)inj_w;
    (void)seq;
    (void)hc_count;
    (void)hidden;
#endif
}

// -----------------------------------------------------------------------------
// 3. MoE Router Top-8 (softmax over all experts in f32 before top-8 select)
// -----------------------------------------------------------------------------
__global__ void kernel_moe_router_topk8_f32(
    const float* __restrict__ hidden,
    const uint16_t* __restrict__ gate_w_bf16,
    int* __restrict__ topk_idx,
    float* __restrict__ topk_w,
    int seq,
    int num_experts,
    int hidden_dim,
    int norm_topk_prob
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int s = (int)blockIdx.x;
    if (s >= seq) {
        return;
    }

    extern __shared__ float smem[];
    float* s_warp = smem;            // [8]
    float* s_probs = smem + 8;       // [num_experts]

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    const float* x = hidden + (size_t)s * hidden_dim;

    for (int e = warp_id; e < num_experts; e += 8) {
        const uint16_t* w_row = gate_w_bf16 + (size_t)e * hidden_dim;
        float dot = 0.0f;
        for (int d = lane; d < hidden_dim; d += 32) {
            dot = fmaf(x[d], qwen4_bf16_bits_to_f32(__ldg(&w_row[d])), dot);
        }
        dot = qwen4_warp_reduce_sum(dot);
        if (lane == 0) {
            s_probs[e] = dot;
        }
    }
    __syncthreads();

    float local_max = -FLT_MAX;
    for (int e = tid; e < num_experts; e += 256) {
        local_max = fmaxf(local_max, s_probs[e]);
    }
    float max_val = qwen4_block_reduce_max_256(local_max, s_warp);

    float local_sum = 0.0f;
    for (int e = tid; e < num_experts; e += 256) {
        float p = expf(s_probs[e] - max_val);
        s_probs[e] = p;
        local_sum += p;
    }
    float sum_exp = qwen4_block_reduce_sum_256(local_sum, s_warp);
    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (int e = tid; e < num_experts; e += 256) {
        s_probs[e] *= inv_sum;
    }
    __syncthreads();

    if (tid == 0) {
        int best_idx[8];
        float best_val[8];
        int k_active = (num_experts < 8) ? num_experts : 8;
        for (int k = 0; k < 8; ++k) {
            best_idx[k] = -1;
            best_val[k] = -FLT_MAX;
        }
        for (int e = 0; e < num_experts; ++e) {
            float v = s_probs[e];
            if (v > best_val[k_active - 1]) {
                int pos = k_active - 1;
                while (pos > 0 && v > best_val[pos - 1]) {
                    best_val[pos] = best_val[pos - 1];
                    best_idx[pos] = best_idx[pos - 1];
                    --pos;
                }
                best_val[pos] = v;
                best_idx[pos] = e;
            }
        }
        float top_sum = 0.0f;
        for (int k = 0; k < k_active; ++k) {
            top_sum += best_val[k];
        }
        float norm = (norm_topk_prob != 0 && top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
        for (int k = 0; k < 8; ++k) {
            topk_idx[(size_t)s * 8 + k] = (k < k_active) ? best_idx[k] : 0;
            topk_w[(size_t)s * 8 + k] = (k < k_active) ? (best_val[k] * norm) : 0.0f;
        }
    }
#else
    (void)hidden;
    (void)gate_w_bf16;
    (void)topk_idx;
    (void)topk_w;
    (void)seq;
    (void)num_experts;
    (void)hidden_dim;
    (void)norm_topk_prob;
#endif
}

// -----------------------------------------------------------------------------
// 4. MoE Q4_G64 BF16-scale decode (M=1, 8 active experts in parallel, fused SwiGLU)
// -----------------------------------------------------------------------------
__global__ void kernel_moe_q4_bf16scale_decode_f32(
    const float* __restrict__ x,
    const uint8_t* __restrict__ gate_up_q4,
    const uint16_t* __restrict__ gate_up_s,
    const uint8_t* __restrict__ down_q4,
    const uint16_t* __restrict__ down_s,
    const int* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    float* __restrict__ out,
    int num_experts,
    int inter_dim,
    int hidden_dim
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int slot = (int)blockIdx.x;
    int col_tile = (int)blockIdx.y;
    int expert = topk_idx[slot];
    float weight = topk_w[slot];
    if (expert < 0 || expert >= num_experts || weight == 0.0f) {
        return;
    }

    extern __shared__ float s_inter[]; // [inter_dim]

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;

    size_t h_half = (size_t)(hidden_dim >> 1);
    size_t h_groups = (size_t)(hidden_dim >> 6);
    size_t i_half = (size_t)(inter_dim >> 1);
    size_t i_groups = (size_t)(inter_dim >> 6);

    const uint8_t* e_gu_q4 = gate_up_q4 + (size_t)expert * (size_t)(2 * inter_dim) * h_half;
    const uint16_t* e_gu_s = gate_up_s + (size_t)expert * (size_t)(2 * inter_dim) * h_groups;
    const uint8_t* e_dn_q4 = down_q4 + (size_t)expert * (size_t)hidden_dim * i_half;
    const uint16_t* e_dn_s = down_s + (size_t)expert * (size_t)hidden_dim * i_groups;

    // Fused gate + up + SwiGLU into SMEM.
    for (int j = warp_id; j < inter_dim; j += 8) {
        float g = qwen4_q4_dot_row_f32_warp(
            e_gu_q4 + (size_t)j * h_half,
            e_gu_s + (size_t)j * h_groups,
            x,
            hidden_dim,
            lane
        );
        float u = qwen4_q4_dot_row_f32_warp(
            e_gu_q4 + (size_t)(inter_dim + j) * h_half,
            e_gu_s + (size_t)(inter_dim + j) * h_groups,
            x,
            hidden_dim,
            lane
        );
        if (lane == 0) {
            s_inter[j] = qwen4_silu(g) * u;
        }
    }
    __syncthreads();

    // Down projection for 64 output channels per CTA + weighted atomicAdd into out.
    int d_base = col_tile * 64;
    for (int r = warp_id; r < 64; r += 8) {
        int d = d_base + r;
        if (d < hidden_dim) {
            float val = qwen4_q4_dot_row_f32_warp(
                e_dn_q4 + (size_t)d * i_half,
                e_dn_s + (size_t)d * i_groups,
                s_inter,
                inter_dim,
                lane
            );
            if (lane == 0) {
                atomicAdd(&out[d], weight * val);
            }
        }
    }
#else
    (void)x;
    (void)gate_up_q4;
    (void)gate_up_s;
    (void)down_q4;
    (void)down_s;
    (void)topk_idx;
    (void)topk_w;
    (void)out;
    (void)num_experts;
    (void)inter_dim;
    (void)hidden_dim;
#endif
}

// -----------------------------------------------------------------------------
// 5. MoE Q4_G64 BF16-scale prefill (token-bucketed grouped GEMM, BM=16 tiles)
// -----------------------------------------------------------------------------
__global__ void kernel_moe_q4_bf16scale_prefill_f32(
    const float* __restrict__ x,
    const uint8_t* __restrict__ gate_up_q4,
    const uint16_t* __restrict__ gate_up_s,
    const uint8_t* __restrict__ down_q4,
    const uint16_t* __restrict__ down_s,
    const int* __restrict__ sorted_tok_idx,
    const int* __restrict__ expert_offsets,
    const float* __restrict__ sorted_weights,
    uint16_t* __restrict__ gate_up_scratch_bf16,
    float* __restrict__ out,
    int num_experts,
    int total_assignments,
    int inter_dim,
    int hidden_dim
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int expert = (int)blockIdx.x;
    int col_tile = (int)blockIdx.y;
    if (expert >= num_experts) {
        return;
    }
    int start = expert_offsets[expert];
    int end = expert_offsets[expert + 1];
    if (start < 0) start = 0;
    if (end > total_assignments) end = total_assignments;
    if (start >= end) {
        return;
    }

    extern __shared__ float s_inter[];
    bool use_smem = (inter_dim <= 1024);

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;

    size_t h_half = (size_t)(hidden_dim >> 1);
    size_t h_groups = (size_t)(hidden_dim >> 6);
    size_t i_half = (size_t)(inter_dim >> 1);
    size_t i_groups = (size_t)(inter_dim >> 6);

    const uint8_t* e_gu_q4 = gate_up_q4 + (size_t)expert * (size_t)(2 * inter_dim) * h_half;
    const uint16_t* e_gu_s = gate_up_s + (size_t)expert * (size_t)(2 * inter_dim) * h_groups;
    const uint8_t* e_dn_q4 = down_q4 + (size_t)expert * (size_t)hidden_dim * i_half;
    const uint16_t* e_dn_s = down_s + (size_t)expert * (size_t)hidden_dim * i_groups;

    int d_base = col_tile * 64;

    // Process expert bucket in BM=16 token tiles.
    for (int tile_start = start; tile_start < end; tile_start += 16) {
        int tile_end = tile_start + 16;
        if (tile_end > end) {
            tile_end = end;
        }
        for (int idx = tile_start; idx < tile_end; ++idx) {
            int tok = sorted_tok_idx[idx];
            float w = sorted_weights[idx];
            if (tok < 0 || w == 0.0f) {
                continue;
            }
            const float* x_tok = x + (size_t)tok * hidden_dim;
            uint16_t* scratch_row = gate_up_scratch_bf16 + (size_t)idx * inter_dim;

            for (int j = warp_id; j < inter_dim; j += 8) {
                float g = qwen4_q4_dot_row_f32_warp(
                    e_gu_q4 + (size_t)j * h_half,
                    e_gu_s + (size_t)j * h_groups,
                    x_tok,
                    hidden_dim,
                    lane
                );
                float u = qwen4_q4_dot_row_f32_warp(
                    e_gu_q4 + (size_t)(inter_dim + j) * h_half,
                    e_gu_s + (size_t)(inter_dim + j) * h_groups,
                    x_tok,
                    hidden_dim,
                    lane
                );
                if (lane == 0) {
                    float act = qwen4_silu(g) * u;
                    if (use_smem) {
                        s_inter[j] = act;
                    } else {
                        scratch_row[j] = qwen4_f32_to_bf16_bits(act);
                    }
                }
            }
            __syncthreads();

            float* out_tok = out + (size_t)tok * hidden_dim;
            for (int r = warp_id; r < 64; r += 8) {
                int d = d_base + r;
                if (d < hidden_dim) {
                    float val = use_smem
                        ? qwen4_q4_dot_row_f32_warp(
                              e_dn_q4 + (size_t)d * i_half,
                              e_dn_s + (size_t)d * i_groups,
                              s_inter,
                              inter_dim,
                              lane
                          )
                        : qwen4_q4_dot_row_bf16_warp(
                              e_dn_q4 + (size_t)d * i_half,
                              e_dn_s + (size_t)d * i_groups,
                              scratch_row,
                              inter_dim,
                              lane
                          );
                    if (lane == 0) {
                        atomicAdd(&out_tok[d], w * val);
                    }
                }
            }
            __syncthreads();
        }
    }
#else
    (void)x;
    (void)gate_up_q4;
    (void)gate_up_s;
    (void)down_q4;
    (void)down_s;
    (void)sorted_tok_idx;
    (void)expert_offsets;
    (void)sorted_weights;
    (void)gate_up_scratch_bf16;
    (void)out;
    (void)num_experts;
    (void)total_assignments;
    (void)inter_dim;
    (void)hidden_dim;
#endif
}

// -----------------------------------------------------------------------------
// 6. PLE Gate + Dilated Causal Depthwise Conv1d (in-place conv_state & hyper update)
// -----------------------------------------------------------------------------
__global__ void kernel_ple_gate_dilated_conv_f32(
    float* __restrict__ hyper,
    const uint16_t* __restrict__ emb_bf16,
    const uint8_t* __restrict__ key_proj_q4,
    const uint16_t* __restrict__ key_proj_s,
    const uint8_t* __restrict__ val_proj_q4,
    const uint16_t* __restrict__ val_proj_s,
    const float* __restrict__ norm_key,
    const float* __restrict__ norm_query,
    const float* __restrict__ norm_conv,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    int seq,
    int hc_count,
    int hidden,
    int kernel_size,
    int dilation,
    float eps
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int c = (int)blockIdx.y;
    if (c >= hc_count) {
        return;
    }

    extern __shared__ float smem[];
    float* s_warp = smem;               // [8]
    float* s_val = smem + 8;            // [hidden]
    float* s_key = s_val + hidden;      // [hidden]

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int hc_hidden = hc_count * hidden;
    int state_len = (kernel_size - 1) * dilation;
    size_t h_half = (size_t)(hidden >> 1);
    size_t h_groups = (size_t)(hidden >> 6);
    float inv_sqrt_h = rsqrtf((float)hidden);

    const uint8_t* c_key_q4 = key_proj_q4 + (size_t)c * hidden * h_half;
    const uint16_t* c_key_s = key_proj_s + (size_t)c * hidden * h_groups;
    const float* c_norm_key = norm_key + (size_t)c * hidden;
    const float* c_norm_query = norm_query + (size_t)c * hidden;
    const float* c_norm_conv = norm_conv + (size_t)c * hidden;

    // Sequential over t ensures race-free rolling conv_state updates for both seq==1 and seq>1.
    for (int t = 0; t < seq; ++t) {
        const uint16_t* emb_t = emb_bf16 + (size_t)t * hidden;
        float* h_stream = hyper + ((size_t)t * hc_hidden) + (size_t)c * hidden;

        // Compute val_proj and key_proj for stream c.
        for (int d = warp_id; d < hidden; d += 8) {
            float v = qwen4_q4_dot_row_bf16_warp(
                val_proj_q4 + (size_t)d * h_half,
                val_proj_s + (size_t)d * h_groups,
                emb_t,
                hidden,
                lane
            );
            float k = qwen4_q4_dot_row_bf16_warp(
                c_key_q4 + (size_t)d * h_half,
                c_key_s + (size_t)d * h_groups,
                emb_t,
                hidden,
                lane
            );
            if (lane == 0) {
                s_val[d] = v;
                s_key[d] = k;
            }
        }
        __syncthreads();

        // Unit-offset RMSNorm on key and query (hyper stream c).
        float k_sq = 0.0f;
        float q_sq = 0.0f;
        for (int d = tid; d < hidden; d += 256) {
            float kv = s_key[d];
            float qv = h_stream[d];
            k_sq = fmaf(kv, kv, k_sq);
            q_sq = fmaf(qv, qv, q_sq);
        }
        float k_inv_rms = rsqrtf(qwen4_block_reduce_sum_256(k_sq, s_warp) / (float)hidden + eps);
        float q_inv_rms = rsqrtf(qwen4_block_reduce_sum_256(q_sq, s_warp) / (float)hidden + eps);

        float dot = 0.0f;
        for (int d = tid; d < hidden; d += 256) {
            float kn = s_key[d] * k_inv_rms * (1.0f + __ldg(&c_norm_key[d]));
            float qn = h_stream[d] * q_inv_rms * (1.0f + __ldg(&c_norm_query[d]));
            dot = fmaf(kn, qn, dot);
        }
        float total_dot = qwen4_block_reduce_sum_256(dot, s_warp);
        float g = total_dot * inv_sqrt_h;
        float g_scaled = sqrtf(fmaxf(fabsf(g), 1e-6f)) * qwen4_pytorch_sign(g);
        float gate = qwen4_sigmoid(g_scaled);

        // Compute gated_val = gate * s_val and its unit-offset RMSNorm inv_rms.
        float gv_sq = 0.0f;
        for (int d = tid; d < hidden; d += 256) {
            float gv = gate * s_val[d];
            s_key[d] = gv;
            gv_sq = fmaf(gv, gv, gv_sq);
        }
        float gv_inv_rms = rsqrtf(qwen4_block_reduce_sum_256(gv_sq, s_warp) / (float)hidden + eps);

        // Dilated depthwise causal conv1d + SiLU + rolling conv_state update + add into hyper.
        for (int d = tid; d < hidden; d += 256) {
            int ch = c * hidden + d;
            float gv = s_key[d];
            float gv_norm = gv * gv_inv_rms * (1.0f + __ldg(&c_norm_conv[d]));
            const float* w_ch = conv_w + (size_t)ch * kernel_size;
            float* st_ch = conv_state + (size_t)ch * state_len;

            float acc = gv_norm * __ldg(&w_ch[kernel_size - 1]);
            for (int tap = 0; tap < kernel_size - 1; ++tap) {
                int back = (kernel_size - 1 - tap) * dilation;
                int st_idx = state_len - back;
                acc = fmaf(st_ch[st_idx], __ldg(&w_ch[tap]), acc);
            }

            if (state_len > 0) {
                for (int i = 0; i < state_len - 1; ++i) {
                    st_ch[i] = st_ch[i + 1];
                }
                st_ch[state_len - 1] = gv_norm;
            }

            h_stream[d] += gv + qwen4_silu(acc);
        }
        __syncthreads();
    }
#else
    (void)hyper;
    (void)emb_bf16;
    (void)key_proj_q4;
    (void)key_proj_s;
    (void)val_proj_q4;
    (void)val_proj_s;
    (void)norm_key;
    (void)norm_query;
    (void)norm_conv;
    (void)conv_w;
    (void)conv_state;
    (void)seq;
    (void)hc_count;
    (void)hidden;
    (void)kernel_size;
    (void)dilation;
    (void)eps;
#endif
}

// -----------------------------------------------------------------------------
// 7. QSA Indexer compressed K-cache update, block scoring, and sorted top-K mask
// -----------------------------------------------------------------------------
__global__ void kernel_qsa_indexer_score_and_mask_f32(
    const float* __restrict__ q_idx,
    const float* __restrict__ k_idx,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    uint16_t* __restrict__ k_comp_cache_bf16,
    float* __restrict__ k_tail_f32,
    int* __restrict__ tail_len,
    int* __restrict__ topk_block_mask,
    int seq,
    int kv_start_pos,
    int n_heads,
    int head_dim,
    int compress_ratio,
    int budget_blocks,
    int rotary_dim,
    float eps
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ float smem[];
    // Layout:
    // s_warp[8]
    // s_q[n_heads * head_dim]
    // s_k[head_dim]
    // s_chunk_scores[256]
    // s_topk_scores[budget_blocks]
    // s_topk_idx[budget_blocks] (stored as int*)
    float* s_warp = smem;
    float* s_q = s_warp + 8;
    float* s_k = s_q + (size_t)n_heads * (size_t)head_dim;
    float* s_chunk_scores = s_k + head_dim;
    float* s_topk_scores = s_chunk_scores + 256;
    int* s_topk_idx = (int*)(s_topk_scores + budget_blocks);

    int tid = (int)threadIdx.x;
    int r_half = rotary_dim >> 1;
    int half = head_dim >> 1;
    float inv_sqrt_hd = rsqrtf((float)head_dim);
    int cur_tail = *tail_len;

    for (int t = 0; t < seq; ++t) {
        int pos = kv_start_pos + t;
        const float* q_t = q_idx + (size_t)t * n_heads * head_dim;
        const float* k_t = k_idx + (size_t)t * head_dim;

        // 1. Normalize each Q head (unit-offset RMSNorm) and apply RoPE at `pos`.
        for (int h = 0; h < n_heads; ++h) {
            const float* qh = q_t + (size_t)h * head_dim;
            float sq = 0.0f;
            for (int d = tid; d < head_dim; d += 256) {
                float v = qh[d];
                sq = fmaf(v, v, sq);
            }
            float inv_rms = rsqrtf(qwen4_block_reduce_sum_256(sq, s_warp) / (float)head_dim + eps);
            float* dst = s_q + (size_t)h * head_dim;
            for (int d = tid; d < head_dim; d += 256) {
                dst[d] = qh[d] * inv_rms * (1.0f + __ldg(&q_norm_w[d]));
            }
            __syncthreads();
            const float* cos_p = rope_cos + (size_t)pos * half;
            const float* sin_p = rope_sin + (size_t)pos * half;
            for (int d = tid; d < r_half; d += 256) {
                float x0 = dst[d];
                float x1 = dst[d + half];
                float c = __ldg(&cos_p[d]);
                float sn = __ldg(&sin_p[d]);
                dst[d] = x0 * c - x1 * sn;
                dst[d + half] = x1 * c + x0 * sn;
            }
            __syncthreads();
        }

        // 2. Append k_t into k_tail_f32 and compress when tail reaches compress_ratio.
        for (int d = tid; d < head_dim; d += 256) {
            k_tail_f32[(size_t)cur_tail * head_dim + d] = k_t[d];
        }
        __syncthreads();
        cur_tail += 1;

        if (cur_tail == compress_ratio) {
            float inv_cr = 1.0f / (float)compress_ratio;
            float sq = 0.0f;
            for (int d = tid; d < head_dim; d += 256) {
                float sum = 0.0f;
                for (int g = 0; g < compress_ratio; ++g) {
                    sum += k_tail_f32[(size_t)g * head_dim + d];
                }
                float mean_v = sum * inv_cr;
                s_k[d] = mean_v;
                sq = fmaf(mean_v, mean_v, sq);
            }
            float inv_rms = rsqrtf(qwen4_block_reduce_sum_256(sq, s_warp) / (float)head_dim + eps);
            for (int d = tid; d < head_dim; d += 256) {
                s_k[d] = s_k[d] * inv_rms * (1.0f + __ldg(&k_norm_w[d]));
            }
            __syncthreads();
            int first_pos = pos + 1 - compress_ratio;
            int blk_idx = first_pos / compress_ratio;
            const float* cos_k = rope_cos + (size_t)first_pos * half;
            const float* sin_k = rope_sin + (size_t)first_pos * half;
            for (int d = tid; d < r_half; d += 256) {
                float x0 = s_k[d];
                float x1 = s_k[d + half];
                float c = __ldg(&cos_k[d]);
                float sn = __ldg(&sin_k[d]);
                s_k[d] = x0 * c - x1 * sn;
                s_k[d + half] = x1 * c + x0 * sn;
            }
            __syncthreads();
            uint16_t* dst_blk = k_comp_cache_bf16 + (size_t)blk_idx * head_dim;
            for (int d = tid; d < head_dim; d += 256) {
                dst_blk[d] = qwen4_f32_to_bf16_bits(s_k[d]);
            }
            __syncthreads();
            cur_tail = 0;
        }

        // 3. Score compressed blocks and write sorted top-K mask (or -1 dense fallback).
        int total_tokens = pos + 1;
        int num_blocks = total_tokens / compress_ratio;
        int* out_mask = topk_block_mask + (size_t)t * budget_blocks;

        if (total_tokens <= budget_blocks * compress_ratio || num_blocks <= 0) {
            for (int i = tid; i < budget_blocks; i += 256) {
                out_mask[i] = -1;
            }
            __syncthreads();
            continue;
        }

        int k_sel = (budget_blocks < num_blocks) ? budget_blocks : num_blocks;
        if (tid == 0) {
            for (int i = 0; i < k_sel; ++i) {
                s_topk_scores[i] = -FLT_MAX;
                s_topk_idx[i] = -1;
            }
        }
        __syncthreads();

        for (int blk_base = 0; blk_base < num_blocks; blk_base += 256) {
            int b = blk_base + tid;
            float score = -FLT_MAX;
            if (b < num_blocks) {
                const uint16_t* kb = k_comp_cache_bf16 + (size_t)b * head_dim;
                float sum_relu = 0.0f;
                for (int h = 0; h < n_heads; ++h) {
                    const float* qh = s_q + (size_t)h * head_dim;
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) {
                        dot = fmaf(qh[d], qwen4_bf16_bits_to_f32(__ldg(&kb[d])), dot);
                    }
                    sum_relu += fmaxf(0.0f, dot);
                }
                score = sum_relu * inv_sqrt_hd;
            }
            s_chunk_scores[tid] = score;
            __syncthreads();

            if (tid == 0) {
                int chunk_end = blk_base + 256;
                if (chunk_end > num_blocks) {
                    chunk_end = num_blocks;
                }
                for (int j = 0; j < chunk_end - blk_base; ++j) {
                    int cand_blk = blk_base + j;
                    float cand_score = s_chunk_scores[j];
                    // Min-heap root is at index 0.
                    if (cand_score > s_topk_scores[0]) {
                        s_topk_scores[0] = cand_score;
                        s_topk_idx[0] = cand_blk;
                        int cur = 0;
                        while (true) {
                            int left = cur * 2 + 1;
                            int right = left + 1;
                            int smallest = cur;
                            if (left < k_sel &&
                                (s_topk_scores[left] < s_topk_scores[smallest] ||
                                 (s_topk_scores[left] == s_topk_scores[smallest] &&
                                  s_topk_idx[left] > s_topk_idx[smallest]))) {
                                smallest = left;
                            }
                            if (right < k_sel &&
                                (s_topk_scores[right] < s_topk_scores[smallest] ||
                                 (s_topk_scores[right] == s_topk_scores[smallest] &&
                                  s_topk_idx[right] > s_topk_idx[smallest]))) {
                                smallest = right;
                            }
                            if (smallest == cur) {
                                break;
                            }
                            float ts = s_topk_scores[cur];
                            s_topk_scores[cur] = s_topk_scores[smallest];
                            s_topk_scores[smallest] = ts;
                            int ti = s_topk_idx[cur];
                            s_topk_idx[cur] = s_topk_idx[smallest];
                            s_topk_idx[smallest] = ti;
                            cur = smallest;
                        }
                    }
                }
            }
            __syncthreads();
        }

        // Sort selected block indices ascending for sequential causal scan in FA2.
        if (tid == 0) {
            for (int i = 1; i < k_sel; ++i) {
                int key = s_topk_idx[i];
                int j = i - 1;
                while (j >= 0 && s_topk_idx[j] > key) {
                    s_topk_idx[j + 1] = s_topk_idx[j];
                    --j;
                }
                s_topk_idx[j + 1] = key;
            }
        }
        __syncthreads();

        for (int i = tid; i < budget_blocks; i += 256) {
            out_mask[i] = (i < k_sel) ? s_topk_idx[i] : -1;
        }
        __syncthreads();
    }

    if (tid == 0) {
        *tail_len = cur_tail;
    }
#else
    (void)q_idx;
    (void)k_idx;
    (void)q_norm_w;
    (void)k_norm_w;
    (void)rope_cos;
    (void)rope_sin;
    (void)k_comp_cache_bf16;
    (void)k_tail_f32;
    (void)tail_len;
    (void)topk_block_mask;
    (void)seq;
    (void)kv_start_pos;
    (void)n_heads;
    (void)head_dim;
    (void)compress_ratio;
    (void)budget_blocks;
    (void)rotary_dim;
    (void)eps;
#endif
}

// -----------------------------------------------------------------------------
// 8. Auxiliary Qwen4-MoE gated RMSNorm (GDN) and sigmoid scalar scale (Shared Expert)
// -----------------------------------------------------------------------------
__global__ void kernel_qwen4_gdn_gated_norm_f32(
    float* __restrict__ y,
    const float* __restrict__ z,
    const float* __restrict__ norm_w,
    int num_heads,
    int head_dim,
    float eps
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int h = (int)blockIdx.x;
    if (h >= num_heads) {
        return;
    }
    __shared__ float s_warp[8];
    int tid = (int)threadIdx.x;
    float* yh = y + (size_t)h * (size_t)head_dim;
    const float* zh = z + (size_t)h * (size_t)head_dim;

    float sq = 0.0f;
    for (int d = tid; d < head_dim; d += 256) {
        float v = yh[d];
        sq = fmaf(v, v, sq);
    }
    float inv_rms = rsqrtf(qwen4_block_reduce_sum_256(sq, s_warp) / (float)head_dim + eps);
    for (int d = tid; d < head_dim; d += 256) {
        yh[d] = yh[d] * inv_rms * __ldg(&norm_w[d]) * qwen4_silu(zh[d]);
    }
#else
    (void)y;
    (void)z;
    (void)norm_w;
    (void)num_heads;
    (void)head_dim;
    (void)eps;
#endif
}

__global__ void kernel_qwen4_sigmoid_scale_f32(
    float* __restrict__ out,
    const float* __restrict__ gate_scalar,
    int n
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < n) {
        out[i] *= qwen4_sigmoid(gate_scalar[0]);
    }
#else
    (void)out;
    (void)gate_scalar;
    (void)n;
#endif
}

} // namespace

extern "C" {

static inline bool qwen4_valid_eps(float eps) {
    return isfinite(eps) && eps >= 0.0f;
}

static const size_t QWEN4_MAX_DYNAMIC_SMEM_BYTES = 48u * 1024u;

int oktin_launch_hc_pre_mix_f32(
    const float* hyper,
    const float* hc_norm,
    const uint8_t* mix_down_q4,
    const uint16_t* mix_down_s,
    const uint8_t* mix_up_q4,
    const uint16_t* mix_up_s,
    const uint8_t* inject_q4,
    const uint16_t* inject_s,
    float* mixed_out,
    float* inj_w_out,
    int seq,
    int hc_count,
    int hidden,
    int lowrank,
    float eps,
    cudaStream_t stream
) {
    if (!hyper || !hc_norm || !mix_down_q4 || !mix_down_s || !mix_up_q4 || !mix_up_s ||
        !mixed_out || seq <= 0 || hc_count <= 0 || hidden <= 0 || lowrank <= 0 ||
        !qwen4_valid_eps(eps)) {
        return (int)cudaErrorInvalidValue;
    }
    size_t hc_hidden = (size_t)hc_count * (size_t)hidden;
    if ((hc_hidden & 63u) != 0u || ((size_t)lowrank & 63u) != 0u) {
        return (int)cudaErrorInvalidValue;
    }
    if (inject_q4 != nullptr) {
        if (!inject_s || !inj_w_out) {
            return (int)cudaErrorInvalidValue;
        }
    } else if (inject_s != nullptr || inj_w_out != nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    int arch_rc = oktin_check_sm80_arch();
    if (arch_rc != 0) {
        return arch_rc;
    }
    size_t smem_bytes = (8u + (size_t)hc_count + (size_t)lowrank) * sizeof(float);
    if (smem_bytes > QWEN4_MAX_DYNAMIC_SMEM_BYTES) {
        return (int)cudaErrorInvalidValue;
    }
    kernel_hc_pre_mix_f32<<<(unsigned)seq, 256, smem_bytes, stream>>>(
        hyper, hc_norm, mix_down_q4, mix_down_s, mix_up_q4, mix_up_s,
        inject_q4, inject_s, mixed_out, inj_w_out, seq, hc_count, hidden, lowrank, eps
    );
    return (int)cudaGetLastError();
}

int oktin_launch_hc_post_inject_f32(
    float* hyper,
    const float* block_out,
    const float* inj_w,
    int seq,
    int hc_count,
    int hidden,
    cudaStream_t stream
) {
    if (!hyper || !block_out || !inj_w || seq <= 0 || hc_count <= 0 || hidden <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    int arch_rc = oktin_check_sm80_arch();
    if (arch_rc != 0) {
        return arch_rc;
    }
    dim3 grid((unsigned)seq, (unsigned)hc_count, 1);
    kernel_hc_post_inject_f32<<<grid, 256, 0, stream>>>(
        hyper, block_out, inj_w, seq, hc_count, hidden
    );
    return (int)cudaGetLastError();
}

int oktin_launch_moe_router_topk8_f32(
    const float* hidden,
    const uint16_t* gate_w_bf16,
    int* topk_idx,
    float* topk_w,
    int seq,
    int num_experts,
    int hidden_dim,
    int norm_topk_prob,
    cudaStream_t stream
) {
    if (!hidden || !gate_w_bf16 || !topk_idx || !topk_w ||
        seq <= 0 || num_experts <= 0 || hidden_dim <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    int arch_rc = oktin_check_sm80_arch();
    if (arch_rc != 0) {
        return arch_rc;
    }
    size_t smem_bytes = (8u + (size_t)num_experts) * sizeof(float);
    if (smem_bytes > QWEN4_MAX_DYNAMIC_SMEM_BYTES) {
        return (int)cudaErrorInvalidValue;
    }
    kernel_moe_router_topk8_f32<<<(unsigned)seq, 256, smem_bytes, stream>>>(
        hidden, gate_w_bf16, topk_idx, topk_w, seq, num_experts, hidden_dim, norm_topk_prob
    );
    return (int)cudaGetLastError();
}

int oktin_launch_moe_q4_bf16scale_decode_f32(
    const float* x,
    const uint8_t* gate_up_q4,
    const uint16_t* gate_up_s,
    const uint8_t* down_q4,
    const uint16_t* down_s,
    const int* topk_idx,
    const float* topk_w,
    float* out,
    int num_experts,
    int inter_dim,
    int hidden_dim,
    cudaStream_t stream
) {
    if (!x || !gate_up_q4 || !gate_up_s || !down_q4 || !down_s ||
        !topk_idx || !topk_w || !out || num_experts <= 0 || inter_dim <= 0 || hidden_dim <= 0 ||
        (inter_dim & 63) != 0 || (hidden_dim & 63) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    int arch_rc = oktin_check_sm80_arch();
    if (arch_rc != 0) {
        return arch_rc;
    }
    size_t smem_bytes = (size_t)inter_dim * sizeof(float);
    if (smem_bytes > QWEN4_MAX_DYNAMIC_SMEM_BYTES) {
        return (int)cudaErrorInvalidValue;
    }
    cudaError_t zerr = cudaMemsetAsync(out, 0, (size_t)hidden_dim * sizeof(float), stream);
    if (zerr != cudaSuccess) {
        return (int)zerr;
    }
    dim3 grid(8u, (unsigned)(((size_t)hidden_dim + 63u) / 64u), 1u);
    kernel_moe_q4_bf16scale_decode_f32<<<grid, 256, smem_bytes, stream>>>(
        x, gate_up_q4, gate_up_s, down_q4, down_s, topk_idx, topk_w, out,
        num_experts, inter_dim, hidden_dim
    );
    return (int)cudaGetLastError();
}

int oktin_launch_moe_q4_bf16scale_prefill_f32(
    const float* x,
    const uint8_t* gate_up_q4,
    const uint16_t* gate_up_s,
    const uint8_t* down_q4,
    const uint16_t* down_s,
    const int* sorted_tok_idx,
    const int* expert_offsets,
    const float* sorted_weights,
    uint16_t* gate_up_scratch_bf16,
    float* out,
    int seq,
    int num_experts,
    int total_assignments,
    int inter_dim,
    int hidden_dim,
    cudaStream_t stream
) {
    if (!x || !gate_up_q4 || !gate_up_s || !down_q4 || !down_s ||
        !sorted_tok_idx || !expert_offsets || !sorted_weights ||
        !gate_up_scratch_bf16 || !out ||
        seq <= 0 || num_experts <= 0 || total_assignments <= 0 ||
        inter_dim <= 0 || hidden_dim <= 0 ||
        (inter_dim & 63) != 0 || (hidden_dim & 63) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    int arch_rc = oktin_check_sm80_arch();
    if (arch_rc != 0) {
        return arch_rc;
    }
    size_t smem_bytes = (inter_dim <= 1024) ? ((size_t)inter_dim * sizeof(float)) : 0u;
    if (smem_bytes > QWEN4_MAX_DYNAMIC_SMEM_BYTES) {
        return (int)cudaErrorInvalidValue;
    }
    cudaError_t zerr = cudaMemsetAsync(
        out, 0, (size_t)seq * (size_t)hidden_dim * sizeof(float), stream
    );
    if (zerr != cudaSuccess) {
        return (int)zerr;
    }
    dim3 grid((unsigned)num_experts, (unsigned)(((size_t)hidden_dim + 63u) / 64u), 1u);
    kernel_moe_q4_bf16scale_prefill_f32<<<grid, 256, smem_bytes, stream>>>(
        x, gate_up_q4, gate_up_s, down_q4, down_s,
        sorted_tok_idx, expert_offsets, sorted_weights, gate_up_scratch_bf16, out,
        num_experts, total_assignments, inter_dim, hidden_dim
    );
    return (int)cudaGetLastError();
}

int oktin_launch_ple_gate_dilated_conv_f32(
    float* hyper,
    const uint16_t* emb_bf16,
    const uint8_t* key_proj_q4,
    const uint16_t* key_proj_s,
    const uint8_t* val_proj_q4,
    const uint16_t* val_proj_s,
    const float* norm_key,
    const float* norm_query,
    const float* norm_conv,
    const float* conv_w,
    float* conv_state,
    int seq,
    int hc_count,
    int hidden,
    int kernel_size,
    int dilation,
    float eps,
    cudaStream_t stream
) {
    if (!hyper || !emb_bf16 || !key_proj_q4 || !key_proj_s || !val_proj_q4 || !val_proj_s ||
        !norm_key || !norm_query || !norm_conv || !conv_w || !conv_state ||
        seq <= 0 || hc_count <= 0 || hidden <= 0 || (hidden & 63) != 0 ||
        kernel_size <= 0 || dilation <= 0 || !qwen4_valid_eps(eps)) {
        return (int)cudaErrorInvalidValue;
    }
    int arch_rc = oktin_check_sm80_arch();
    if (arch_rc != 0) {
        return arch_rc;
    }
    size_t smem_bytes = (8u + 2u * (size_t)hidden) * sizeof(float);
    if (smem_bytes > QWEN4_MAX_DYNAMIC_SMEM_BYTES) {
        return (int)cudaErrorInvalidValue;
    }
    dim3 grid(1u, (unsigned)hc_count, 1u);
    kernel_ple_gate_dilated_conv_f32<<<grid, 256, smem_bytes, stream>>>(
        hyper, emb_bf16, key_proj_q4, key_proj_s, val_proj_q4, val_proj_s,
        norm_key, norm_query, norm_conv, conv_w, conv_state,
        seq, hc_count, hidden, kernel_size, dilation, eps
    );
    return (int)cudaGetLastError();
}

int oktin_launch_qsa_indexer_score_and_mask_f32(
    const float* q_idx,
    const float* k_idx,
    const float* q_norm_w,
    const float* k_norm_w,
    const float* rope_cos,
    const float* rope_sin,
    uint16_t* k_comp_cache_bf16,
    float* k_tail_f32,
    int* tail_len,
    int* topk_block_mask,
    int seq,
    int kv_start_pos,
    int n_heads,
    int head_dim,
    int compress_ratio,
    int budget_blocks,
    int rotary_dim,
    float eps,
    cudaStream_t stream
) {
    if (!q_idx || !k_idx || !q_norm_w || !k_norm_w || !rope_cos || !rope_sin ||
        !k_comp_cache_bf16 || !k_tail_f32 || !tail_len || !topk_block_mask ||
        seq <= 0 || kv_start_pos < 0 || n_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0 ||
        compress_ratio <= 0 || budget_blocks <= 0 ||
        rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0 ||
        !qwen4_valid_eps(eps)) {
        return (int)cudaErrorInvalidValue;
    }
    int arch_rc = oktin_check_sm80_arch();
    if (arch_rc != 0) {
        return arch_rc;
    }
    size_t smem_floats = 8u + (size_t)n_heads * (size_t)head_dim + (size_t)head_dim +
        256u + (size_t)budget_blocks * 2u;
    size_t smem_bytes = smem_floats * sizeof(float);
    if (smem_bytes > QWEN4_MAX_DYNAMIC_SMEM_BYTES) {
        return (int)cudaErrorInvalidValue;
    }
    kernel_qsa_indexer_score_and_mask_f32<<<1u, 256, smem_bytes, stream>>>(
        q_idx, k_idx, q_norm_w, k_norm_w, rope_cos, rope_sin,
        k_comp_cache_bf16, k_tail_f32, tail_len, topk_block_mask,
        seq, kv_start_pos, n_heads, head_dim, compress_ratio, budget_blocks, rotary_dim, eps
    );
    return (int)cudaGetLastError();
}

int oktin_launch_qwen4_gdn_gated_norm_f32(
    float* y,
    const float* z,
    const float* norm_w,
    int num_heads,
    int head_dim,
    float eps,
    cudaStream_t stream
) {
    if (!y || !z || !norm_w || num_heads <= 0 || head_dim <= 0 || !qwen4_valid_eps(eps)) {
        return (int)cudaErrorInvalidValue;
    }
    int arch_rc = oktin_check_sm80_arch();
    if (arch_rc != 0) {
        return arch_rc;
    }
    kernel_qwen4_gdn_gated_norm_f32<<<(unsigned)num_heads, 256, 0, stream>>>(
        y, z, norm_w, num_heads, head_dim, eps
    );
    return (int)cudaGetLastError();
}

int oktin_launch_qwen4_sigmoid_scale_f32(
    float* out,
    const float* gate_scalar,
    int n,
    cudaStream_t stream
) {
    if (!out || !gate_scalar || n <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    int arch_rc = oktin_check_sm80_arch();
    if (arch_rc != 0) {
        return arch_rc;
    }
    unsigned blocks = (unsigned)(((size_t)n + 255u) / 256u);
    kernel_qwen4_sigmoid_scale_f32<<<blocks, 256, 0, stream>>>(out, gate_scalar, n);
    return (int)cudaGetLastError();
}

} // extern "C"
