#include "d2s/train_kernels.hpp"

#if D2S_USE_HIP

#include <cmath>
#include <cstdint>

namespace d2s {

namespace {

using bf16x16 = short __attribute__((ext_vector_type(16)));
using f32x8   = float __attribute__((ext_vector_type(8)));

static constexpr float kFaLog2E = 1.4426950408889634074f;
static constexpr float kHeadScale128 = 0.08838834764831845f; // 1 / sqrt(128)
static constexpr int kHeadDim = 128;

__device__ __forceinline__ float bf16_to_f32(hip_bfloat16 v) {
    uint32_t u = static_cast<uint32_t>(v.data) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ hip_bfloat16 f32_to_bf16(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        hip_bfloat16 r;
        r.data = static_cast<uint16_t>((u >> 16) | 0x0040U);
        return r;
    }
    uint32_t lsb = (u >> 16) & 1U;
    u += 0x7fffU + lsb;
    hip_bfloat16 r;
    r.data = static_cast<uint16_t>(u >> 16);
    return r;
}

__device__ __forceinline__ float halfwarp_max16(float v) {
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ float halfwarp_sum16(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// =============================================================================
// 0. D_vec[M, H_q] = dot(dO, O) in FP32
// =============================================================================
__global__ void __launch_bounds__(128) k_train_fa_dvec_bf16(
    const hip_bfloat16* __restrict__ O,
    const hip_bfloat16* __restrict__ dO,
    float* __restrict__ D_vec,
    int M, int H_q) {

    const int warp_global = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= M * H_q) return;

    const hip_bfloat16* oh = O + static_cast<size_t>(warp_global) * kHeadDim;
    const hip_bfloat16* doh = dO + static_cast<size_t>(warp_global) * kHeadDim;

    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int d = lane * 4 + j;
        s = fmaf(bf16_to_f32(oh[d]), bf16_to_f32(doh[d]), s);
    }
    s = wave32_sum(s);
    if (lane == 0) D_vec[warp_global] = s;
}

// =============================================================================
// 1. Wave32 BF16 WMMA Causal NoPE FlashAttention-2 Forward (D=128, 3:1 GQA)
//    1 block = 4 warps (128 threads) = Br=16 query tokens x 1 head h.
//    Each warp owns D_SLICE=32 (D_TILES=2) -> ZERO register spills!
// =============================================================================
__global__ void __launch_bounds__(128) k_train_nope_gqa_fa2_fwd_bf16(
    const hip_bfloat16* __restrict__ qkv, // [B*S, qkv_stride]
    int qkv_stride,
    hip_bfloat16* __restrict__ O,         // [B*S, H_q * 128]
    float* __restrict__ LSE,              // [B*S, H_q]
    const int32_t* __restrict__ doc_ids,  // optional [B*S]
    int S, int H_q, int H_kv) {

    constexpr int D_SLICE = 32;
    constexpr int D_TILES = 2;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;  // 0..3
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int q_tile = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int kv_h = h / (H_q / H_kv);

    const int q_base = q_tile * 16;
    if (q_base >= S) return;
    const size_t seq_base = static_cast<size_t>(b) * S;
    const int q_off_col = h * kHeadDim;
    const int k_off_col = H_q * kHeadDim + kv_h * kHeadDim;
    const int v_off_col = (H_q + H_kv) * kHeadDim + kv_h * kHeadDim;

    __shared__ hip_bfloat16 s_kv[16][kHeadDim + 8];
    __shared__ float        s_mat[4][16][16];
    __shared__ hip_bfloat16 s_p[16][16];
    __shared__ int32_t      s_qdoc[16];
    __shared__ int32_t      s_kdoc[16];

    if (tid < 16) {
        int qp = q_base + tid;
        s_qdoc[tid] = (doc_ids && qp < S) ? doc_ids[seq_base + qp] : 0;
    }

    // Load Q[16, 32] into registers for this warp
    const int d_off = wid * D_SLICE;
    bf16x16 q_reg[D_TILES];
    const int q_pos_l16 = q_base + l16;
    if (q_pos_l16 < S) {
        const hip_bfloat16* qr = qkv + (seq_base + q_pos_l16) * qkv_stride + q_off_col + d_off;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            q_reg[dt] = *reinterpret_cast<const bf16x16*>(qr + dt * 16);
        }
    } else {
        bf16x16 z = {};
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) q_reg[dt] = z;
    }

    float m_row[8];
    float l_row[8];
    f32x8 o_acc[D_TILES];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { m_row[r] = -1e30f; l_row[r] = 0.0f; }
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) o_acc[dt] = {0, 0, 0, 0, 0, 0, 0, 0};

    __syncthreads();

    int q_doc_min = 0, q_doc_max = 0;
    if (doc_ids) {
        q_doc_min = 0x7fffffff;
        q_doc_max = -0x7fffffff;
        for (int i = 0; i < 16 && q_base + i < S; ++i) {
            int d_id = s_qdoc[i];
            if (d_id < q_doc_min) q_doc_min = d_id;
            if (d_id > q_doc_max) q_doc_max = d_id;
        }
    }

    for (int k_tile = 0; k_tile <= q_tile; ++k_tile) {
        const int k_base = k_tile * 16;
        if (doc_ids) {
            if (tid < 16) {
                int kp = k_base + tid;
                s_kdoc[tid] = (kp < S) ? doc_ids[seq_base + kp] : -1;
            }
            __syncthreads();
            int k_doc_min = 0x7fffffff, k_doc_max = -0x7fffffff;
            for (int i = 0; i < 16 && k_base + i < S; ++i) {
                int d_id = s_kdoc[i];
                if (d_id < k_doc_min) k_doc_min = d_id;
                if (d_id > k_doc_max) k_doc_max = d_id;
            }
            if (k_doc_max < q_doc_min || k_doc_min > q_doc_max) {
                __syncthreads();
                continue;
            }
        }

        // Load K[16, 128] into s_kv (128 threads x 2 uint4 = 2048 bf16)
        for (int idx = tid; idx < 16 * 16; idx += 128) {
            int kr = idx >> 4;
            int kc8 = (idx & 15) << 3;
            int k_pos = k_base + kr;
            if (k_pos < S) {
                const hip_bfloat16* ks = qkv + (seq_base + k_pos) * qkv_stride + k_off_col + kc8;
                *reinterpret_cast<uint4*>(&s_kv[kr][kc8]) = *reinterpret_cast<const uint4*>(ks);
            } else {
                *reinterpret_cast<uint4*>(&s_kv[kr][kc8]) = uint4{0, 0, 0, 0};
            }
        }
        __syncthreads();

        // S_partial = Q_slice @ K_slice^T
        f32x8 s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            bf16x16 kf = *reinterpret_cast<const bf16x16*>(&s_kv[l16][d_off + dt * 16]);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_reg[dt], kf, s_acc);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_mat[wid][r * 2 + hi][l16] = s_acc[r];
        }
        __syncthreads();

        // Reduce across 4 warps + Online Softmax + write s_p[16][16]
        const int k_pos = k_base + l16;
        const int32_t k_doc = doc_ids ? s_kdoc[l16] : 0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int qr = r * 2 + hi;
            const int q_pos = q_base + qr;
            float val = (s_mat[0][qr][l16] + s_mat[1][qr][l16] +
                         s_mat[2][qr][l16] + s_mat[3][qr][l16]) * kHeadScale128;
            bool valid = (q_pos < S) && (k_pos < S) && (k_pos <= q_pos);
            if (valid && doc_ids) valid = (s_qdoc[qr] == k_doc);
            if (!valid) val = -1e30f;

            float tile_max = halfwarp_max16(val);
            float m_new = fmaxf(m_row[r], tile_max);
            float alpha = (m_row[r] > -1e29f) ? exp2f((m_row[r] - m_new) * kFaLog2E) : 0.0f;
            float p = (valid && m_new > -1e29f) ? exp2f((val - m_new) * kFaLog2E) : 0.0f;
            float l_tile = halfwarp_sum16(p);

            l_row[r] = l_row[r] * alpha + l_tile;
            m_row[r] = m_new;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) o_acc[dt][r] *= alpha;

            if (wid == 0) s_p[qr][l16] = f32_to_bf16(p);
        }
        __syncthreads();

        // Load V[16, 128] into s_kv
        for (int idx = tid; idx < 16 * 16; idx += 128) {
            int vr = idx >> 4;
            int vc8 = (idx & 15) << 3;
            int v_pos = k_base + vr;
            if (v_pos < S) {
                const hip_bfloat16* vs = qkv + (seq_base + v_pos) * qkv_stride + v_off_col + vc8;
                *reinterpret_cast<uint4*>(&s_kv[vr][vc8]) = *reinterpret_cast<const uint4*>(vs);
            } else {
                *reinterpret_cast<uint4*>(&s_kv[vr][vc8]) = uint4{0, 0, 0, 0};
            }
        }
        __syncthreads();

        // O_acc += P[16, 16] @ V[16, 32]
        bf16x16 pf = *reinterpret_cast<const bf16x16*>(&s_p[l16][0]);
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            bf16x16 vf;
            const int d_col = d_off + dt * 16 + l16;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                vf[k] = static_cast<short>(s_kv[k][d_col].data);
            }
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf, vf, o_acc[dt]);
        }
        __syncthreads();
    }

    // Write normalized O and FP32 LSE
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int qr = r * 2 + hi;
        const int q_pos = q_base + qr;
        if (q_pos >= S) continue;
        float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        hip_bfloat16* orow = O + ((seq_base + q_pos) * H_q + h) * kHeadDim + d_off;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            orow[dt * 16 + l16] = f32_to_bf16(o_acc[dt][r] * inv_l);
        }
        if (wid == 0 && l16 == 0) {
            LSE[(seq_base + q_pos) * H_q + h] =
                (l_row[r] > 0.0f) ? (m_row[r] + logf(l_row[r])) : -1e30f;
        }
    }
}

// =============================================================================
// 2. Zero-Atomic Causal FlashAttention-2 Backward Pass 1: dQ
//    1 block = 4 warps (128 threads) = (q_tile, h, b)
// =============================================================================
__global__ void __launch_bounds__(128) k_train_nope_gqa_fa2_bwd_dq_bf16(
    const hip_bfloat16* __restrict__ qkv,
    int qkv_stride,
    const hip_bfloat16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    hip_bfloat16* __restrict__ d_qkv,
    const int32_t* __restrict__ doc_ids,
    int S, int H_q, int H_kv) {

    constexpr int D_SLICE = 32;
    constexpr int D_TILES = 2;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int q_tile = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int kv_h = h / (H_q / H_kv);

    const int q_base = q_tile * 16;
    if (q_base >= S) return;
    const size_t seq_base = static_cast<size_t>(b) * S;
    const int q_off_col = h * kHeadDim;
    const int k_off_col = H_q * kHeadDim + kv_h * kHeadDim;
    const int v_off_col = (H_q + H_kv) * kHeadDim + kv_h * kHeadDim;

    __shared__ hip_bfloat16 s_k[16][kHeadDim + 8];
    __shared__ hip_bfloat16 s_v[16][kHeadDim + 8];
    __shared__ float        s_mat[4][16][16];
    __shared__ float        s_p[16][16];
    __shared__ hip_bfloat16 s_ds[16][16];
    __shared__ int32_t      s_qdoc[16];
    __shared__ int32_t      s_kdoc[16];

    if (tid < 16) {
        int qp = q_base + tid;
        s_qdoc[tid] = (doc_ids && qp < S) ? doc_ids[seq_base + qp] : 0;
    }

    const int d_off = wid * D_SLICE;
    bf16x16 q_reg[D_TILES], do_reg[D_TILES];
    const int q_pos_l16 = q_base + l16;
    if (q_pos_l16 < S) {
        const hip_bfloat16* qr = qkv + (seq_base + q_pos_l16) * qkv_stride + q_off_col + d_off;
        const hip_bfloat16* dor = dO + ((seq_base + q_pos_l16) * H_q + h) * kHeadDim + d_off;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            q_reg[dt] = *reinterpret_cast<const bf16x16*>(qr + dt * 16);
            do_reg[dt] = *reinterpret_cast<const bf16x16*>(dor + dt * 16);
        }
    } else {
        bf16x16 z = {};
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) { q_reg[dt] = z; do_reg[dt] = z; }
    }

    float lse_reg[8], dvec_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int qp = q_base + r * 2 + hi;
        if (qp < S) {
            lse_reg[r] = LSE[(seq_base + qp) * H_q + h];
            dvec_reg[r] = D_vec[(seq_base + qp) * H_q + h];
        } else {
            lse_reg[r] = 0.0f;
            dvec_reg[r] = 0.0f;
        }
    }

    f32x8 dq_acc[D_TILES];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) dq_acc[dt] = {0, 0, 0, 0, 0, 0, 0, 0};

    __syncthreads();

    int q_doc_min = 0, q_doc_max = 0;
    if (doc_ids) {
        q_doc_min = 0x7fffffff;
        q_doc_max = -0x7fffffff;
        for (int i = 0; i < 16 && q_base + i < S; ++i) {
            int d_id = s_qdoc[i];
            if (d_id < q_doc_min) q_doc_min = d_id;
            if (d_id > q_doc_max) q_doc_max = d_id;
        }
    }

    for (int k_tile = 0; k_tile <= q_tile; ++k_tile) {
        const int k_base = k_tile * 16;
        if (doc_ids) {
            if (tid < 16) {
                int kp = k_base + tid;
                s_kdoc[tid] = (kp < S) ? doc_ids[seq_base + kp] : -1;
            }
            __syncthreads();
            int k_doc_min = 0x7fffffff, k_doc_max = -0x7fffffff;
            for (int i = 0; i < 16 && k_base + i < S; ++i) {
                int d_id = s_kdoc[i];
                if (d_id < k_doc_min) k_doc_min = d_id;
                if (d_id > k_doc_max) k_doc_max = d_id;
            }
            if (k_doc_max < q_doc_min || k_doc_min > q_doc_max) {
                __syncthreads();
                continue;
            }
        }

        // Load K and V into s_k and s_v
        for (int idx = tid; idx < 16 * 16; idx += 128) {
            int kr = idx >> 4;
            int kc8 = (idx & 15) << 3;
            int k_pos = k_base + kr;
            if (k_pos < S) {
                const hip_bfloat16* row_qkv = qkv + (seq_base + k_pos) * qkv_stride;
                *reinterpret_cast<uint4*>(&s_k[kr][kc8]) = *reinterpret_cast<const uint4*>(row_qkv + k_off_col + kc8);
                *reinterpret_cast<uint4*>(&s_v[kr][kc8]) = *reinterpret_cast<const uint4*>(row_qkv + v_off_col + kc8);
            } else {
                *reinterpret_cast<uint4*>(&s_k[kr][kc8]) = uint4{0, 0, 0, 0};
                *reinterpret_cast<uint4*>(&s_v[kr][kc8]) = uint4{0, 0, 0, 0};
            }
        }
        __syncthreads();

        // 1) S = Q @ K^T
        f32x8 s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            bf16x16 kf = *reinterpret_cast<const bf16x16*>(&s_k[l16][d_off + dt * 16]);
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_reg[dt], kf, s_acc);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) s_mat[wid][r * 2 + hi][l16] = s_acc[r];
        __syncthreads();

        if (wid == 0) {
            const int k_pos = k_base + l16;
            const int32_t k_doc = doc_ids ? s_kdoc[l16] : 0;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int qr = r * 2 + hi;
                const int q_pos = q_base + qr;
                bool valid = (q_pos < S) && (k_pos < S) && (k_pos <= q_pos);
                if (valid && doc_ids) valid = (s_qdoc[qr] == k_doc);
                float p = 0.0f;
                if (valid) {
                    float val = (s_mat[0][qr][l16] + s_mat[1][qr][l16] +
                                 s_mat[2][qr][l16] + s_mat[3][qr][l16]) * kHeadScale128;
                    p = exp2f((val - lse_reg[r]) * kFaLog2E);
                }
                s_p[qr][l16] = p;
            }
        }
        __syncthreads();

        // 2) dP = dO @ V^T
        f32x8 dp_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            bf16x16 vf = *reinterpret_cast<const bf16x16*>(&s_v[l16][d_off + dt * 16]);
            dp_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(do_reg[dt], vf, dp_acc);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) s_mat[wid][r * 2 + hi][l16] = dp_acc[r];
        __syncthreads();

        if (wid == 0) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int qr = r * 2 + hi;
                float dp_val = s_mat[0][qr][l16] + s_mat[1][qr][l16] +
                               s_mat[2][qr][l16] + s_mat[3][qr][l16];
                float ds_val = s_p[qr][l16] * (dp_val - dvec_reg[r]) * kHeadScale128;
                s_ds[qr][l16] = f32_to_bf16(ds_val);
            }
        }
        __syncthreads();

        // 3) dQ_acc += dS[16, 16] @ K[16, 32]
        bf16x16 dsf = *reinterpret_cast<const bf16x16*>(&s_ds[l16][0]);
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            bf16x16 kfT;
            const int d_col = d_off + dt * 16 + l16;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                kfT[k] = static_cast<short>(s_k[k][d_col].data);
            }
            dq_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(dsf, kfT, dq_acc[dt]);
        }
        __syncthreads();
    }

    // Write dQ directly into d_qkv (ZERO atomics!)
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int qr = r * 2 + hi;
        const int q_pos = q_base + qr;
        if (q_pos >= S) continue;
        hip_bfloat16* dq_row = d_qkv + (seq_base + q_pos) * qkv_stride + q_off_col + d_off;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            dq_row[dt * 16 + l16] = f32_to_bf16(dq_acc[dt][r]);
        }
    }
}

// =============================================================================
// 3. Zero-Atomic Causal FlashAttention-2 Backward Pass 2: dK & dV (3:1 GQA)
//    1 block = 4 warps (128 threads) = (k_tile, kv_h, b)
//    Loops over all g = 0..(H_q/H_kv - 1) query heads sharing kv_h -> ZERO atomics!
// =============================================================================
__global__ void __launch_bounds__(128) k_train_nope_gqa_fa2_bwd_dkv_bf16(
    const hip_bfloat16* __restrict__ qkv,
    int qkv_stride,
    const hip_bfloat16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    hip_bfloat16* __restrict__ d_qkv,
    const int32_t* __restrict__ doc_ids,
    int S, int H_q, int H_kv) {

    constexpr int D_SLICE = 32;
    constexpr int D_TILES = 2;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int k_tile = static_cast<int>(blockIdx.x);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int group_size = H_q / H_kv;

    const int k_base = k_tile * 16;
    if (k_base >= S) return;
    const size_t seq_base = static_cast<size_t>(b) * S;
    const int k_off_col = H_q * kHeadDim + kv_h * kHeadDim;
    const int v_off_col = (H_q + H_kv) * kHeadDim + kv_h * kHeadDim;
    const int num_q_tiles = (S + 15) >> 4;

    __shared__ hip_bfloat16 s_q[16][kHeadDim + 8];
    __shared__ hip_bfloat16 s_do[16][kHeadDim + 8];
    __shared__ float        s_mat[4][16][16];
    __shared__ hip_bfloat16 s_pT[16][16];
    __shared__ hip_bfloat16 s_dsT[16][16];
    __shared__ float        s_lse[16];
    __shared__ float        s_dvec[16];
    __shared__ int32_t      s_kdoc[16];
    __shared__ int32_t      s_qdoc[16];

    if (tid < 16) {
        int kp = k_base + tid;
        s_kdoc[tid] = (doc_ids && kp < S) ? doc_ids[seq_base + kp] : 0;
    }

    // Load K[16, 32] and V[16, 32] into registers for this warp
    const int d_off = wid * D_SLICE;
    bf16x16 k_reg[D_TILES], v_reg[D_TILES];
    const int k_pos_l16 = k_base + l16;
    if (k_pos_l16 < S) {
        const hip_bfloat16* row_qkv = qkv + (seq_base + k_pos_l16) * qkv_stride;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            k_reg[dt] = *reinterpret_cast<const bf16x16*>(row_qkv + k_off_col + d_off + dt * 16);
            v_reg[dt] = *reinterpret_cast<const bf16x16*>(row_qkv + v_off_col + d_off + dt * 16);
        }
    } else {
        bf16x16 z = {};
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) { k_reg[dt] = z; v_reg[dt] = z; }
    }

    f32x8 dk_acc[D_TILES], dv_acc[D_TILES];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        dk_acc[dt] = {0, 0, 0, 0, 0, 0, 0, 0};
        dv_acc[dt] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    __syncthreads();

    int k_doc_min = 0, k_doc_max = 0;
    if (doc_ids) {
        k_doc_min = 0x7fffffff;
        k_doc_max = -0x7fffffff;
        for (int i = 0; i < 16 && k_base + i < S; ++i) {
            int d_id = s_kdoc[i];
            if (d_id < k_doc_min) k_doc_min = d_id;
            if (d_id > k_doc_max) k_doc_max = d_id;
        }
    }

    for (int g = 0; g < group_size; ++g) {
        const int h = kv_h * group_size + g;
        const int q_off_col = h * kHeadDim;

        for (int q_tile = k_tile; q_tile < num_q_tiles; ++q_tile) {
            const int q_base = q_tile * 16;
            if (doc_ids) {
                if (tid < 16) {
                    int qp = q_base + tid;
                    s_qdoc[tid] = (qp < S) ? doc_ids[seq_base + qp] : -1;
                }
                __syncthreads();
                int q_doc_min = 0x7fffffff, q_doc_max = -0x7fffffff;
                for (int i = 0; i < 16 && q_base + i < S; ++i) {
                    int d_id = s_qdoc[i];
                    if (d_id < q_doc_min) q_doc_min = d_id;
                    if (d_id > q_doc_max) q_doc_max = d_id;
                }
                if (q_doc_max < k_doc_min || q_doc_min > k_doc_max) {
                    __syncthreads();
                    continue;
                }
            }

            if (tid < 16) {
                int qp = q_base + tid;
                if (qp < S) {
                    s_lse[tid] = LSE[(seq_base + qp) * H_q + h];
                    s_dvec[tid] = D_vec[(seq_base + qp) * H_q + h];
                } else {
                    s_lse[tid] = 0.0f;
                    s_dvec[tid] = 0.0f;
                }
            }
            for (int idx = tid; idx < 16 * 16; idx += 128) {
                int qr = idx >> 4;
                int qc8 = (idx & 15) << 3;
                int q_pos = q_base + qr;
                if (q_pos < S) {
                    const hip_bfloat16* qs = qkv + (seq_base + q_pos) * qkv_stride + q_off_col + qc8;
                    const hip_bfloat16* dos = dO + ((seq_base + q_pos) * H_q + h) * kHeadDim + qc8;
                    *reinterpret_cast<uint4*>(&s_q[qr][qc8]) = *reinterpret_cast<const uint4*>(qs);
                    *reinterpret_cast<uint4*>(&s_do[qr][qc8]) = *reinterpret_cast<const uint4*>(dos);
                } else {
                    *reinterpret_cast<uint4*>(&s_q[qr][qc8]) = uint4{0, 0, 0, 0};
                    *reinterpret_cast<uint4*>(&s_do[qr][qc8]) = uint4{0, 0, 0, 0};
                }
            }
            __syncthreads();

            // 1) S_T[k, q] = K @ Q^T
            f32x8 st_acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                bf16x16 qf = *reinterpret_cast<const bf16x16*>(&s_q[l16][d_off + dt * 16]);
                st_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(k_reg[dt], qf, st_acc);
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) s_mat[wid][r * 2 + hi][l16] = st_acc[r];
            __syncthreads();

            // Compute P_T[k, q] in registers (wid == 0 writes s_pT)
            float p_local[8];
            if (wid == 0) {
                const int q_pos = q_base + l16;
                const int32_t q_doc = doc_ids ? s_qdoc[l16] : 0;
                const float lse_q = s_lse[l16];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int kr = r * 2 + hi;
                    const int k_pos = k_base + kr;
                    bool valid = (q_pos < S) && (k_pos < S) && (k_pos <= q_pos);
                    if (valid && doc_ids) valid = (s_kdoc[kr] == q_doc);
                    float p = 0.0f;
                    if (valid) {
                        float val = (s_mat[0][kr][l16] + s_mat[1][kr][l16] +
                                     s_mat[2][kr][l16] + s_mat[3][kr][l16]) * kHeadScale128;
                        p = exp2f((val - lse_q) * kFaLog2E);
                    }
                    p_local[r] = p;
                    s_pT[kr][l16] = f32_to_bf16(p);
                }
            }
            __syncthreads();

            // 2) dP_T[k, q] = V @ dO^T
            f32x8 dpt_acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                bf16x16 dof = *reinterpret_cast<const bf16x16*>(&s_do[l16][d_off + dt * 16]);
                dpt_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(v_reg[dt], dof, dpt_acc);
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) s_mat[wid][r * 2 + hi][l16] = dpt_acc[r];
            __syncthreads();

            if (wid == 0) {
                const float dv_q = s_dvec[l16];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int kr = r * 2 + hi;
                    float dp_val = s_mat[0][kr][l16] + s_mat[1][kr][l16] +
                                   s_mat[2][kr][l16] + s_mat[3][kr][l16];
                    float ds_val = p_local[r] * (dp_val - dv_q) * kHeadScale128;
                    s_dsT[kr][l16] = f32_to_bf16(ds_val);
                }
            }
            __syncthreads();

            // 3) dV_acc += P_T[16_k, 16_q] @ dO[16_q, 32_d]
            //    dK_acc += dS_T[16_k, 16_q] @ Q[16_q, 32_d]
            bf16x16 pTf = *reinterpret_cast<const bf16x16*>(&s_pT[l16][0]);
            bf16x16 dsTf = *reinterpret_cast<const bf16x16*>(&s_dsT[l16][0]);
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                bf16x16 doT, qT;
                const int d_col = d_off + dt * 16 + l16;
                #pragma unroll
                for (int q = 0; q < 16; ++q) {
                    doT[q] = static_cast<short>(s_do[q][d_col].data);
                    qT[q]  = static_cast<short>(s_q[q][d_col].data);
                }
                dv_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pTf, doT, dv_acc[dt]);
                dk_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(dsTf, qT, dk_acc[dt]);
            }
            __syncthreads();
        }
    }

    // Write dK and dV directly into d_qkv (ZERO atomics!)
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int kr = r * 2 + hi;
        const int k_pos = k_base + kr;
        if (k_pos >= S) continue;
        hip_bfloat16* row_dqkv = d_qkv + (seq_base + k_pos) * qkv_stride;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            row_dqkv[k_off_col + d_off + dt * 16 + l16] = f32_to_bf16(dk_acc[dt][r]);
            row_dqkv[v_off_col + d_off + dt * 16 + l16] = f32_to_bf16(dv_acc[dt][r]);
        }
    }
}

} // namespace

void launch_train_nope_gqa_fa2_fwd_bf16(
    const hip_bfloat16* qkv, int qkv_stride,
    hip_bfloat16* O, float* LSE, const int32_t* doc_ids,
    int B, int S, int H_q, int H_kv, hipStream_t stream) {
    if (B <= 0 || S <= 0) return;
    int num_q_tiles = (S + 15) >> 4;
    hipLaunchKernelGGL(k_train_nope_gqa_fa2_fwd_bf16,
                       dim3(num_q_tiles, H_q, B), dim3(128), 0, stream,
                       qkv, qkv_stride, O, LSE, doc_ids, S, H_q, H_kv);
}

void launch_train_nope_gqa_fa2_bwd_bf16(
    const hip_bfloat16* qkv, int qkv_stride,
    const hip_bfloat16* O, const hip_bfloat16* dO,
    const float* LSE, float* D_vec_ws, hip_bfloat16* d_qkv,
    const int32_t* doc_ids, int B, int S, int H_q, int H_kv, hipStream_t stream) {
    if (B <= 0 || S <= 0) return;
    int M = B * S;
    int total_warps = M * H_q;
    int dvec_blocks = (total_warps + 3) >> 2;
    hipLaunchKernelGGL(k_train_fa_dvec_bf16, dim3(dvec_blocks), dim3(128), 0, stream,
                       O, dO, D_vec_ws, M, H_q);

    int num_tiles = (S + 15) >> 4;
    hipLaunchKernelGGL(k_train_nope_gqa_fa2_bwd_dq_bf16,
                       dim3(num_tiles, H_q, B), dim3(128), 0, stream,
                       qkv, qkv_stride, dO, LSE, D_vec_ws, d_qkv, doc_ids, S, H_q, H_kv);

    hipLaunchKernelGGL(k_train_nope_gqa_fa2_bwd_dkv_bf16,
                       dim3(num_tiles, H_kv, B), dim3(128), 0, stream,
                       qkv, qkv_stride, dO, LSE, D_vec_ws, d_qkv, doc_ids, S, H_q, H_kv);
}

} // namespace d2s

#endif // D2S_USE_HIP
