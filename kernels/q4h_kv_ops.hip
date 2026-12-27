#include "d2s/kernels_hip.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace d2s {

namespace {

constexpr int kWaveSize = 32;
constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kInvSqrt128 = 0.08838834764831844f; // 1 / sqrt(128)

using bf16x16 = short __attribute__((ext_vector_type(16)));
using i4x16   = int __attribute__((ext_vector_type(2)));
using i32x8   = int32_t __attribute__((ext_vector_type(8)));
using f32x8   = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float bf16_to_f32(hip_bfloat16 v) {
    return __uint_as_float(static_cast<uint32_t>(v.data) << 16);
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

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_fast(float v0, float v1) {
    uint32_t u0 = __float_as_uint(v0);
    uint32_t u1 = __float_as_uint(v1);
    u0 += 0x7fffU + ((u0 >> 16) & 1U);
    u1 += 0x7fffU + ((u1 >> 16) & 1U);
    return (u0 >> 16) | (u1 & 0xFFFF0000U);
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ float rademacher_sign(uint32_t idx) {
    uint32_t h = idx * 0x9e3779b1U + 0x85ebca6bU;
    h ^= h >> 16;
    h *= 0xc2b2ae35U;
    h ^= h >> 15;
    return (h & 1U) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void wht128_wave32(float& v0, float& v1, float& v2, float& v3, int lane) {
    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        float p0 = __shfl_xor(v0, s, 32);
        float p1 = __shfl_xor(v1, s, 32);
        float p2 = __shfl_xor(v2, s, 32);
        float p3 = __shfl_xor(v3, s, 32);
        bool hi = (lane & s) != 0;
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    {
        float a0 = v0 + v1, a1 = v0 - v1;
        float a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0; v1 = a1; v2 = a2; v3 = a3;
    }
    {
        float b0 = (v0 + v2) * kInvSqrt128;
        float b2 = (v0 - v2) * kInvSqrt128;
        float b1 = (v1 + v3) * kInvSqrt128;
        float b3 = (v1 - v3) * kInvSqrt128;
        v0 = b0; v1 = b1; v2 = b2; v3 = b3;
    }
}

__device__ __forceinline__ int quant_i4(float v, float inv_s) {
    return max(-7, min(7, __float2int_rn(v * inv_s)));
}

__device__ __forceinline__ int unpack_i4(uint32_t word, int nib) {
    return static_cast<int>(word << (28 - (nib << 2))) >> 28;
}

// -----------------------------------------------------------------------------
// 1. NoPE Bidirectional WHT_128 Q4H KV Cache Write (HND + FP16 Scales)
//    Applies orthogonal H = D * H_128 to BOTH K and V (exact for NoPE Attention!),
//    then packs into 4-bit symmetric [-7, +7] (64 bytes/token/head = 1.91x smaller than Q8!).
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(32) kv_cache_write_q4h_kernel(
    const hip_bfloat16* __restrict__ qkv,
    int qkv_stride,
    int q_dim, int kv_dim,
    uint8_t* __restrict__ k_cache_q4h,
    uint8_t* __restrict__ v_cache_q4h,
    __half* __restrict__ k_scales,
    __half* __restrict__ v_scales,
    hip_bfloat16* __restrict__ stash,
    const int32_t* __restrict__ token_seq_ids,
    const int32_t* __restrict__ token_positions,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ loop_counts,
    int T, int kv_stride,
    int num_kv_heads, int head_dim,
    int loop) {

    const int t = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (t >= T || kvh >= num_kv_heads) return;

    const int seq = token_seq_ids[t];
    const int pos = token_positions[t];
    const int slot = state_slots[seq];
    const bool active = (stash == nullptr) || (loop_counts == nullptr) || (loop_counts[t] > loop);

    const hip_bfloat16* kv_in = qkv + static_cast<size_t>(t) * qkv_stride + q_dim + kvh * 128;
    hip_bfloat16* stash_k = stash ? (stash + static_cast<size_t>(t) * (2 * kv_dim) + kvh * 128) : nullptr;
    hip_bfloat16* stash_v = stash_k ? (stash_k + kv_dim) : nullptr;

    hip_bfloat16 kb[4], vb[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int idx = lane + u * 32;
        kb[u] = active ? kv_in[idx]          : stash_k[idx];
        vb[u] = active ? kv_in[kv_dim + idx] : stash_v[idx];
        if (stash_k) {
            stash_k[idx] = kb[u];
            stash_v[idx] = vb[u];
        }
    }

    float k0 = bf16_to_f32(kb[0]) * rademacher_sign(static_cast<uint32_t>(lane));
    float k1 = bf16_to_f32(kb[1]) * rademacher_sign(static_cast<uint32_t>(lane + 32));
    float k2 = bf16_to_f32(kb[2]) * rademacher_sign(static_cast<uint32_t>(lane + 64));
    float k3 = bf16_to_f32(kb[3]) * rademacher_sign(static_cast<uint32_t>(lane + 96));
    wht128_wave32(k0, k1, k2, k3, lane);

    float v0 = bf16_to_f32(vb[0]) * rademacher_sign(static_cast<uint32_t>(lane));
    float v1 = bf16_to_f32(vb[1]) * rademacher_sign(static_cast<uint32_t>(lane + 32));
    float v2 = bf16_to_f32(vb[2]) * rademacher_sign(static_cast<uint32_t>(lane + 64));
    float v3 = bf16_to_f32(vb[3]) * rademacher_sign(static_cast<uint32_t>(lane + 96));
    wht128_wave32(v0, v1, v2, v3, lane);

    __shared__ float s_k[128];
    __shared__ float s_v[128];
    s_k[lane] = k0; s_k[lane + 32] = k1; s_k[lane + 64] = k2; s_k[lane + 96] = k3;
    s_v[lane] = v0; s_v[lane + 32] = v1; s_v[lane + 64] = v2; s_v[lane + 96] = v3;

    float kamax = wave32_max(fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3))));
    float vamax = wave32_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    float ks = (kamax > 1e-12f) ? (kamax / 7.0f) : 0.0f;
    float ki = (kamax > 1e-12f) ? (7.0f / kamax) : 0.0f;
    float vs = (vamax > 1e-12f) ? (vamax / 7.0f) : 0.0f;
    float vi = (vamax > 1e-12f) ? (7.0f / vamax) : 0.0f;
    __builtin_amdgcn_wave_barrier();

    const int b4 = lane << 2;
    uint8_t kp0 = static_cast<uint8_t>((quant_i4(s_k[b4 + 0], ki) & 0xF) | ((quant_i4(s_k[b4 + 1], ki) & 0xF) << 4));
    uint8_t kp1 = static_cast<uint8_t>((quant_i4(s_k[b4 + 2], ki) & 0xF) | ((quant_i4(s_k[b4 + 3], ki) & 0xF) << 4));
    uint8_t vp0 = static_cast<uint8_t>((quant_i4(s_v[b4 + 0], vi) & 0xF) | ((quant_i4(s_v[b4 + 1], vi) & 0xF) << 4));
    uint8_t vp1 = static_cast<uint8_t>((quant_i4(s_v[b4 + 2], vi) & 0xF) | ((quant_i4(s_v[b4 + 3], vi) & 0xF) << 4));

    const size_t head_tok_off = (static_cast<size_t>(slot) * num_kv_heads + kvh) * kv_stride + pos;
    const size_t cache_base = head_tok_off * 64 + (lane << 1);
    *reinterpret_cast<uint16_t*>(k_cache_q4h + cache_base) = static_cast<uint16_t>(kp0 | (static_cast<uint16_t>(kp1) << 8));
    *reinterpret_cast<uint16_t*>(v_cache_q4h + cache_base) = static_cast<uint16_t>(vp0 | (static_cast<uint16_t>(vp1) << 8));

    if (lane == 0) {
        k_scales[head_tok_off] = __float2half(ks);
        v_scales[head_tok_off] = __float2half(vs);
    }
}

// -----------------------------------------------------------------------------
// 2. 1-Wave32 GQA-3 HND Q4H Split-K Decode (v_dot8_i32_iu4 hardware dot8!)
//    - Halves 64K-256K KV DRAM bandwidth vs Q8 (2.57 GB vs 4.98 GB @ 256K K=2!)
//    - 4 subgroups x 8 lanes = 32 lanes, 2x unrolled (512B K + 512B V in flight!)
//    - Output stays in rotated domain until nope_gqa_splitk_q4h_reduce_kernel!
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(32) nope_gqa_splitk_q4h_hnd_1w_kernel(
    const hip_bfloat16* __restrict__ qkv,
    int qkv_stride,
    const uint8_t* __restrict__ k_cache_q4h,
    const uint8_t* __restrict__ v_cache_q4h,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    float* __restrict__ splitk_ws,
    int num_splits,
    const int32_t* __restrict__ token_seq_ids,
    const int32_t* __restrict__ token_positions,
    const int32_t* __restrict__ state_slots,
    int T, int kv_stride,
    int num_q_heads, int num_kv_heads,
    int draft_kv_window) {

    const int t_kvh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int t = t_kvh / num_kv_heads;
    const int kvh = t_kvh % num_kv_heads;
    if (t >= T) return;

    const int lane = static_cast<int>(threadIdx.x);
    const int sg   = lane >> 3; // 0..3
    const int l8   = lane & 7;  // 0..7 (8 bytes = 16 int4 elements)

    const int seq = token_seq_ids[t];
    const int pos = token_positions[t];
    const int kv_len = pos + 1;
    const int slot = state_slots[seq];

    const bool use_window = (draft_kv_window > 0 && kv_len > 64 + draft_kv_window);
    const int eff_start = use_window ? (kv_len - draft_kv_window) : 0;
    const int eff_len = kv_len - eff_start;
    const int chunk = (eff_len + num_splits - 1) / num_splits;
    const int s_begin = eff_start + split * chunk;
    const int s_end = min(kv_len, s_begin + chunk);

    const float scale_log2 = rsqrtf(128.0f) * kLog2E;

    // Rotate & quantize all 3 GQA Q heads into packed int4 (s_qi[3][16] = 192B LDS!)
    __shared__ float   s_qtmp[128];
    __shared__ int32_t s_qi[3][16];
    float q_sc[3];
    int32_t qi[3][2];
    float m_val[3], l_val[3];
    float o[3][16];

    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int qh = kvh * 3 + g;
        const hip_bfloat16* q_ptr = qkv + static_cast<size_t>(t) * qkv_stride + qh * 128;
        float q0 = bf16_to_f32(q_ptr[lane])      * rademacher_sign(static_cast<uint32_t>(lane));
        float q1 = bf16_to_f32(q_ptr[lane + 32]) * rademacher_sign(static_cast<uint32_t>(lane + 32));
        float q2 = bf16_to_f32(q_ptr[lane + 64]) * rademacher_sign(static_cast<uint32_t>(lane + 64));
        float q3 = bf16_to_f32(q_ptr[lane + 96]) * rademacher_sign(static_cast<uint32_t>(lane + 96));
        wht128_wave32(q0, q1, q2, q3, lane);

        s_qtmp[lane] = q0; s_qtmp[lane + 32] = q1; s_qtmp[lane + 64] = q2; s_qtmp[lane + 96] = q3;
        float amax = wave32_max(fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3))));
        q_sc[g] = (amax > 1e-12f) ? ((amax / 7.0f) * scale_log2) : 0.0f;
        float q_inv = (amax > 1e-12f) ? (7.0f / amax) : 0.0f;
        __builtin_amdgcn_wave_barrier();

        if (lane < 16) {
            int b8 = lane << 3;
            uint32_t w = 0;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                uint32_t nib = static_cast<uint32_t>(quant_i4(s_qtmp[b8 + u], q_inv) & 0xF);
                w |= (nib << (u << 2));
            }
            s_qi[g][lane] = static_cast<int32_t>(w);
        }
        __builtin_amdgcn_wave_barrier();
        qi[g][0] = s_qi[g][l8 * 2 + 0];
        qi[g][1] = s_qi[g][l8 * 2 + 1];

        m_val[g] = -1e30f;
        l_val[g] = 0.0f;
        #pragma unroll
        for (int u = 0; u < 16; ++u) o[g][u] = 0.0f;
    }

    const size_t head_base = (static_cast<size_t>(slot) * num_kv_heads + kvh) * kv_stride;
    const uint2* k_u2 = reinterpret_cast<const uint2*>(k_cache_q4h + head_base * 64);
    const uint2* v_u2 = reinterpret_cast<const uint2*>(v_cache_q4h + head_base * 64);
    const __half* k_sc_h = k_scales + head_base;
    const __half* v_sc_h = v_scales + head_base;

    auto process_tok = [&](const uint2 ku, const uint2 vu, float ks, float vs) {
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            int32_t idot = 0;
            idot = __builtin_amdgcn_sudot8(true, qi[g][0], true, static_cast<int32_t>(ku.x), idot, false);
            idot = __builtin_amdgcn_sudot8(true, qi[g][1], true, static_cast<int32_t>(ku.y), idot, false);
            idot += __shfl_xor(idot, 4, 8);
            idot += __shfl_xor(idot, 2, 8);
            idot += __shfl_xor(idot, 1, 8);

            float r = static_cast<float>(idot) * (q_sc[g] * ks);
            float m_new = m_val[g];
            if (m_val[g] <= -1e29f) {
                m_new = r;
                l_val[g] = 0.0f;
                #pragma unroll
                for (int u = 0; u < 16; ++u) o[g][u] = 0.0f;
            } else if (r > m_val[g] + 4.0f) {
                m_new = r;
                float alpha = exp2f(m_val[g] - m_new);
                #pragma unroll
                for (int u = 0; u < 16; ++u) o[g][u] *= alpha;
                l_val[g] *= alpha;
            }
            float pr = exp2f(r - m_new);
            float pv = pr * vs;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                o[g][u]     = fmaf(pv, static_cast<float>(unpack_i4(vu.x, u)), o[g][u]);
                o[g][u + 8] = fmaf(pv, static_cast<float>(unpack_i4(vu.y, u)), o[g][u + 8]);
            }
            l_val[g] += pr;
            m_val[g] = m_new;
        }
    };

    if (use_window && split == 0) {
        // 64 contiguous attention-sink tokens [0..63] processed in 8 bursts
        for (int p0 = 0; p0 < 64; p0 += 8) {
            const size_t idx0 = static_cast<size_t>(p0 + sg) * 8 + l8;
            const size_t idx1 = idx0 + 32;
            uint2 ku0 = k_u2[idx0];
            uint2 ku1 = k_u2[idx1];
            float ks0 = __half2float(k_sc_h[p0 + sg]);
            float ks1 = __half2float(k_sc_h[p0 + 4 + sg]);
            uint2 vu0 = v_u2[idx0];
            uint2 vu1 = v_u2[idx1];
            float vs0 = __half2float(v_sc_h[p0 + sg]);
            float vs1 = __half2float(v_sc_h[p0 + 4 + sg]);
            process_tok(ku0, vu0, ks0, vs0);
            process_tok(ku1, vu1, ks1, vs1);
        }
    }

    int p = s_begin;
    // 2x unrolled 256B bursts (512B K + 512B V in flight = 8 tokens/iter!)
    for (; p + 7 < s_end; p += 8) {
        const size_t idx0 = static_cast<size_t>(p + sg) * 8 + l8;
        const size_t idx1 = idx0 + 32;
        uint2 ku0 = k_u2[idx0];
        uint2 ku1 = k_u2[idx1];
        float ks0 = __half2float(k_sc_h[p + sg]);
        float ks1 = __half2float(k_sc_h[p + 4 + sg]);
        uint2 vu0 = v_u2[idx0];
        uint2 vu1 = v_u2[idx1];
        float vs0 = __half2float(v_sc_h[p + sg]);
        float vs1 = __half2float(v_sc_h[p + 4 + sg]);
        process_tok(ku0, vu0, ks0, vs0);
        process_tok(ku1, vu1, ks1, vs1);
    }
    for (; p + 3 < s_end; p += 4) {
        const size_t idx0 = static_cast<size_t>(p + sg) * 8 + l8;
        uint2 ku0 = k_u2[idx0];
        float ks0 = __half2float(k_sc_h[p + sg]);
        uint2 vu0 = v_u2[idx0];
        float vs0 = __half2float(v_sc_h[p + sg]);
        process_tok(ku0, vu0, ks0, vs0);
    }
    if (p + sg < s_end) {
        const size_t idx0 = static_cast<size_t>(p + sg) * 8 + l8;
        uint2 ku0 = k_u2[idx0];
        float ks0 = __half2float(k_sc_h[p + sg]);
        uint2 vu0 = v_u2[idx0];
        float vs0 = __half2float(v_sc_h[p + sg]);
        process_tok(ku0, vu0, ks0, vs0);
    }

    // Epilogue: merge the 4 subgroups (sg=0..3) into splitk_ws (stays in rotated domain!)
    const size_t ws_stride = 130;
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        float m0 = m_val[g];
        float m_max = m0;
        m_max = fmaxf(m_max, __shfl_xor(m_max, 8, 32));
        m_max = fmaxf(m_max, __shfl_xor(m_max, 16, 32));
        float w = (l_val[g] > 0.0f) ? exp2f(m0 - m_max) : 0.0f;
        float l_tot = l_val[g] * w;
        l_tot += __shfl_xor(l_tot, 8, 32);
        l_tot += __shfl_xor(l_tot, 16, 32);

        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            float ov = o[g][u] * w;
            ov += __shfl_xor(ov, 8, 32);
            ov += __shfl_xor(ov, 16, 32);
            o[g][u] = ov;
        }
        if (sg == 0) {
            const int qh = kvh * 3 + g;
            float* ws = splitk_ws + ((static_cast<size_t>(t) * num_q_heads + qh) * num_splits + split) * ws_stride;
            if (l8 == 0) {
                ws[0] = m_max;
                ws[1] = l_tot;
            }
            float* wo = ws + 2 + (l8 << 4);
            #pragma unroll
            for (int u = 0; u < 16; ++u) wo[u] = o[g][u];
        }
    }
}

// Reduce splits AND apply exact inverse Hadamard O = (O_rot * H_128) * D in registers (0 extra launches!)
__global__ void __launch_bounds__(32) nope_gqa_splitk_q4h_reduce_kernel(
    const float* __restrict__ splitk_ws,
    hip_bfloat16* __restrict__ attn_out,
    int T, int num_q_heads, int num_splits) {

    const int t_qh = static_cast<int>(blockIdx.x);
    const int t = t_qh / num_q_heads;
    const int qh = t_qh % num_q_heads;
    if (t >= T) return;
    const int lane = static_cast<int>(threadIdx.x);

    const size_t ws_stride = 130;
    const float* base = splitk_ws + (static_cast<size_t>(t) * num_q_heads + qh) * num_splits * ws_stride;

    float m_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        float ls = base[s * ws_stride + 1];
        if (ls > 0.0f) m_max = fmaxf(m_max, base[s * ws_stride + 0]);
    }
    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float* ws = base + s * ws_stride;
        float ls = ws[1];
        if (ls > 0.0f) {
            float w = exp2f(ws[0] - m_max);
            l_tot += ls * w;
            const float* wo = ws + 2;
            o0 = fmaf(w, wo[lane],      o0);
            o1 = fmaf(w, wo[lane + 32], o1);
            o2 = fmaf(w, wo[lane + 64], o2);
            o3 = fmaf(w, wo[lane + 96], o3);
        }
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;

    // Exact inverse orthogonal transform: first H_128, then Rademacher D!
    wht128_wave32(o0, o1, o2, o3, lane);
    o0 *= rademacher_sign(static_cast<uint32_t>(lane));
    o1 *= rademacher_sign(static_cast<uint32_t>(lane + 32));
    o2 *= rademacher_sign(static_cast<uint32_t>(lane + 64));
    o3 *= rademacher_sign(static_cast<uint32_t>(lane + 96));

    hip_bfloat16* dst = attn_out + (static_cast<size_t>(t) * num_q_heads + qh) * 128;
    dst[lane]      = f32_to_bf16(o0);
    dst[lane + 32] = f32_to_bf16(o1);
    dst[lane + 64] = f32_to_bf16(o2);
    dst[lane + 96] = f32_to_bf16(o3);
}

// -----------------------------------------------------------------------------
// 3. Shared-KV Q4H FlashDecoding for loop_draft Verify (num_seqs == 1, M = 2..16)
//    Reads 64B/tok Q4H KV ONCE for all M tokens -> output inverse-rotated in reduce!
// -----------------------------------------------------------------------------

template <int M_MAX>
__global__ void __launch_bounds__(96) nope_gqa_splitk_q4h_shared_m_kernel(
    const hip_bfloat16* __restrict__ qkv,
    int qkv_stride,
    const uint8_t* __restrict__ k_cache_q4h,
    const uint8_t* __restrict__ v_cache_q4h,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    float* __restrict__ splitk_ws,
    int num_splits,
    const int32_t* __restrict__ token_positions,
    const int32_t* __restrict__ state_slots,
    int m_offset, int m_count,
    int kv_stride, int num_q_heads, int num_kv_heads) {

    const int kvh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    if (kvh >= num_kv_heads) return;

    const int q_sub = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (q_sub >= 3) return;
    const int qh = kvh * 3 + q_sub;
    const int slot = state_slots[0];

    const float scale_log2 = rsqrtf(128.0f) * kLog2E;

    __shared__ float s_qt[3][128]; // wave-private 512 B
    float q0[M_MAX], q1[M_MAX], q2[M_MAX], q3[M_MAX];
    float o0[M_MAX], o1[M_MAX], o2[M_MAX], o3[M_MAX];
    float m_val[M_MAX], l_val[M_MAX];
    int qpos[M_MAX];
    int min_pos = 0x7fffffff, max_pos = -1;

    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < m_count) {
            int t = m_offset + m;
            int pos = token_positions[t];
            qpos[m] = pos;
            min_pos = min(min_pos, pos);
            max_pos = max(max_pos, pos);
            const hip_bfloat16* qp = qkv + static_cast<size_t>(t) * qkv_stride + qh * 128;
            float r0 = bf16_to_f32(qp[lane])      * rademacher_sign(static_cast<uint32_t>(lane));
            float r1 = bf16_to_f32(qp[lane + 32]) * rademacher_sign(static_cast<uint32_t>(lane + 32));
            float r2 = bf16_to_f32(qp[lane + 64]) * rademacher_sign(static_cast<uint32_t>(lane + 64));
            float r3 = bf16_to_f32(qp[lane + 96]) * rademacher_sign(static_cast<uint32_t>(lane + 96));
            wht128_wave32(r0, r1, r2, r3, lane);
            s_qt[q_sub][lane] = r0; s_qt[q_sub][lane + 32] = r1;
            s_qt[q_sub][lane + 64] = r2; s_qt[q_sub][lane + 96] = r3;
            __builtin_amdgcn_wave_barrier();
            q0[m] = s_qt[q_sub][lane * 4 + 0] * scale_log2;
            q1[m] = s_qt[q_sub][lane * 4 + 1] * scale_log2;
            q2[m] = s_qt[q_sub][lane * 4 + 2] * scale_log2;
            q3[m] = s_qt[q_sub][lane * 4 + 3] * scale_log2;
        } else {
            qpos[m] = -1;
            q0[m] = q1[m] = q2[m] = q3[m] = 0.0f;
        }
        o0[m] = o1[m] = o2[m] = o3[m] = 0.0f;
        m_val[m] = -1e30f;
        l_val[m] = 0.0f;
    }

    const int kv_len = max_pos + 1;
    const int chunk = (kv_len + num_splits - 1) / num_splits;
    const int s_begin = split * chunk;
    const int s_end = min(kv_len, s_begin + chunk);
    const int fast_end = min(s_end, min_pos + 1);

    const size_t sc_base = (static_cast<size_t>(slot) * num_kv_heads + kvh) * kv_stride;
    const size_t kv_base = sc_base * 64 + (lane << 1);

    auto load4_i4 = [](const uint8_t* ptr, float& f0, float& f1, float& f2, float& f3) {
        uint16_t u = *reinterpret_cast<const uint16_t*>(ptr);
        uint32_t w = static_cast<uint32_t>(u);
        f0 = static_cast<float>(unpack_i4(w, 0));
        f1 = static_cast<float>(unpack_i4(w, 1));
        f2 = static_cast<float>(unpack_i4(w, 2));
        f3 = static_cast<float>(unpack_i4(w, 3));
    };

    int p = s_begin;
    for (; p < s_end; ++p) {
        float kf0, kf1, kf2, kf3, vf0, vf1, vf2, vf3;
        load4_i4(k_cache_q4h + kv_base + static_cast<size_t>(p) * 64, kf0, kf1, kf2, kf3);
        load4_i4(v_cache_q4h + kv_base + static_cast<size_t>(p) * 64, vf0, vf1, vf2, vf3);
        float ks = __half2float(k_scales[sc_base + p]);
        float vs = __half2float(v_scales[sc_base + p]);
        const bool all_valid = (p < fast_end);

        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m >= m_count) break;
            if (all_valid || p <= qpos[m]) {
                float dot = fmaf(q0[m], kf0, fmaf(q1[m], kf1, fmaf(q2[m], kf2, q3[m] * kf3))) * ks;
                float r = wave32_sum(dot);
                float m_new = m_val[m];
                if (m_val[m] <= -1e29f) {
                    m_new = r; l_val[m] = 0.0f;
                    o0[m] = o1[m] = o2[m] = o3[m] = 0.0f;
                } else if (r > m_val[m] + 4.0f) {
                    m_new = r;
                    float alpha = exp2f(m_val[m] - m_new);
                    o0[m] *= alpha; o1[m] *= alpha; o2[m] *= alpha; o3[m] *= alpha;
                    l_val[m] *= alpha;
                }
                float pr = exp2f(r - m_new);
                float pv = pr * vs;
                o0[m] = fmaf(pv, vf0, o0[m]);
                o1[m] = fmaf(pv, vf1, o1[m]);
                o2[m] = fmaf(pv, vf2, o2[m]);
                o3[m] = fmaf(pv, vf3, o3[m]);
                l_val[m] += pr;
                m_val[m] = m_new;
            }
        }
    }

    const size_t ws_stride = 130;
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m >= m_count) break;
        int t = m_offset + m;
        float* ws = splitk_ws + ((static_cast<size_t>(t) * num_q_heads + qh) * num_splits + split) * ws_stride;
        if (lane == 0) { ws[0] = m_val[m]; ws[1] = l_val[m]; }
        float* wo = ws + 2 + (lane << 2);
        wo[0] = o0[m]; wo[1] = o1[m]; wo[2] = o2[m]; wo[3] = o3[m];
    }
}

// -----------------------------------------------------------------------------
// 4. Zero-s_p Transposed Wave32 FA2 Q4H Prefill (110.45 TOPS iu4 WMMA K@Q^T!)
//    - 20.5 KB LDS -> 2 blocks/CU!
//    - q_frag shrinks to 16 VGPRs (i4x16[8]), K/V DRAM reads cut in HALF (4 KB/tile)!
//    - Exact forward D*H_128 on Q (in Step 0) + exact inverse H_128*D on O (in Epilogue)!
// -----------------------------------------------------------------------------

__global__ void __launch_bounds__(384, 2) nope_gqa_prefill_fa2_q4h_kernel(
    const hip_bfloat16* __restrict__ qkv,
    int qkv_stride,
    const uint8_t* __restrict__ k_cache_q4h,
    const uint8_t* __restrict__ v_cache_q4h,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    hip_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ token_positions,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ state_slots,
    int num_seqs, int kv_stride,
    int num_q_heads, int num_kv_heads) {

    constexpr int BQ = 64;
    constexpr int BC = 64;
    constexpr int HD = 128;
    constexpr int NTHR = 384;

    const int bx = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int seq = static_cast<int>(blockIdx.z);
    if (seq >= num_seqs || kvh >= num_kv_heads) return;

    const int bos = seq_starts[seq];
    const int eos = seq_starts[seq + 1];
    const int q_len = eos - bos;
    const int seq_num_qt = (q_len + BQ - 1) / BQ;
    if (bx >= seq_num_qt) return;
    const int qt = seq_num_qt - 1 - bx;
    const int q_local0 = qt * BQ;
    const int q_count = min(BQ, q_len - q_local0);

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int q_sub = wid % 3;
    const int qt_w  = wid / 3;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int qh = kvh * 3 + q_sub;
    const int slot = state_slots[seq];

    const float q_scale_log2 = rsqrtf(static_cast<float>(HD)) * kLog2E;

    // Total LDS = 4 KB + 16 KB + 0.5 KB = 20.5 KB (<= 32 KB -> 2 blocks/CU!)
    __shared__ __align__(16) uint8_t      s_k[BC][64];   //  4 KB (raw packed int4, XOR-swizzled 8B)
    __shared__ __align__(16) hip_bfloat16 s_vT[HD][BC];  // 16 KB (reused for Q init & O inverse WHT!)
    __shared__ float s_ksc[BC];                          // 256 B
    __shared__ int   s_qpos[BQ];                         // 256 B

    if (tid < BQ) {
        s_qpos[tid] = (tid < q_count) ? token_positions[bos + q_local0 + tid] : -1;
    }

    // Step 0 (ONCE per block): all 12 waves cooperatively D*H_128-rotate & int4-quantize 192 Q rows!
    // Temporarily borrow s_vT (16 KB) for packed q_i4[3][64][64] (12 KB) + s_k (4 KB) for s_qsc[3][64] (768 B) + s_wtmp[12][128]
    // Note: 12 waves x 128 floats = 6 KB? Just pack via s_k (4 KB = 12 * 128 * 2B = 3 KB bf16? No, 12 waves x 64 B = 768 B!):
    // Better: borrow s_vT[0..95] (12 KB) = q_i4[3][64][64] and s_k (4 KB) = s_qsc[3][64] (768 B) + s_qtmp_u16?
    // Even cleaner: 12 waves x 128 floats = 6144 B -> wait: we have 16384 B in s_vT and 4096 B in s_k = 20480 B!
    //   q_i4[3][64][64] = 12288 B in s_vT[0..95]
    //   s_qsc[3][64]    = 768 B   in s_vT[96..101]
    //   s_wbuf[12][128] (bf16!) = 3072 B in s_k[0..47]! (Wait: float is exact; 12 * 128 * 4 = 6144 B -> run 2 groups of 6 waves: 6 * 128 * 4 = 3072 B in s_k!)
    uint8_t* s_qi4 = reinterpret_cast<uint8_t*>(&s_vT[0][0]);       // 12,288 B
    float*   s_qsc = reinterpret_cast<float*>(&s_vT[96][0]);        //    768 B
    float*   s_qtmp = reinterpret_cast<float*>(&s_k[0][0]);         //  4,096 B = 8 waves x 128 floats!

    for (int pass = 0; pass < 2; ++pass) {
        if ((wid / 6) == pass) {
            int wloc = wid % 6; // 0..5 -> 6 * 128 floats = 3072 B <= 4096 B!
            float* wtmp = s_qtmp + wloc * 128;
            for (int r_idx = wid; r_idx < 3 * BQ; r_idx += 12) {
                int qs = r_idx / BQ;
                int qr = r_idx % BQ;
                uint8_t* q_dst = s_qi4 + r_idx * 64;
                if (qr < q_count) {
                    const hip_bfloat16* qp = qkv + static_cast<size_t>(bos + q_local0 + qr) * qkv_stride + (kvh * 3 + qs) * HD;
                    float v0 = bf16_to_f32(qp[lane])      * rademacher_sign(static_cast<uint32_t>(lane));
                    float v1 = bf16_to_f32(qp[lane + 32]) * rademacher_sign(static_cast<uint32_t>(lane + 32));
                    float v2 = bf16_to_f32(qp[lane + 64]) * rademacher_sign(static_cast<uint32_t>(lane + 64));
                    float v3 = bf16_to_f32(qp[lane + 96]) * rademacher_sign(static_cast<uint32_t>(lane + 96));
                    wht128_wave32(v0, v1, v2, v3, lane);
                    wtmp[lane] = v0; wtmp[lane + 32] = v1; wtmp[lane + 64] = v2; wtmp[lane + 96] = v3;
                    float amax = wave32_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                    float qsc = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
                    float qinv = (amax > 1e-12f) ? (7.0f / amax) : 0.0f;
                    if (lane == 0) s_qsc[r_idx] = qsc * q_scale_log2;
                    __builtin_amdgcn_wave_barrier();
                    int b4 = lane << 2;
                    uint8_t p0 = static_cast<uint8_t>((quant_i4(wtmp[b4 + 0], qinv) & 0xF) | ((quant_i4(wtmp[b4 + 1], qinv) & 0xF) << 4));
                    uint8_t p1 = static_cast<uint8_t>((quant_i4(wtmp[b4 + 2], qinv) & 0xF) | ((quant_i4(wtmp[b4 + 3], qinv) & 0xF) << 4));
                    *reinterpret_cast<uint16_t*>(q_dst + (lane << 1)) = static_cast<uint16_t>(p0 | (static_cast<uint16_t>(p1) << 8));
                } else {
                    if (lane == 0) s_qsc[r_idx] = 0.0f;
                    *reinterpret_cast<uint16_t*>(q_dst + (lane << 1)) = 0;
                }
            }
        }
        __syncthreads();
    }

    const int my_qr = qt_w * 16 + l16;
    const int my_ridx = q_sub * BQ + my_qr;
    const float my_qsc = s_qsc[my_ridx];
    i4x16 q_frag[8]; // ONLY 16 VGPRs (half of Q8's 32 VGPRs!)
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        uint2 qw = *reinterpret_cast<const uint2*>(s_qi4 + my_ridx * 64 + kt * 8);
        q_frag[kt] = {static_cast<int>(qw.x), static_cast<int>(qw.y)};
    }
    __syncthreads(); // Now s_vT & s_k are 100% free for the kv0 loop!

    int min_pos = s_qpos[0];
    int max_pos = s_qpos[0];
    for (int i = 1; i < q_count; ++i) {
        min_pos = min(min_pos, s_qpos[i]);
        max_pos = max(max_pos, s_qpos[i]);
    }
    const int my_qpos = s_qpos[my_qr];

    f32x8 o_acc[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) o_acc[dt] = {0, 0, 0, 0, 0, 0, 0, 0};
    float my_m = -1e30f;
    float my_l = 0.0f;

    const size_t sc_slot_base = (static_cast<size_t>(slot) * num_kv_heads + kvh) * kv_stride;
    const size_t slot_base = sc_slot_base * 64;

    for (int kv0 = 0; kv0 <= max_pos; kv0 += BC) {
        const int tile_len = min(BC, max_pos + 1 - kv0);
        const bool full_causal = (kv0 + BC - 1 <= min_pos);

        // 1a) Direct 4 KB CONTIGUOUS 8B int4 K loads (HALF of Q8!) -> XOR-swizzled s_k[64][64]
        for (int idx = tid; idx < 512; idx += NTHR) {
            int row = idx >> 3;
            int c_blk = idx & 7;
            int sw_col = (c_blk ^ (row & 7)) << 3;
            if (row < tile_len) {
                size_t g_off = slot_base + static_cast<size_t>(kv0 + row) * 64 + (c_blk << 3);
                *reinterpret_cast<uint2*>(&s_k[row][sw_col]) =
                    *reinterpret_cast<const uint2*>(k_cache_q4h + g_off);
            } else {
                *reinterpret_cast<uint2*>(&s_k[row][sw_col]) = uint2{0, 0};
            }
        }

        // 1b) Direct 4 KB CONTIGUOUS 2-row Q4H V loads (HALF of Q8!) -> XOR-swizzled bf16 s_vT[128][64]
        for (int idx = tid; idx < 512; idx += NTHR) {
            int rpair = idx >> 4;
            int col8 = (idx & 15) << 3; // 0..120 step 8 (4 packed bytes!)
            int row0 = rpair << 1;
            int c8 = row0 >> 3;
            int in8 = row0 & 7;
            uint32_t vu0 = 0, vu1 = 0;
            float vs0 = 0.0f, vs1 = 0.0f;
            if (row0 < tile_len) {
                size_t g0 = slot_base + static_cast<size_t>(kv0 + row0) * 64 + (col8 >> 1);
                vs0 = __half2float(v_scales[sc_slot_base + static_cast<size_t>(kv0 + row0)]);
                vu0 = *reinterpret_cast<const uint32_t*>(v_cache_q4h + g0);
            }
            if (row0 + 1 < tile_len) {
                size_t g1 = slot_base + static_cast<size_t>(kv0 + row0 + 1) * 64 + (col8 >> 1);
                vs1 = __half2float(v_scales[sc_slot_base + static_cast<size_t>(kv0 + row0 + 1)]);
                vu1 = *reinterpret_cast<const uint32_t*>(v_cache_q4h + g1);
            }
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int d = col8 + u;
                int sw_col = ((c8 ^ (d & 7)) << 3) | in8;
                *reinterpret_cast<uint32_t*>(&s_vT[d][sw_col]) =
                    f32x2_to_bf16x2_fast(static_cast<float>(unpack_i4(vu0, u)) * vs0,
                                         static_cast<float>(unpack_i4(vu1, u)) * vs1);
            }
        }

        if (tid < BC) {
            s_ksc[tid] = (tid < tile_len)
                ? __half2float(k_scales[sc_slot_base + static_cast<size_t>(kv0 + tid)])
                : 0.0f;
        }
        __syncthreads();

        // 2) S^T = K @ Q^T via 110.45 TOPS iu4 WMMA (2x iu8!)
        i32x8 s_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8 s_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8 s_acc2 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8 s_acc3 = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            int sw_col = (kt ^ (l16 & 7)) << 3;
            uint2 kw0 = *reinterpret_cast<const uint2*>(&s_k[0  + l16][sw_col]);
            uint2 kw1 = *reinterpret_cast<const uint2*>(&s_k[16 + l16][sw_col]);
            i4x16 a0 = {static_cast<int>(kw0.x), static_cast<int>(kw0.y)};
            i4x16 a1 = {static_cast<int>(kw1.x), static_cast<int>(kw1.y)};
            s_acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a0, true, q_frag[kt], s_acc0, false);
            s_acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a1, true, q_frag[kt], s_acc1, false);
            uint2 kw2 = *reinterpret_cast<const uint2*>(&s_k[32 + l16][sw_col]);
            uint2 kw3 = *reinterpret_cast<const uint2*>(&s_k[48 + l16][sw_col]);
            i4x16 a2 = {static_cast<int>(kw2.x), static_cast<int>(kw2.y)};
            i4x16 a3 = {static_cast<int>(kw3.x), static_cast<int>(kw3.y)};
            s_acc2 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a2, true, q_frag[kt], s_acc2, false);
            s_acc3 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a3, true, q_frag[kt], s_acc3, false);
            __builtin_amdgcn_sched_barrier(0);
        }

        // 3) Online Softmax (ksc_p base ptr + immediate offsets -> 0 VGPR spill!)
        const float* ksc_p = s_ksc + hi;
        const int qpos_rel = my_qpos - kv0 - hi;
        const int tlen_rel = tile_len - hi;
        float sc0[8], sc1[8], sc2[8], sc3[8];
        float rm = -1e30f;
        auto scale_tile = [&](const i32x8& sa, float (&sc)[8], int t_off) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = static_cast<float>(sa[i]) * (my_qsc * ksc_p[t_off + 2 * i]);
                if (!full_causal) {
                    int off_e = t_off + 2 * i;
                    if (!(off_e < tlen_rel && off_e <= qpos_rel)) v = -1e30f;
                }
                sc[i] = v;
                rm = fmaxf(rm, v);
            }
        };
        scale_tile(s_acc0, sc0, 0);
        scale_tile(s_acc1, sc1, 16);
        scale_tile(s_acc2, sc2, 32);
        scale_tile(s_acc3, sc3, 48);
        rm = fmaxf(rm, __shfl_xor(rm, 16, 32));

        float m_old = my_m;
        float m_new = m_old;
        float my_alpha = 1.0f;
        if (m_old <= -1e29f) {
            m_new = rm;
            my_alpha = 0.0f;
        } else if (rm > m_old + 4.0f) {
            m_new = rm;
            my_alpha = exp2f(m_old - m_new);
        }
        my_m = m_new;
        my_l *= my_alpha;

        if (__any(my_alpha != 1.0f)) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float a_i = __shfl(my_alpha, i * 2 + hi, 16);
                if (a_i != 1.0f) {
                    #pragma unroll
                    for (int dt = 0; dt < 8; ++dt) o_acc[dt][i] *= a_i;
                }
            }
        }

        uint4 pk0, pk1, pk2, pk3;
        float l_add = 0.0f;
        auto pack_p = [&](const float (&sc)[8]) -> uint4 {
            uint32_t r[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float p0 = (sc[2 * k]     > -1e29f) ? exp2f(sc[2 * k]     - m_new) : 0.0f;
                float p1 = (sc[2 * k + 1] > -1e29f) ? exp2f(sc[2 * k + 1] - m_new) : 0.0f;
                l_add += p0 + p1;
                r[k] = f32x2_to_bf16x2_fast(p0, p1);
            }
            return uint4{r[0], r[1], r[2], r[3]};
        };
        pk0 = pack_p(sc0);
        pk1 = pack_p(sc1);
        pk2 = pack_p(sc2);
        pk3 = pack_p(sc3);
        my_l += l_add;
        __builtin_amdgcn_sched_barrier(0);

        // 4) Register-Only P Assembly + P @ V WMMA (accumulates rotated O_rot = softmax(QK^T) @ (V H)!)
        #pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            uint4 pk = (kt == 0) ? pk0 : ((kt == 1) ? pk1 : ((kt == 2) ? pk2 : pk3));
            uint32_t pka[4] = {pk.x, pk.y, pk.z, pk.w};
            uint32_t ptmp[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t oth = __shfl_xor(pka[k], 16, 32);
                uint32_t ev = (hi == 0) ? pka[k] : oth;
                uint32_t od = (hi == 0) ? oth : pka[k];
                ptmp[2 * k]     = (ev & 0xFFFFu) | ((od & 0xFFFFu) << 16);
                ptmp[2 * k + 1] = (ev >> 16)     | (od & 0xFFFF0000u);
            }
            bf16x16 pf = *reinterpret_cast<const bf16x16*>(ptmp);

            int v_lo = ((kt * 2)     ^ (l16 & 7)) << 3;
            int v_hi = ((kt * 2 + 1) ^ (l16 & 7)) << 3;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d = dt * 16 + l16;
                uint4 vv0 = *reinterpret_cast<const uint4*>(&s_vT[d][v_lo]);
                uint4 vv1 = *reinterpret_cast<const uint4*>(&s_vT[d][v_hi]);
                uint32_t vtmp[8] = {vv0.x, vv0.y, vv0.z, vv0.w, vv1.x, vv1.y, vv1.z, vv1.w};
                bf16x16 vf = *reinterpret_cast<const bf16x16*>(vtmp);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf, vf, o_acc[dt]);
                if ((dt & 1) == 1) __builtin_amdgcn_sched_barrier(0);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
    }

    // 5) Wave-Private Epilogue Inverse Orthogonal Transform: O = (O_rot * H_128) * D!
    //    Reuses s_vT (16 KB) as float s_row[12][2][128] (12 KB) -> zero cross-wave syncs!
    float ls = my_l + __shfl_xor(my_l, 16, 32);
    float my_inv_l = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
    float* s_wrow = reinterpret_cast<float*>(&s_vT[0][0]) + wid * 256;

    #pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        float inv_l = __shfl(my_inv_l, i * 2 + hi, 16);
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            s_wrow[hi * 128 + dt * 16 + l16] = o_acc[dt][i] * inv_l;
        }
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int row = qt_w * 16 + i * 2 + p;
            if (row < q_count) {
                float r0 = s_wrow[p * 128 + lane];
                float r1 = s_wrow[p * 128 + lane + 32];
                float r2 = s_wrow[p * 128 + lane + 64];
                float r3 = s_wrow[p * 128 + lane + 96];
                wht128_wave32(r0, r1, r2, r3, lane);
                r0 *= rademacher_sign(static_cast<uint32_t>(lane));
                r1 *= rademacher_sign(static_cast<uint32_t>(lane + 32));
                r2 *= rademacher_sign(static_cast<uint32_t>(lane + 64));
                r3 *= rademacher_sign(static_cast<uint32_t>(lane + 96));

                int tok = bos + q_local0 + row;
                hip_bfloat16* dst = attn_out + (static_cast<size_t>(tok) * num_q_heads + qh) * HD;
                dst[lane]      = f32_to_bf16(r0);
                dst[lane + 32] = f32_to_bf16(r1);
                dst[lane + 64] = f32_to_bf16(r2);
                dst[lane + 96] = f32_to_bf16(r3);
            }
        }
        __builtin_amdgcn_wave_barrier();
    }
}

} // namespace

// -----------------------------------------------------------------------------
// Host Launchers
// -----------------------------------------------------------------------------

void launch_kv_cache_write_q4h(const hip_bfloat16* qkv,
                               int qkv_stride,
                               int q_dim, int kv_dim,
                               uint8_t* k_cache_q4h,
                               uint8_t* v_cache_q4h,
                               uint16_t* k_scales_f16,
                               uint16_t* v_scales_f16,
                               hip_bfloat16* stash,
                               const int32_t* token_seq_ids,
                               const int32_t* token_positions,
                               const int32_t* state_slots,
                               const int32_t* loop_counts,
                               int T, int kv_stride,
                               int num_kv_heads, int head_dim,
                               int loop,
                               hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(kv_cache_write_q4h_kernel, dim3(T, num_kv_heads), dim3(kWaveSize), 0, stream,
                       qkv, qkv_stride, q_dim, kv_dim,
                       k_cache_q4h, v_cache_q4h,
                       reinterpret_cast<__half*>(k_scales_f16),
                       reinterpret_cast<__half*>(v_scales_f16),
                       stash,
                       token_seq_ids, token_positions, state_slots, loop_counts,
                       T, kv_stride, num_kv_heads, head_dim, loop);
}

void launch_nope_gqa_attention_q4h(const hip_bfloat16* qkv,
                                   int qkv_stride,
                                   const uint8_t* k_cache_q4h,
                                   const uint8_t* v_cache_q4h,
                                   const uint16_t* k_scales_f16,
                                   const uint16_t* v_scales_f16,
                                   hip_bfloat16* attn_out,
                                   float* splitk_workspace,
                                   int max_splits,
                                   const int32_t* token_seq_ids,
                                   const int32_t* token_positions,
                                   const int32_t* seq_starts,
                                   const int32_t* state_slots,
                                   int num_seqs, int max_q_len,
                                   int T, int kv_stride,
                                   int num_q_heads, int num_kv_heads, int head_dim,
                                   hipStream_t stream,
                                   int draft_kv_window) {
    if (T <= 0) return;
    const __half* k_sc = reinterpret_cast<const __half*>(k_scales_f16);
    const __half* v_sc = reinterpret_cast<const __half*>(v_scales_f16);

    if (max_q_len >= 16 && head_dim == 128 && (num_q_heads / num_kv_heads) == 3 && seq_starts != nullptr) {
        dim3 block(384);
        dim3 grid((max_q_len + 63) / 64, num_kv_heads, num_seqs);
        hipLaunchKernelGGL(nope_gqa_prefill_fa2_q4h_kernel, grid, block, 0, stream,
                           qkv, qkv_stride, k_cache_q4h, v_cache_q4h, k_sc, v_sc, attn_out,
                           token_positions, seq_starts, state_slots,
                           num_seqs, kv_stride, num_q_heads, num_kv_heads);
        return;
    }

    // Shared-KV Q4H Split-K for single-sequence multi-token Verify (M=2..16, e.g. loop_draft!)
    if (num_seqs == 1 && T >= 2 && T <= 16 && head_dim == 128 && splitk_workspace != nullptr &&
        (num_q_heads / num_kv_heads) == 3) {
        int num_splits = 20;
        if (kv_stride >= 131072 && max_splits >= 120) num_splits = 120;
        else if (kv_stride >= 65536 && max_splits >= 80) num_splits = 80;
        else if (kv_stride >= 16384 && max_splits >= 40) num_splits = 40;
        else if (max_splits < num_splits) num_splits = max_splits;

        dim3 block(3 * kWaveSize);
        dim3 grid(num_kv_heads, num_splits);
        if (T <= 4) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(nope_gqa_splitk_q4h_shared_m_kernel<4>),
                               grid, block, 0, stream,
                               qkv, qkv_stride, k_cache_q4h, v_cache_q4h, k_sc, v_sc,
                               splitk_workspace, num_splits, token_positions, state_slots,
                               0, T, kv_stride, num_q_heads, num_kv_heads);
        } else {
            for (int m_off = 0; m_off < T; m_off += 8) {
                int mc = std::min(8, T - m_off);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(nope_gqa_splitk_q4h_shared_m_kernel<8>),
                                   grid, block, 0, stream,
                                   qkv, qkv_stride, k_cache_q4h, v_cache_q4h, k_sc, v_sc,
                                   splitk_workspace, num_splits, token_positions, state_slots,
                                   m_off, mc, kv_stride, num_q_heads, num_kv_heads);
            }
        }
        hipLaunchKernelGGL(nope_gqa_splitk_q4h_reduce_kernel,
                           dim3(T * num_q_heads), dim3(kWaveSize), 0, stream,
                           splitk_workspace, attn_out, T, num_q_heads, num_splits);
        return;
    }

    int num_splits = 1;
    if (splitk_workspace != nullptr) {
        if (draft_kv_window > 0 && max_splits >= 20) num_splits = 20;
        else if (T <= 4 && kv_stride >= 131072 && max_splits >= 120) num_splits = 120;
        else if (T <= 4 && kv_stride >= 65536 && max_splits >= 80) num_splits = 80;
        else if (T <= 4 && kv_stride >= 16384 && max_splits >= 40) num_splits = 40;
        else if (T <= 8 && max_splits >= 20) num_splits = 20;
        else if (T <= 16 && max_splits >= 10) num_splits = 10;
    }

    dim3 grid(T * num_kv_heads, num_splits);
    hipLaunchKernelGGL(nope_gqa_splitk_q4h_hnd_1w_kernel, grid, dim3(kWaveSize), 0, stream,
                       qkv, qkv_stride, k_cache_q4h, v_cache_q4h, k_sc, v_sc,
                       splitk_workspace, num_splits,
                       token_seq_ids, token_positions, state_slots,
                       T, kv_stride, num_q_heads, num_kv_heads, draft_kv_window);

    hipLaunchKernelGGL(nope_gqa_splitk_q4h_reduce_kernel,
                       dim3(T * num_q_heads), dim3(kWaveSize), 0, stream,
                       splitk_workspace, attn_out, T, num_q_heads, num_splits);
}

// =============================================================================
// 5. Opt-In NoPE Exact-Bound (k_min, k_max) Block-Sparse Q4H Decode
//    Exploits orthogonal Hadamard-128 invariance:
//      max_{t in blk} (Q . K_t) = max_{t in blk} (Q_rot . K_rot_t)
//                               <= sum_d max(Q_rot_d * mn_d, Q_rot_d * mx_d)
//    Selects Sink(2 blks=64) + Exact-Bound Top-K + Recent(16 blks=512) via 64-bin LDS histogram!
// =============================================================================
namespace {

__global__ void kv_bbox_update_q4h_kernel(
    const uint8_t* __restrict__ k_cache_q4h,
    const __half* __restrict__ k_scales,
    __half* __restrict__ k_bbox_f16, // [max_seqs, num_kv_heads, max_blocks, 2, 128]
    const int32_t* __restrict__ token_positions,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ loop_counts,
    int num_seqs, int kv_stride, int max_blocks,
    int num_kv_heads, int loop) {

    const int blk_off = static_cast<int>(blockIdx.x);
    const int kvh     = static_cast<int>(blockIdx.y);
    const int seq     = static_cast<int>(blockIdx.z);
    const int d       = static_cast<int>(threadIdx.x); // 0..127
    if (seq >= num_seqs || kvh >= num_kv_heads || d >= 128) return;

    const int bos = seq_starts[seq];
    const int eos = seq_starts[seq + 1];
    if (bos >= eos) return;
    if (loop_counts != nullptr && loop != loop_counts[bos] - 1) return;

    const int pos_first = token_positions[bos];
    const int pos_last  = token_positions[eos - 1];
    const int b = (pos_first >> 5) + blk_off;
    if (b > (pos_last >> 5) || b >= max_blocks) return;

    const int slot = state_slots[seq];
    const int p0 = b << 5;
    const int p1 = min(pos_last + 1, p0 + 32);

    const size_t head_base = (static_cast<size_t>(slot) * num_kv_heads + kvh) * kv_stride;
    const uint8_t* k_head = k_cache_q4h + head_base * 64;
    const __half*  s_head = k_scales + head_base;

    float mn = 1e30f;
    float mx = -1e30f;
    const int byte_off = d >> 1;
    const int nib_idx  = d & 1;
    for (int p = p0; p < p1; ++p) {
        const uint8_t packed = k_head[static_cast<size_t>(p) * 64 + byte_off];
        const int qi = unpack_i4(static_cast<uint32_t>(packed), nib_idx);
        const float val = static_cast<float>(qi) * __half2float(s_head[p]);
        mn = fminf(mn, val);
        mx = fmaxf(mx, val);
    }

    const size_t dst = ((static_cast<size_t>(slot) * num_kv_heads + kvh) * max_blocks + b) * 256;
    k_bbox_f16[dst + d]       = __float2half(mn);
    k_bbox_f16[dst + 128 + d] = __float2half(mx);
}

__global__ void __launch_bounds__(256) nope_select_top_blocks_q4h_kernel(
    const hip_bfloat16* __restrict__ qkv,
    int qkv_stride,
    const __half* __restrict__ k_bbox_f16,
    const int32_t* __restrict__ token_seq_ids,
    const int32_t* __restrict__ token_positions,
    const int32_t* __restrict__ state_slots,
    float* __restrict__ scratch_scores,        // [T, num_kv_heads, max_blocks]
    int32_t* __restrict__ sparse_blk_indices,  // [T, num_kv_heads, num_selected]
    int T, int max_blocks,
    int num_kv_heads, int top_k_blocks, int num_selected) {

    constexpr int kSink = 2;
    constexpr int kRecent = 16;
    constexpr int kBins = 64;

    const int kvh  = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x); // 0..255 (8 Wave32s)
    const int wid  = tid >> 5;                      // 0..7
    const int lane = tid & 31;
    if (t >= T || kvh >= num_kv_heads) return;

    const int seq = token_seq_ids[t];
    const int slot = state_slots[seq];
    const int kv_len = token_positions[t] + 1;
    const int total_blks = (kv_len + 31) >> 5;
    int32_t* out_ptr = sparse_blk_indices + (static_cast<size_t>(t) * num_kv_heads + kvh) * num_selected;

    if (total_blks <= num_selected) {
        for (int i = tid; i < num_selected; i += 256) {
            out_ptr[i] = (i < total_blks) ? i : (total_blks - 1);
        }
        return;
    }

    // Step 0: Rotate the 3 GQA Q heads with D*H_128 in parallel (waves 0, 1, 2) into s_q[3][128]
    __shared__ float s_q[3][128];
    if (wid < 3) {
        const int qh = kvh * 3 + wid;
        const hip_bfloat16* qp = qkv + static_cast<size_t>(t) * qkv_stride + qh * 128;
        float q0 = bf16_to_f32(qp[lane])      * rademacher_sign(static_cast<uint32_t>(lane));
        float q1 = bf16_to_f32(qp[lane + 32]) * rademacher_sign(static_cast<uint32_t>(lane + 32));
        float q2 = bf16_to_f32(qp[lane + 64]) * rademacher_sign(static_cast<uint32_t>(lane + 64));
        float q3 = bf16_to_f32(qp[lane + 96]) * rademacher_sign(static_cast<uint32_t>(lane + 96));
        wht128_wave32(q0, q1, q2, q3, lane);
        s_q[wid][lane]      = q0;
        s_q[wid][lane + 32] = q1;
        s_q[wid][lane + 64] = q2;
        s_q[wid][lane + 96] = q3;
    }
    __syncthreads();

    const int d0 = lane << 2;
    float q[3][4];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        q[g][0] = s_q[g][d0 + 0];
        q[g][1] = s_q[g][d0 + 1];
        q[g][2] = s_q[g][d0 + 2];
        q[g][3] = s_q[g][d0 + 3];
    }

    const int mid_start = kSink;
    const int mid_end   = total_blks - kRecent;
    const int mid_cnt   = max(0, mid_end - mid_start);
    const int want_top  = min(top_k_blocks, mid_cnt);

    const __half* bbox_head = k_bbox_f16 + (static_cast<size_t>(slot) * num_kv_heads + kvh) * max_blocks * 256;
    float* sc_buf = scratch_scores + (static_cast<size_t>(t) * num_kv_heads + kvh) * max_blocks;

    // Step 1: Parallel exact upper-bound scoring across all middle blocks (8 Wave32s)
    float local_min = 1e30f;
    float local_max = -1e30f;
    for (int b = mid_start + wid; b < mid_end; b += 8) {
        const __half* bp = bbox_head + static_cast<size_t>(b) * 256;
        const uint2 mn_pk = *reinterpret_cast<const uint2*>(bp + d0);
        const uint2 mx_pk = *reinterpret_cast<const uint2*>(bp + 128 + d0);
        const float2 mn0 = __half22float2(*reinterpret_cast<const __half2*>(&mn_pk.x));
        const float2 mn1 = __half22float2(*reinterpret_cast<const __half2*>(&mn_pk.y));
        const float2 mx0 = __half22float2(*reinterpret_cast<const __half2*>(&mx_pk.x));
        const float2 mx1 = __half22float2(*reinterpret_cast<const __half2*>(&mx_pk.y));

        float best_g = -1e30f;
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float s = fmaxf(q[g][0] * mn0.x, q[g][0] * mx0.x)
                    + fmaxf(q[g][1] * mn0.y, q[g][1] * mx0.y)
                    + fmaxf(q[g][2] * mn1.x, q[g][2] * mx1.x)
                    + fmaxf(q[g][3] * mn1.y, q[g][3] * mx1.y);
            float ub_g = wave32_sum(s);
            if (lane == 0) best_g = fmaxf(best_g, ub_g);
        }
        if (lane == 0) {
            sc_buf[b] = best_g;
            local_min = fminf(local_min, best_g);
            local_max = fmaxf(local_max, best_g);
        }
    }

    __shared__ float s_wmin[8], s_wmax[8];
    __shared__ uint32_t s_hist[kBins];
    __shared__ uint32_t s_out_cnt;
    __shared__ float s_min_v, s_inv_span;
    __shared__ int s_cut_bin;
    if (lane == 0) { s_wmin[wid] = local_min; s_wmax[wid] = local_max; }
    if (tid < kBins) s_hist[tid] = 0u;
    if (tid == 0) s_out_cnt = 0u;
    __syncthreads();

    if (tid == 0) {
        float mn = 1e30f, mx = -1e30f;
        for (int w = 0; w < 8; ++w) { mn = fminf(mn, s_wmin[w]); mx = fmaxf(mx, s_wmax[w]); }
        s_min_v = mn;
        float span = fmaxf(mx - mn, 1e-6f);
        s_inv_span = static_cast<float>(kBins - 1) / span;
    }
    __syncthreads();

    // Step 2: 64-bin descending histogram (bin 0 = highest upper bound!)
    const float mn_v = s_min_v;
    const float inv_sp = s_inv_span;
    for (int b = mid_start + tid; b < mid_end; b += 256) {
        const float v = sc_buf[b];
        const int bin = (kBins - 1) - min(kBins - 1, max(0, static_cast<int>((v - mn_v) * inv_sp)));
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t cum = 0u;
        int cb = kBins - 1;
        for (int bin = 0; bin < kBins; ++bin) {
            cum += s_hist[bin];
            if (static_cast<int>(cum) >= want_top) { cb = bin; break; }
        }
        s_cut_bin = cb;
        for (int i = 0; i < kSink; ++i) out_ptr[i] = i;
        for (int i = 0; i < kRecent; ++i) out_ptr[kSink + want_top + i] = mid_end + i;
    }
    __syncthreads();

    const int cut_bin = s_cut_bin;
    // Pass A: emit strictly-above-cutoff blocks
    for (int b = mid_start + tid; b < mid_end; b += 256) {
        const float v = sc_buf[b];
        const int bin = (kBins - 1) - min(kBins - 1, max(0, static_cast<int>((v - mn_v) * inv_sp)));
        if (bin < cut_bin) {
            uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (static_cast<int>(idx) < want_top) out_ptr[kSink + idx] = b;
        }
    }
    __syncthreads();
    // Pass B: fill remaining quota from cut_bin
    for (int b = mid_start + tid; b < mid_end; b += 256) {
        const float v = sc_buf[b];
        const int bin = (kBins - 1) - min(kBins - 1, max(0, static_cast<int>((v - mn_v) * inv_sp)));
        if (bin == cut_bin) {
            uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if (static_cast<int>(idx) < want_top) out_ptr[kSink + idx] = b;
        }
    }
}

__global__ void __launch_bounds__(32) nope_gqa_splitk_q4h_sparse_1w_kernel(
    const hip_bfloat16* __restrict__ qkv,
    int qkv_stride,
    const uint8_t* __restrict__ k_cache_q4h,
    const uint8_t* __restrict__ v_cache_q4h,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int32_t* __restrict__ sparse_blk_indices,
    int num_selected,
    float* __restrict__ splitk_ws,
    int num_splits,
    const int32_t* __restrict__ token_seq_ids,
    const int32_t* __restrict__ token_positions,
    const int32_t* __restrict__ state_slots,
    int T, int kv_stride,
    int num_q_heads, int num_kv_heads) {

    const int t_kvh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int t = t_kvh / num_kv_heads;
    const int kvh = t_kvh % num_kv_heads;
    if (t >= T) return;

    const int lane = static_cast<int>(threadIdx.x);
    const int sg   = lane >> 3;
    const int l8   = lane & 7;

    const int seq = token_seq_ids[t];
    const int pos = token_positions[t];
    const int kv_len = pos + 1;
    const int total_blks = (kv_len + 31) >> 5;
    const int eff_sel = min(num_selected, total_blks);
    const int slot = state_slots[seq];

    const int b_chunk = (eff_sel + num_splits - 1) / num_splits;
    const int sb_begin = split * b_chunk;
    const int sb_end   = min(eff_sel, sb_begin + b_chunk);

    const float scale_log2 = rsqrtf(128.0f) * kLog2E;

    __shared__ float   s_qtmp[128];
    __shared__ int32_t s_qi[3][16];
    float q_sc[3];
    int32_t qi[3][2];
    float m_val[3], l_val[3];
    float o[3][16];

    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int qh = kvh * 3 + g;
        const hip_bfloat16* q_ptr = qkv + static_cast<size_t>(t) * qkv_stride + qh * 128;
        float q0 = bf16_to_f32(q_ptr[lane])      * rademacher_sign(static_cast<uint32_t>(lane));
        float q1 = bf16_to_f32(q_ptr[lane + 32]) * rademacher_sign(static_cast<uint32_t>(lane + 32));
        float q2 = bf16_to_f32(q_ptr[lane + 64]) * rademacher_sign(static_cast<uint32_t>(lane + 64));
        float q3 = bf16_to_f32(q_ptr[lane + 96]) * rademacher_sign(static_cast<uint32_t>(lane + 96));
        wht128_wave32(q0, q1, q2, q3, lane);

        s_qtmp[lane] = q0; s_qtmp[lane + 32] = q1; s_qtmp[lane + 64] = q2; s_qtmp[lane + 96] = q3;
        float amax = wave32_max(fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3))));
        q_sc[g] = (amax > 1e-12f) ? ((amax / 7.0f) * scale_log2) : 0.0f;
        float q_inv = (amax > 1e-12f) ? (7.0f / amax) : 0.0f;
        __builtin_amdgcn_wave_barrier();

        if (lane < 16) {
            int b8 = lane << 3;
            uint32_t w = 0;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                uint32_t nib = static_cast<uint32_t>(quant_i4(s_qtmp[b8 + u], q_inv) & 0xF);
                w |= (nib << (u << 2));
            }
            s_qi[g][lane] = static_cast<int32_t>(w);
        }
        __builtin_amdgcn_wave_barrier();
        qi[g][0] = s_qi[g][l8 * 2 + 0];
        qi[g][1] = s_qi[g][l8 * 2 + 1];

        m_val[g] = -1e30f;
        l_val[g] = 0.0f;
        #pragma unroll
        for (int u = 0; u < 16; ++u) o[g][u] = 0.0f;
    }

    const size_t head_base = (static_cast<size_t>(slot) * num_kv_heads + kvh) * kv_stride;
    const uint2* k_u2 = reinterpret_cast<const uint2*>(k_cache_q4h + head_base * 64);
    const uint2* v_u2 = reinterpret_cast<const uint2*>(v_cache_q4h + head_base * 64);
    const __half* k_sc_h = k_scales + head_base;
    const __half* v_sc_h = v_scales + head_base;
    const int32_t* sel_ptr = sparse_blk_indices + (static_cast<size_t>(t) * num_kv_heads + kvh) * num_selected;

    auto process_tok = [&](const uint2 ku, const uint2 vu, float ks, float vs) {
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            int32_t idot = 0;
            idot = __builtin_amdgcn_sudot8(true, qi[g][0], true, static_cast<int32_t>(ku.x), idot, false);
            idot = __builtin_amdgcn_sudot8(true, qi[g][1], true, static_cast<int32_t>(ku.y), idot, false);
            idot += __shfl_xor(idot, 4, 8);
            idot += __shfl_xor(idot, 2, 8);
            idot += __shfl_xor(idot, 1, 8);

            float r = static_cast<float>(idot) * (q_sc[g] * ks);
            float m_new = m_val[g];
            if (m_val[g] <= -1e29f) {
                m_new = r;
                l_val[g] = 0.0f;
                #pragma unroll
                for (int u = 0; u < 16; ++u) o[g][u] = 0.0f;
            } else if (r > m_val[g] + 4.0f) {
                m_new = r;
                float alpha = exp2f(m_val[g] - m_new);
                #pragma unroll
                for (int u = 0; u < 16; ++u) o[g][u] *= alpha;
                l_val[g] *= alpha;
            }
            float pr = exp2f(r - m_new);
            float pv = pr * vs;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                o[g][u]     = fmaf(pv, static_cast<float>(unpack_i4(vu.x, u)), o[g][u]);
                o[g][u + 8] = fmaf(pv, static_cast<float>(unpack_i4(vu.y, u)), o[g][u + 8]);
            }
            l_val[g] += pr;
            m_val[g] = m_new;
        }
    };

    for (int bi = sb_begin; bi < sb_end; ++bi) {
        const int blk = sel_ptr[bi];
        const int p0 = blk << 5;
        const int p1 = min(kv_len, p0 + 32);
        int p = p0;
        for (; p + 7 < p1; p += 8) {
            const size_t idx0 = static_cast<size_t>(p + sg) * 8 + l8;
            const size_t idx1 = idx0 + 32;
            uint2 ku0 = k_u2[idx0];
            uint2 ku1 = k_u2[idx1];
            float ks0 = __half2float(k_sc_h[p + sg]);
            float ks1 = __half2float(k_sc_h[p + 4 + sg]);
            uint2 vu0 = v_u2[idx0];
            uint2 vu1 = v_u2[idx1];
            float vs0 = __half2float(v_sc_h[p + sg]);
            float vs1 = __half2float(v_sc_h[p + 4 + sg]);
            process_tok(ku0, vu0, ks0, vs0);
            process_tok(ku1, vu1, ks1, vs1);
        }
        for (; p + 3 < p1; p += 4) {
            const size_t idx0 = static_cast<size_t>(p + sg) * 8 + l8;
            uint2 ku0 = k_u2[idx0];
            float ks0 = __half2float(k_sc_h[p + sg]);
            uint2 vu0 = v_u2[idx0];
            float vs0 = __half2float(v_sc_h[p + sg]);
            process_tok(ku0, vu0, ks0, vs0);
        }
        if (p + sg < p1) {
            const size_t idx0 = static_cast<size_t>(p + sg) * 8 + l8;
            uint2 ku0 = k_u2[idx0];
            float ks0 = __half2float(k_sc_h[p + sg]);
            uint2 vu0 = v_u2[idx0];
            float vs0 = __half2float(v_sc_h[p + sg]);
            process_tok(ku0, vu0, ks0, vs0);
        }
    }

    // Merge 4 subgroups across lane (sg=0..3) into splitk_ws (same layout as dense 1w kernel!)
    const size_t ws_stride = 130;
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int qh = kvh * 3 + g;
        float m0 = m_val[g], l0 = l_val[g];
        float m_other = __shfl_xor(m0, 8, 32);
        float l_other = __shfl_xor(l0, 8, 32);
        float m_hi = fmaxf(m0, m_other);
        float a0 = (m0 > -1e29f) ? exp2f(m0 - m_hi) : 0.0f;
        float a1 = (m_other > -1e29f) ? exp2f(m_other - m_hi) : 0.0f;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            float o_other = __shfl_xor(o[g][u], 8, 32);
            o[g][u] = o[g][u] * a0 + o_other * a1;
        }
        m0 = m_hi;
        l0 = l0 * a0 + l_other * a1;

        m_other = __shfl_xor(m0, 16, 32);
        l_other = __shfl_xor(l0, 16, 32);
        m_hi = fmaxf(m0, m_other);
        a0 = (m0 > -1e29f) ? exp2f(m0 - m_hi) : 0.0f;
        a1 = (m_other > -1e29f) ? exp2f(m_other - m_hi) : 0.0f;
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            float o_other = __shfl_xor(o[g][u], 16, 32);
            o[g][u] = o[g][u] * a0 + o_other * a1;
        }
        m0 = m_hi;
        l0 = l0 * a0 + l_other * a1;

        if (sg == 0) {
            float* ws = splitk_ws + ((static_cast<size_t>(t) * num_q_heads + qh) * num_splits + split) * ws_stride;
            if (l8 == 0) { ws[0] = m0; ws[1] = l0; }
            float* wo = ws + 2 + (l8 << 4);
            #pragma unroll
            for (int u = 0; u < 16; ++u) wo[u] = o[g][u];
        }
    }
}

} // namespace

void launch_kv_bbox_update_q4h(const uint8_t* k_cache_q4h,
                               const uint16_t* k_scales_f16,
                               uint16_t* k_bbox_f16,
                               const int32_t* token_positions,
                               const int32_t* seq_starts,
                               const int32_t* state_slots,
                               const int32_t* loop_counts,
                               int num_seqs, int max_q_len,
                               int kv_stride, int max_blocks,
                               int num_kv_heads, int loop,
                               hipStream_t stream) {
    if (num_seqs <= 0 || max_q_len <= 0 || !k_bbox_f16) return;
    const int blk_span = (max_q_len + 63) / 32;
    dim3 grid(blk_span, num_kv_heads, num_seqs);
    hipLaunchKernelGGL(kv_bbox_update_q4h_kernel, grid, dim3(128), 0, stream,
                       k_cache_q4h, reinterpret_cast<const __half*>(k_scales_f16),
                       reinterpret_cast<__half*>(k_bbox_f16),
                       token_positions, seq_starts, state_slots, loop_counts,
                       num_seqs, kv_stride, max_blocks, num_kv_heads, loop);
}

void launch_nope_gqa_attention_q4h_sparse(const hip_bfloat16* qkv,
                                          int qkv_stride,
                                          const uint8_t* k_cache_q4h,
                                          const uint8_t* v_cache_q4h,
                                          const uint16_t* k_scales_f16,
                                          const uint16_t* v_scales_f16,
                                          const uint16_t* k_bbox_f16,
                                          float* scratch_scores,
                                          int32_t* sparse_blk_indices,
                                          int top_k_blocks,
                                          int max_blocks,
                                          hip_bfloat16* attn_out,
                                          float* splitk_workspace,
                                          int max_splits,
                                          const int32_t* token_seq_ids,
                                          const int32_t* token_positions,
                                          const int32_t* state_slots,
                                          int T, int kv_stride,
                                          int num_q_heads, int num_kv_heads,
                                          hipStream_t stream) {
    if (T <= 0) return;
    const int num_selected = 2 + top_k_blocks + 16;
    const __half* k_sc = reinterpret_cast<const __half*>(k_scales_f16);
    const __half* v_sc = reinterpret_cast<const __half*>(v_scales_f16);

    hipLaunchKernelGGL(nope_select_top_blocks_q4h_kernel,
                       dim3(num_kv_heads, T), dim3(256), 0, stream,
                       qkv, qkv_stride, reinterpret_cast<const __half*>(k_bbox_f16),
                       token_seq_ids, token_positions, state_slots,
                       scratch_scores, sparse_blk_indices,
                       T, max_blocks, num_kv_heads, top_k_blocks, num_selected);

    int num_splits = std::min(20, max_splits);
    if (T > 4) num_splits = std::min(10, max_splits);
    hipLaunchKernelGGL(nope_gqa_splitk_q4h_sparse_1w_kernel,
                       dim3(T * num_kv_heads, num_splits), dim3(kWaveSize), 0, stream,
                       qkv, qkv_stride, k_cache_q4h, v_cache_q4h, k_sc, v_sc,
                       sparse_blk_indices, num_selected,
                       splitk_workspace, num_splits,
                       token_seq_ids, token_positions, state_slots,
                       T, kv_stride, num_q_heads, num_kv_heads);

    hipLaunchKernelGGL(nope_gqa_splitk_q4h_reduce_kernel,
                       dim3(T * num_q_heads), dim3(kWaveSize), 0, stream,
                       splitk_workspace, attn_out, T, num_q_heads, num_splits);
}

} // namespace d2s
