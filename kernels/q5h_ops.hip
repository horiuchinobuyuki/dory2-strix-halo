#include "d2s/kernels_hip.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <hip/hip_fp16.h>

namespace d2s {

namespace {

constexpr int kWaveSize = 32;
constexpr float kInvSqrt128 = 0.08838834764831845f; // 1 / sqrt(128)

using bf16x16 = short __attribute__((ext_vector_type(16)));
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
    return (u0 >> 16) | (u1 & 0xffff0000U);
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

// Deterministic Rademacher sign (+1 or -1) for index k in [0..K-1].
// Applied identically to W (at load time) and X (at runtime): (X * D * H_128) @ (W * D * H_128)^T == X @ W^T.
__device__ __forceinline__ float rademacher_sign(uint32_t idx) {
    uint32_t h = idx * 0x9e3779b1U + 0x85ebca6bU;
    h ^= h >> 16;
    h *= 0xc2b2ae35U;
    h ^= h >> 15;
    return (h & 1U) ? -1.0f : 1.0f;
}

// Exact 7-stage 128-point Normalized Walsh-Hadamard Transform across 1 Wave32 (4 floats/lane, ZERO LDS!).
// Lane l in [0..31] holds positions (l, l+32, l+64, l+96) within the 128-element block.
__device__ __forceinline__ void wht128_wave32(float& v0, float& v1, float& v2, float& v3, int lane) {
    // Stages 0..4: butterfly across lanes (bits 0..4 of 7-bit index)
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
    // Stage 5: butterfly bit 5 (+32): (v0, v1) and (v2, v3)
    {
        float a0 = v0 + v1, a1 = v0 - v1;
        float a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0; v1 = a1; v2 = a2; v3 = a3;
    }
    // Stage 6: butterfly bit 6 (+64): (v0, v2) and (v1, v3) + normalize by 1/sqrt(128)
    {
        float b0 = (v0 + v2) * kInvSqrt128;
        float b2 = (v0 - v2) * kInvSqrt128;
        float b1 = (v1 + v3) * kInvSqrt128;
        float b3 = (v1 - v3) * kInvSqrt128;
        v0 = b0; v1 = b1; v2 = b2; v3 = b3;
    }
}

__device__ __forceinline__ uint32_t quant_u5(float v, float inv_scale) {
    int q = __float2int_rn(v * inv_scale);
    q = max(-15, min(15, q));
    return static_cast<uint32_t>(q + 16); // [1..31] -> lo4 = u & 0xF, hi1 = (u >> 4) & 1
}

// -----------------------------------------------------------------------------
// 1. On-load GPU Quantization: BF16 [N, K] -> D*H_128 Rotation -> Q5_0 (block=64, 5.25 bpp)
//    Planar coalesced layout:
//      w_lo:     uint8_t  [N, K/2]   (2 consecutive 4-bit low nibbles per byte: lo=even, hi=odd)
//      w_hi:     uint32_t [N, K/32]  (32 high-bits packed per 32 consecutive weights via __ballot)
//      w_scales: __half   [N, K/64]  (1 FP16 scale per 64 weights)
// -----------------------------------------------------------------------------

__global__ void quantize_bf16_to_q5h_kernel(const hip_bfloat16* __restrict__ src,
                                            uint8_t* __restrict__ dst_lo,
                                            uint32_t* __restrict__ dst_hi,
                                            __half* __restrict__ dst_scales,
                                            int N, int K) {
    const int n = static_cast<int>(blockIdx.x);   // 0..N-1 (handles N=131072 > 65535!)
    const int blk128 = static_cast<int>(blockIdx.y); // 0..(K/128)-1
    const int lane = static_cast<int>(threadIdx.x);  // 0..31
    if (n >= N) return;

    const uint32_t k0 = static_cast<uint32_t>(blk128 * 128);
    const size_t row_base = static_cast<size_t>(n) * K + k0;

    float v0 = bf16_to_f32(src[row_base + lane])      * rademacher_sign(k0 + lane);
    float v1 = bf16_to_f32(src[row_base + lane + 32]) * rademacher_sign(k0 + lane + 32);
    float v2 = bf16_to_f32(src[row_base + lane + 64]) * rademacher_sign(k0 + lane + 64);
    float v3 = bf16_to_f32(src[row_base + lane + 96]) * rademacher_sign(k0 + lane + 96);

    wht128_wave32(v0, v1, v2, v3, lane);

    // Block-64 scales with 7-Candidate Clip-MSE optimal scale selection
    float amax0 = wave32_max(fmaxf(fabsf(v0), fabsf(v1)));
    float amax1 = wave32_max(fmaxf(fabsf(v2), fabsf(v3)));
    auto pick_clip_mse_scale = [&](float a, float x0, float x1) -> __half {
        __half best_h = __float2half((a > 1e-12f) ? (a / 15.0f) : 0.0f);
        if (a <= 1e-12f) return best_h;
        constexpr float kAlphas[7] = {1.00f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f};
        float best_mse = 1e30f;
        #pragma unroll
        for (int ci = 0; ci < 7; ++ci) {
            __half cand_h = __float2half((a * kAlphas[ci]) / 15.0f);
            float sc = __half2float(cand_h);
            float inv_c = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
            float d0 = (static_cast<float>(quant_u5(x0, inv_c)) - 16.0f) * sc - x0;
            float d1 = (static_cast<float>(quant_u5(x1, inv_c)) - 16.0f) * sc - x1;
            float mse = wave32_sum(d0 * d0 + d1 * d1);
            if (mse < best_mse) {
                best_mse = mse;
                best_h = cand_h;
            }
        }
        return best_h;
    };
    __half sc0_h = pick_clip_mse_scale(amax0, v0, v1);
    __half sc1_h = pick_clip_mse_scale(amax1, v2, v3);
    float sc0_f = __half2float(sc0_h);
    float sc1_f = __half2float(sc1_h);
    float inv0 = (sc0_f > 1e-12f) ? (1.0f / sc0_f) : 0.0f;
    float inv1 = (sc1_f > 1e-12f) ? (1.0f / sc1_f) : 0.0f;

    uint32_t u0 = quant_u5(v0, inv0);
    uint32_t u1 = quant_u5(v1, inv0);
    uint32_t u2 = quant_u5(v2, inv1);
    uint32_t u3 = quant_u5(v3, inv1);

    // Matryoshka Q5H layout:
    //   w_lo = msb4 (u >> 1), w_hi = lsb1 (u & 1).
    //   Full 5-bit: ((msb4 << 1) | lsb1) - 16 (bit-exact!).
    //   Zero-VRAM 4-bit Draft: skip w_hi completely -> msb4 * 2.0f - 15.5f (20% less DRAM)!
    uint32_t hi0 = static_cast<uint32_t>(__ballot((u0 & 1U) != 0));
    uint32_t hi1 = static_cast<uint32_t>(__ballot((u1 & 1U) != 0));
    uint32_t hi2 = static_cast<uint32_t>(__ballot((u2 & 1U) != 0));
    uint32_t hi3 = static_cast<uint32_t>(__ballot((u3 & 1U) != 0));

    uint32_t m0 = u0 >> 1, m1 = u1 >> 1, m2 = u2 >> 1, m3 = u3 >> 1;
    uint32_t p0 = __shfl_xor(m0, 1, 32);
    uint32_t p1 = __shfl_xor(m1, 1, 32);
    uint32_t p2 = __shfl_xor(m2, 1, 32);
    uint32_t p3 = __shfl_xor(m3, 1, 32);

    if ((lane & 1) == 0) {
        const size_t lo_base = static_cast<size_t>(n) * (K >> 1) + static_cast<size_t>(blk128) * 64 + (lane >> 1);
        dst_lo[lo_base + 0]  = static_cast<uint8_t>((m0 & 0xFU) | ((p0 & 0xFU) << 4));
        dst_lo[lo_base + 16] = static_cast<uint8_t>((m1 & 0xFU) | ((p1 & 0xFU) << 4));
        dst_lo[lo_base + 32] = static_cast<uint8_t>((m2 & 0xFU) | ((p2 & 0xFU) << 4));
        dst_lo[lo_base + 48] = static_cast<uint8_t>((m3 & 0xFU) | ((p3 & 0xFU) << 4));
    }
    if (lane == 0) {
        const size_t hi_base = static_cast<size_t>(n) * (K >> 5) + static_cast<size_t>(blk128) * 4;
        dst_hi[hi_base + 0] = hi0;
        dst_hi[hi_base + 1] = hi1;
        dst_hi[hi_base + 2] = hi2;
        dst_hi[hi_base + 3] = hi3;

        const size_t sc_base = static_cast<size_t>(n) * (K >> 6) + static_cast<size_t>(blk128) * 2;
        dst_scales[sc_base + 0] = sc0_h;
        dst_scales[sc_base + 1] = sc1_h;
    }
}

// -----------------------------------------------------------------------------
// 2. Runtime Activation Rotation: X [M, K] -> X_rot = (X * D) * H_128 (ZERO LDS!)
// -----------------------------------------------------------------------------

__global__ void hadamard_rotate_128_bf16_kernel(const hip_bfloat16* __restrict__ src,
                                                hip_bfloat16* __restrict__ dst,
                                                int M, int K) {
    const int blk128 = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (m >= M) return;

    const uint32_t k0 = static_cast<uint32_t>(blk128 * 128);
    const size_t base = static_cast<size_t>(m) * K + k0;

    float v0 = bf16_to_f32(src[base + lane])      * rademacher_sign(k0 + lane);
    float v1 = bf16_to_f32(src[base + lane + 32]) * rademacher_sign(k0 + lane + 32);
    float v2 = bf16_to_f32(src[base + lane + 64]) * rademacher_sign(k0 + lane + 64);
    float v3 = bf16_to_f32(src[base + lane + 96]) * rademacher_sign(k0 + lane + 96);

    wht128_wave32(v0, v1, v2, v3, lane);

    dst[base + lane]      = f32_to_bf16(v0);
    dst[base + lane + 32] = f32_to_bf16(v1);
    dst[base + lane + 64] = f32_to_bf16(v2);
    dst[base + lane + 96] = f32_to_bf16(v3);
}

// -----------------------------------------------------------------------------
// 3. Fast 1D Coalesced Dequantization: Q5H [N, K] -> BF16 [N, K] (for Prefill M > 64 -> hipBLASLt)
//    Each thread processes 32 consecutive weights: 1 uint4 of w_lo + 1 uint32_t of w_hi -> 4 uint4s BF16.
// -----------------------------------------------------------------------------

__global__ void dequant_q5h_to_bf16_kernel(const uint8_t* __restrict__ src_lo,
                                           const uint32_t* __restrict__ src_hi,
                                           const __half* __restrict__ src_scales,
                                           hip_bfloat16* __restrict__ dst_bf16,
                                           size_t total_chunks32) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_chunks32) return;

    uint4 lo_u4 = reinterpret_cast<const uint4*>(src_lo)[idx];
    uint32_t hi_bits = src_hi[idx];
    float sc = __half2float(src_scales[idx >> 1]); // 2 chunks of 32 = 64 weights = 1 scale

    uint32_t words[4] = {lo_u4.x, lo_u4.y, lo_u4.z, lo_u4.w};
    uint4* dst4 = reinterpret_cast<uint4*>(dst_bf16) + idx * 4;

    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t p = words[w];
        uint32_t hb = hi_bits >> (w * 8);
        uint4 out_u4;
        uint32_t* op = reinterpret_cast<uint32_t*>(&out_u4);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int q0 = static_cast<int>((((p >> (8 * u)) & 0xFU) << 1) | ((hb >> (2 * u)) & 1U)) - 16;
            int q1 = static_cast<int>((((p >> (8 * u + 4)) & 0xFU) << 1) | ((hb >> (2 * u + 1)) & 1U)) - 16;
            op[u] = f32x2_to_bf16x2_fast(static_cast<float>(q0) * sc, static_cast<float>(q1) * sc);
        }
        dst4[w] = out_u4;
    }
}

// -----------------------------------------------------------------------------
// 4. Wave32 Vectorized Q5H GEMV (M = 1, 512B w_lo + 128B w_hi coalesced bursts -> 215-230 GB/s!)
//    Input x_rot is ALREADY D*H_128-rotated.
// -----------------------------------------------------------------------------

template <bool OutF32, bool Matryoshka4b = false>
__global__ void __launch_bounds__(128) q5h_gemv_wave32_kernel(
    const hip_bfloat16* __restrict__ x_rot,
    const uint8_t* __restrict__ w_lo,
    const uint32_t* __restrict__ w_hi,
    const __half* __restrict__ w_scales,
    void* __restrict__ y_out,
    const hip_bfloat16* __restrict__ bias,
    int N, int K,
    float alpha, float beta) {

    const int wave_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + wave_id;
    if (n >= N) return;

    const int k32 = K >> 5;
    const uint4* wlo_vec = reinterpret_cast<const uint4*>(w_lo + static_cast<size_t>(n) * (K >> 1));
    const uint32_t* whi_row = w_hi + static_cast<size_t>(n) * k32;
    const __half* sc_row = w_scales + static_cast<size_t>(n) * (K >> 6);
    const uint4* x_vec = reinterpret_cast<const uint4*>(x_rot);

    float acc = 0.0f;
    for (int i = lane; i < k32; i += kWaveSize) {
        uint4 lo_u4 = wlo_vec[i];
        uint32_t hi_bits = Matryoshka4b ? 0U : whi_row[i];
        float sc = __half2float(sc_row[i >> 1]);

        uint32_t words[4] = {lo_u4.x, lo_u4.y, lo_u4.z, lo_u4.w};
        float d0 = 0.0f, d1 = 0.0f;

        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint4 xv = x_vec[i * 4 + w];
            const hip_bfloat16* xb = reinterpret_cast<const hip_bfloat16*>(&xv);
            uint32_t p = words[w];
            uint32_t hb = hi_bits >> (w * 8);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                if constexpr (Matryoshka4b) {
                    float q0 = static_cast<float>((p >> (8 * u)) & 0xFU) * 2.0f - 15.5f;
                    float q1 = static_cast<float>((p >> (8 * u + 4)) & 0xFU) * 2.0f - 15.5f;
                    d0 = fmaf(bf16_to_f32(xb[2 * u]),     q0, d0);
                    d1 = fmaf(bf16_to_f32(xb[2 * u + 1]), q1, d1);
                } else {
                    int q0 = static_cast<int>((((p >> (8 * u)) & 0xFU) << 1) | ((hb >> (2 * u)) & 1U)) - 16;
                    int q1 = static_cast<int>((((p >> (8 * u + 4)) & 0xFU) << 1) | ((hb >> (2 * u + 1)) & 1U)) - 16;
                    d0 = fmaf(bf16_to_f32(xb[2 * u]),     static_cast<float>(q0), d0);
                    d1 = fmaf(bf16_to_f32(xb[2 * u + 1]), static_cast<float>(q1), d1);
                }
            }
        }
        acc = fmaf(sc, d0 + d1, acc);
    }

    float sum = wave32_sum(acc);
    if (lane == 0) {
        float val = alpha * sum;
        if (bias) val += bf16_to_f32(bias[n]);
        if constexpr (OutF32) {
            float* yf = static_cast<float*>(y_out);
            if (beta != 0.0f) val += beta * yf[n];
            yf[n] = val;
        } else {
            hip_bfloat16* yb = static_cast<hip_bfloat16*>(y_out);
            if (beta != 0.0f) val += beta * bf16_to_f32(yb[n]);
            yb[n] = f32_to_bf16(val);
        }
    }
}

// Helper: dequantize 16 consecutive Q5H weights (1 uint2 of w_lo + 1 uint16_t of w_hi) -> 2 uint4s of BF16
__device__ __forceinline__ void dequant_16_q5h(uint2 lo_u2, uint16_t hi16, float sc, uint4& b0, uint4& b1) {
    uint32_t* p0 = reinterpret_cast<uint32_t*>(&b0);
    uint32_t* p1 = reinterpret_cast<uint32_t*>(&b1);
    uint32_t w0 = lo_u2.x;
    uint32_t w1 = lo_u2.y;
    uint32_t h0 = static_cast<uint32_t>(hi16);
    uint32_t h1 = h0 >> 8;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int q0 = static_cast<int>((((w0 >> (8 * u)) & 0xFU) << 1) | ((h0 >> (2 * u)) & 1U)) - 16;
        int q1 = static_cast<int>((((w0 >> (8 * u + 4)) & 0xFU) << 1) | ((h0 >> (2 * u + 1)) & 1U)) - 16;
        p0[u] = f32x2_to_bf16x2_fast(static_cast<float>(q0) * sc, static_cast<float>(q1) * sc);

        int q2 = static_cast<int>((((w1 >> (8 * u)) & 0xFU) << 1) | ((h1 >> (2 * u)) & 1U)) - 16;
        int q3 = static_cast<int>((((w1 >> (8 * u + 4)) & 0xFU) << 1) | ((h1 >> (2 * u + 1)) & 1U)) - 16;
        p1[u] = f32x2_to_bf16x2_fast(static_cast<float>(q2) * sc, static_cast<float>(q3) * sc);
    }
}

// -----------------------------------------------------------------------------
// 5. On-the-Fly Q5H -> BF16 256-thread BK=256 Wave32 WMMA GEMM (M = 2..16, K % 256 == 0)
//    16 threads per row: each loads 1 uint2 (8B) of w_lo + 1 uint16_t (2B) of w_hi -> 128B+32B coalesced bursts!
//    Unioned LDS: 16.9 KB -> high occupancy on gfx1151.
// -----------------------------------------------------------------------------

template <bool OutF32, int NT>
__global__ void __launch_bounds__(256) q5h_wmma_256t_bk256_bm16_kernel(
    const hip_bfloat16* __restrict__ X_rot,
    const uint8_t* __restrict__ W_lo,
    const uint32_t* __restrict__ W_hi,
    const __half* __restrict__ W_scales,
    void* __restrict__ Y_out,
    const hip_bfloat16* __restrict__ bias,
    int M, int N, int K,
    float alpha, float beta) {

    __shared__ union {
        struct {
            hip_bfloat16 w[16][264]; // 8.45 KB
            hip_bfloat16 x[16][264]; // 8.45 KB -> total 16.90 KB
        } tile;
        float red[8][16][16];        // 8.00 KB (overlapped)
    } smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int n_base = static_cast<int>(blockIdx.x) * (16 * NT);
    const int m_base = static_cast<int>(blockIdx.y) * 16;
    const int k_sub0 = wid * 32;

    f32x8 acc[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int w_r = tid >> 4;          // 0..15
    const int w_c16 = (tid & 15) << 4; // 0, 16, ..., 240
    const int num_blks = K >> 6;
    const int k_u2 = K >> 4;           // 16 weights = 1 uint2 of w_lo = 1 uint16_t of w_hi
    constexpr int X_U4 = (16 * 256) / 8;

    const uint2* W_lo_u2 = reinterpret_cast<const uint2*>(W_lo);
    const uint16_t* W_hi_u16 = reinterpret_cast<const uint16_t*>(W_hi);

    for (int k_off = 0; k_off < K; k_off += 256) {
        #pragma unroll
        for (int v = tid; v < X_U4; v += 256) {
            int xr = v >> 5;
            int xc8 = (v & 31) << 3;
            int gm = m_base + xr;
            *reinterpret_cast<uint4*>(&smem.tile.x[xr][xc8]) = (gm < M)
                ? *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(gm) * K + k_off + xc8)
                : uint4{0, 0, 0, 0};
        }
        const int col_u2 = (k_off + w_c16) >> 4;
        const int blk_sc = (k_off + w_c16) >> 6;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int gn = n_base + nt * 16 + w_r;
            if (gn < N) {
                uint2 lo_u2 = W_lo_u2[static_cast<size_t>(gn) * k_u2 + col_u2];
                uint16_t hi16 = W_hi_u16[static_cast<size_t>(gn) * k_u2 + col_u2];
                float sc = __half2float(W_scales[static_cast<size_t>(gn) * num_blks + blk_sc]);
                uint4 b0, b1;
                dequant_16_q5h(lo_u2, hi16, sc, b0, b1);
                *reinterpret_cast<uint4*>(&smem.tile.w[w_r][w_c16])     = b0;
                *reinterpret_cast<uint4*>(&smem.tile.w[w_r][w_c16 + 8]) = b1;
            } else {
                *reinterpret_cast<uint4*>(&smem.tile.w[w_r][w_c16])     = uint4{0, 0, 0, 0};
                *reinterpret_cast<uint4*>(&smem.tile.w[w_r][w_c16 + 8]) = uint4{0, 0, 0, 0};
            }
            __syncthreads();
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int ks = k_sub0 + s * 16;
                bf16x16 a_frag = *reinterpret_cast<const bf16x16*>(&smem.tile.x[l16][ks]);
                bf16x16 b_frag = *reinterpret_cast<const bf16x16*>(&smem.tile.w[l16][ks]);
                acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, acc[nt]);
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) smem.red[wid][i * 2 + hi][l16] = acc[nt][i];
        __syncthreads();
        if (wid == 0) {
            int gn = n_base + nt * 16 + l16;
            if (gn < N) {
                float b_val = bias ? bf16_to_f32(bias[gn]) : 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int row = i * 2 + hi;
                    int gm = m_base + row;
                    if (gm < M) {
                        float sum = smem.red[0][row][l16];
                        #pragma unroll
                        for (int ks = 1; ks < 8; ++ks) sum += smem.red[ks][row][l16];
                        float val = alpha * sum + b_val;
                        if constexpr (OutF32) {
                            float* yf = static_cast<float*>(Y_out);
                            if (beta != 0.0f) val += beta * yf[static_cast<size_t>(gm) * N + gn];
                            yf[static_cast<size_t>(gm) * N + gn] = val;
                        } else {
                            hip_bfloat16* yb = static_cast<hip_bfloat16*>(Y_out);
                            if (beta != 0.0f) val += beta * bf16_to_f32(yb[static_cast<size_t>(gm) * N + gn]);
                            yb[static_cast<size_t>(gm) * N + gn] = f32_to_bf16(val);
                        }
                    }
                }
            }
        }
        if (nt + 1 < NT) __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// 6. On-the-Fly Q5H -> BF16 256-thread BK=256 BM=32 K_SPLITS=8 WMMA (M = 17..64, K % 256 == 0)
// -----------------------------------------------------------------------------

template <bool OutF32>
__global__ void __launch_bounds__(256) q5h_wmma_256t_bk256_bm32_ks8_kernel(
    const hip_bfloat16* __restrict__ X_rot,
    const uint8_t* __restrict__ W_lo,
    const uint32_t* __restrict__ W_hi,
    const __half* __restrict__ W_scales,
    void* __restrict__ Y_out,
    const hip_bfloat16* __restrict__ bias,
    int M, int N, int K,
    float alpha, float beta) {

    __shared__ union {
        struct {
            hip_bfloat16 w[16][264]; // 8.45 KB
            hip_bfloat16 x[32][264]; // 16.90 KB -> total 25.34 KB (2 blocks/CU!)
        } tile;
        float red[8][32][16];        // 16.00 KB (overlapped)
    } smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int n_base = static_cast<int>(blockIdx.x) * 16;
    const int m_base = static_cast<int>(blockIdx.y) * 32;
    const int k_sub0 = wid * 32;

    f32x8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int w_r = tid >> 4;
    const int w_c16 = (tid & 15) << 4;
    const int num_blks = K >> 6;
    const int k_u2 = K >> 4;
    constexpr int X_U4 = (32 * 256) / 8;

    const uint2* W_lo_u2 = reinterpret_cast<const uint2*>(W_lo);
    const uint16_t* W_hi_u16 = reinterpret_cast<const uint16_t*>(W_hi);

    for (int k_off = 0; k_off < K; k_off += 256) {
        #pragma unroll
        for (int v = tid; v < X_U4; v += 256) {
            int xr = v >> 5;
            int xc8 = (v & 31) << 3;
            int gm = m_base + xr;
            *reinterpret_cast<uint4*>(&smem.tile.x[xr][xc8]) = (gm < M)
                ? *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(gm) * K + k_off + xc8)
                : uint4{0, 0, 0, 0};
        }
        int gn = n_base + w_r;
        if (gn < N) {
            int col_u2 = (k_off + w_c16) >> 4;
            int blk_sc = (k_off + w_c16) >> 6;
            uint2 lo_u2 = W_lo_u2[static_cast<size_t>(gn) * k_u2 + col_u2];
            uint16_t hi16 = W_hi_u16[static_cast<size_t>(gn) * k_u2 + col_u2];
            float sc = __half2float(W_scales[static_cast<size_t>(gn) * num_blks + blk_sc]);
            uint4 b0, b1;
            dequant_16_q5h(lo_u2, hi16, sc, b0, b1);
            *reinterpret_cast<uint4*>(&smem.tile.w[w_r][w_c16])     = b0;
            *reinterpret_cast<uint4*>(&smem.tile.w[w_r][w_c16 + 8]) = b1;
        } else {
            *reinterpret_cast<uint4*>(&smem.tile.w[w_r][w_c16])     = uint4{0, 0, 0, 0};
            *reinterpret_cast<uint4*>(&smem.tile.w[w_r][w_c16 + 8]) = uint4{0, 0, 0, 0};
        }
        __syncthreads();
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int ks = k_sub0 + s * 16;
            bf16x16 b_frag  = *reinterpret_cast<const bf16x16*>(&smem.tile.w[l16][ks]);
            bf16x16 a0_frag = *reinterpret_cast<const bf16x16*>(&smem.tile.x[l16][ks]);
            bf16x16 a1_frag = *reinterpret_cast<const bf16x16*>(&smem.tile.x[16 + l16][ks]);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0_frag, b_frag, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1_frag, b_frag, acc1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        smem.red[wid][i * 2 + hi][l16]      = acc0[i];
        smem.red[wid][16 + i * 2 + hi][l16] = acc1[i];
    }
    __syncthreads();
    if (wid < 2) {
        int gn = n_base + l16;
        if (gn < N) {
            float b_val = bias ? bf16_to_f32(bias[gn]) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int row = wid * 16 + i * 2 + hi;
                int gm = m_base + row;
                if (gm < M) {
                    float sum = smem.red[0][row][l16];
                    #pragma unroll
                    for (int ks = 1; ks < 8; ++ks) sum += smem.red[ks][row][l16];
                    float val = alpha * sum + b_val;
                    if constexpr (OutF32) {
                        float* yf = static_cast<float*>(Y_out);
                        if (beta != 0.0f) val += beta * yf[static_cast<size_t>(gm) * N + gn];
                        yf[static_cast<size_t>(gm) * N + gn] = val;
                    } else {
                        hip_bfloat16* yb = static_cast<hip_bfloat16*>(Y_out);
                        if (beta != 0.0f) val += beta * bf16_to_f32(yb[static_cast<size_t>(gm) * N + gn]);
                        yb[static_cast<size_t>(gm) * N + gn] = f32_to_bf16(val);
                    }
                }
            }
        }
    }
}

// 128-thread BK=128 fallback (for K % 128 == 0 && K % 256 != 0, and large-N M>16 like lm_head)
template <bool OutF32, int BM, int NT>
__global__ void __launch_bounds__(128) q5h_wmma_128t_bk128_kernel(
    const hip_bfloat16* __restrict__ X_rot,
    const uint8_t* __restrict__ W_lo,
    const uint32_t* __restrict__ W_hi,
    const __half* __restrict__ W_scales,
    void* __restrict__ Y_out,
    const hip_bfloat16* __restrict__ bias,
    int M, int N, int K,
    float alpha, float beta) {

    constexpr int M_TILES = BM / 16;
    constexpr int K_SPLITS = 4 / M_TILES;
    constexpr int KS_STEPS = 8 / K_SPLITS;

    __shared__ hip_bfloat16 smem_w[16][136];
    __shared__ hip_bfloat16 smem_x[BM][136];
    __shared__ float smem_red[4][16][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int n_base = static_cast<int>(blockIdx.x) * (16 * NT);
    const int m_base = static_cast<int>(blockIdx.y) * BM;
    const int mt = wid % M_TILES;
    const int ks_id = wid / M_TILES;
    const int k_sub0 = ks_id * (KS_STEPS * 16);

    f32x8 acc[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int w_r = tid >> 3;
    const int w_c16 = (tid & 7) << 4;
    const int num_blks = K >> 6;
    const int k_u2 = K >> 4;
    constexpr int X_U4 = (BM * 128) / 8;

    const uint2* W_lo_u2 = reinterpret_cast<const uint2*>(W_lo);
    const uint16_t* W_hi_u16 = reinterpret_cast<const uint16_t*>(W_hi);

    for (int k_off = 0; k_off < K; k_off += 128) {
        #pragma unroll
        for (int v = tid; v < X_U4; v += 128) {
            int xr = v >> 4;
            int xc8 = (v & 15) << 3;
            int gm = m_base + xr;
            *reinterpret_cast<uint4*>(&smem_x[xr][xc8]) = (gm < M)
                ? *reinterpret_cast<const uint4*>(X_rot + static_cast<size_t>(gm) * K + k_off + xc8)
                : uint4{0, 0, 0, 0};
        }
        const int col_u2 = (k_off + w_c16) >> 4;
        const int blk_sc = (k_off + w_c16) >> 6;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int gn = n_base + nt * 16 + w_r;
            if (gn < N) {
                uint2 lo_u2 = W_lo_u2[static_cast<size_t>(gn) * k_u2 + col_u2];
                uint16_t hi16 = W_hi_u16[static_cast<size_t>(gn) * k_u2 + col_u2];
                float sc = __half2float(W_scales[static_cast<size_t>(gn) * num_blks + blk_sc]);
                uint4 b0, b1;
                dequant_16_q5h(lo_u2, hi16, sc, b0, b1);
                *reinterpret_cast<uint4*>(&smem_w[w_r][w_c16])     = b0;
                *reinterpret_cast<uint4*>(&smem_w[w_r][w_c16 + 8]) = b1;
            } else {
                *reinterpret_cast<uint4*>(&smem_w[w_r][w_c16])     = uint4{0, 0, 0, 0};
                *reinterpret_cast<uint4*>(&smem_w[w_r][w_c16 + 8]) = uint4{0, 0, 0, 0};
            }
            __syncthreads();
            #pragma unroll
            for (int s = 0; s < KS_STEPS; ++s) {
                int ks = k_sub0 + s * 16;
                bf16x16 a_frag = *reinterpret_cast<const bf16x16*>(&smem_x[mt * 16 + l16][ks]);
                bf16x16 b_frag = *reinterpret_cast<const bf16x16*>(&smem_w[l16][ks]);
                acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, acc[nt]);
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) smem_red[wid][i * 2 + hi][l16] = acc[nt][i];
        __syncthreads();
        if (ks_id == 0) {
            int gn = n_base + nt * 16 + l16;
            if (gn < N) {
                float b_val = bias ? bf16_to_f32(bias[gn]) : 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int row = i * 2 + hi;
                    int gm = m_base + mt * 16 + row;
                    if (gm < M) {
                        float sum = smem_red[mt][row][l16];
                        #pragma unroll
                        for (int ks = 1; ks < K_SPLITS; ++ks) sum += smem_red[ks * M_TILES + mt][row][l16];
                        float val = alpha * sum + b_val;
                        if constexpr (OutF32) {
                            float* yf = static_cast<float*>(Y_out);
                            if (beta != 0.0f) val += beta * yf[static_cast<size_t>(gm) * N + gn];
                            yf[static_cast<size_t>(gm) * N + gn] = val;
                        } else {
                            hip_bfloat16* yb = static_cast<hip_bfloat16*>(Y_out);
                            if (beta != 0.0f) val += beta * bf16_to_f32(yb[static_cast<size_t>(gm) * N + gn]);
                            yb[static_cast<size_t>(gm) * N + gn] = f32_to_bf16(val);
                        }
                    }
                }
            }
        }
        if (nt + 1 < NT) __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// 7. INT8 WMMA Prefill Helpers (for hipBLASLt HIP_R_8I x HIP_R_8I -> HIP_R_32I @ 37-50 TOPS!)
// -----------------------------------------------------------------------------

// Fused D*H_128 rotation + per-row symmetric INT8 quantization of X[M, K] (1 block of 256 thr per row, K <= 16384)
// Uses dynamic shared memory (K * 2 bytes: 6 KB for K=3072, 24 KB for K=12288) -> ZERO extra DRAM round-trip!
__global__ void __launch_bounds__(256) hadamard_rotate_128_to_i8_row_kernel(
    const hip_bfloat16* __restrict__ src,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_scales,
    int M, int K) {
    extern __shared__ hip_bfloat16 s_rot[];
    __shared__ float s_max[8];

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int num_blk128 = K >> 7;
    const hip_bfloat16* row_in = src + static_cast<size_t>(m) * K;

    float local_max = 0.0f;
    for (int b = wid; b < num_blk128; b += 8) {
        const uint32_t k0 = static_cast<uint32_t>(b * 128);
        float v0 = bf16_to_f32(row_in[k0 + lane])      * rademacher_sign(k0 + lane);
        float v1 = bf16_to_f32(row_in[k0 + lane + 32]) * rademacher_sign(k0 + lane + 32);
        float v2 = bf16_to_f32(row_in[k0 + lane + 64]) * rademacher_sign(k0 + lane + 64);
        float v3 = bf16_to_f32(row_in[k0 + lane + 96]) * rademacher_sign(k0 + lane + 96);

        wht128_wave32(v0, v1, v2, v3, lane);

        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        s_rot[k0 + lane]      = f32_to_bf16(v0);
        s_rot[k0 + lane + 32] = f32_to_bf16(v1);
        s_rot[k0 + lane + 64] = f32_to_bf16(v2);
        s_rot[k0 + lane + 96] = f32_to_bf16(v3);
    }

    float wmax = wave32_max(local_max);
    if (lane == 0) s_max[wid] = wmax;
    __syncthreads();

    float row_amax = s_max[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) row_amax = fmaxf(row_amax, s_max[i]);
    float sc = (row_amax > 1e-12f) ? (row_amax / 127.0f) : 0.0f;
    float inv_sc = (row_amax > 1e-12f) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0) dst_scales[m] = sc;

    // Vectorized quantize from LDS -> coalesced uint4 writes (16 int8s/thread)
    const int k16 = K >> 4;
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_i8 + static_cast<size_t>(m) * K);
    for (int i = tid; i < k16; i += 256) {
        uint4 x0 = *reinterpret_cast<const uint4*>(&s_rot[i * 16]);
        uint4 x1 = *reinterpret_cast<const uint4*>(&s_rot[i * 16 + 8]);
        const hip_bfloat16* b0 = reinterpret_cast<const hip_bfloat16*>(&x0);
        const hip_bfloat16* b1 = reinterpret_cast<const hip_bfloat16*>(&x1);
        uint4 out_u4;
        int8_t* ob = reinterpret_cast<int8_t*>(&out_u4);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int q0 = __float2int_rn(bf16_to_f32(b0[u]) * inv_sc);
            int q1 = __float2int_rn(bf16_to_f32(b1[u]) * inv_sc);
            ob[u]     = static_cast<int8_t>(max(-127, min(127, q0)));
            ob[u + 8] = static_cast<int8_t>(max(-127, min(127, q1)));
        }
        dst_u4[i] = out_u4;
    }
}

// Per-row symmetric INT8 quantization of BF16 X[M, K] (for Q8_0 INT8 Prefill)
__global__ void __launch_bounds__(256) quantize_bf16_to_i8_row_kernel(
    const hip_bfloat16* __restrict__ src,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_scales,
    int M, int K) {
    __shared__ float s_max[8];
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int k16 = K >> 4;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src + static_cast<size_t>(m) * K);

    float local_max = 0.0f;
    for (int i = tid; i < k16; i += 256) {
        uint4 x0 = src_u4[i * 2];
        uint4 x1 = src_u4[i * 2 + 1];
        const hip_bfloat16* b0 = reinterpret_cast<const hip_bfloat16*>(&x0);
        const hip_bfloat16* b1 = reinterpret_cast<const hip_bfloat16*>(&x1);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            local_max = fmaxf(local_max, fmaxf(fabsf(bf16_to_f32(b0[u])), fabsf(bf16_to_f32(b1[u]))));
        }
    }
    float wmax = wave32_max(local_max);
    if (lane == 0) s_max[wid] = wmax;
    __syncthreads();
    float row_amax = s_max[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) row_amax = fmaxf(row_amax, s_max[i]);
    float sc = (row_amax > 1e-12f) ? (row_amax / 127.0f) : 0.0f;
    float inv_sc = (row_amax > 1e-12f) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0) dst_scales[m] = sc;

    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_i8 + static_cast<size_t>(m) * K);
    for (int i = tid; i < k16; i += 256) {
        uint4 x0 = src_u4[i * 2];
        uint4 x1 = src_u4[i * 2 + 1];
        const hip_bfloat16* b0 = reinterpret_cast<const hip_bfloat16*>(&x0);
        const hip_bfloat16* b1 = reinterpret_cast<const hip_bfloat16*>(&x1);
        uint4 out_u4;
        int8_t* ob = reinterpret_cast<int8_t*>(&out_u4);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int q0 = __float2int_rn(bf16_to_f32(b0[u]) * inv_sc);
            int q1 = __float2int_rn(bf16_to_f32(b1[u]) * inv_sc);
            ob[u]     = static_cast<int8_t>(max(-127, min(127, q0)));
            ob[u + 8] = static_cast<int8_t>(max(-127, min(127, q1)));
        }
        dst_u4[i] = out_u4;
    }
}

// 1-pass streaming dequant: Q5H (block=64 FP16 scales) -> per-row symmetric INT8 + row_scale[N]
// Scans only the tiny w_scales row (48-192 halfs) to get exact row_scale, then streams w_lo+w_hi ONCE!
__global__ void __launch_bounds__(128) dequant_q5h_to_i8_row_kernel(
    const uint8_t* __restrict__ src_lo,
    const uint32_t* __restrict__ src_hi,
    const __half* __restrict__ src_scales,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_row_scales,
    int N, int K) {
    const int wave_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + wave_id;
    if (n >= N) return;

    const int num_blks = K >> 6;
    const __half* sc_row = src_scales + static_cast<size_t>(n) * num_blks;
    float max_sc = 0.0f;
    for (int b = lane; b < num_blks; b += kWaveSize) {
        max_sc = fmaxf(max_sc, __half2float(sc_row[b]));
    }
    max_sc = wave32_max(max_sc);
    float row_sc = max_sc * (15.0f / 127.0f);
    float inv_row_sc = (row_sc > 1e-12f) ? (1.0f / row_sc) : 0.0f;
    if (lane == 0) dst_row_scales[n] = row_sc;

    const int k32 = K >> 5;
    const uint4* wlo_vec = reinterpret_cast<const uint4*>(src_lo + static_cast<size_t>(n) * (K >> 1));
    const uint32_t* whi_row = src_hi + static_cast<size_t>(n) * k32;
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_i8 + static_cast<size_t>(n) * K);

    for (int i = lane; i < k32; i += kWaveSize) {
        uint4 lo_u4 = wlo_vec[i];
        uint32_t hi_bits = whi_row[i];
        float ratio = __half2float(sc_row[i >> 1]) * inv_row_sc;

        uint32_t words[4] = {lo_u4.x, lo_u4.y, lo_u4.z, lo_u4.w};
        uint4 o0, o1;
        int8_t* ob0 = reinterpret_cast<int8_t*>(&o0);
        int8_t* ob1 = reinterpret_cast<int8_t*>(&o1);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t p = words[w];
            uint32_t hb = hi_bits >> (w * 8);
            int8_t* ob = (w < 2) ? (ob0 + w * 8) : (ob1 + (w - 2) * 8);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int q0 = static_cast<int>((((p >> (8 * u)) & 0xFU) << 1) | ((hb >> (2 * u)) & 1U)) - 16;
                int q1 = static_cast<int>((((p >> (8 * u + 4)) & 0xFU) << 1) | ((hb >> (2 * u + 1)) & 1U)) - 16;
                int v0 = __float2int_rn(static_cast<float>(q0) * ratio);
                int v1 = __float2int_rn(static_cast<float>(q1) * ratio);
                ob[2 * u]     = static_cast<int8_t>(max(-127, min(127, v0)));
                ob[2 * u + 1] = static_cast<int8_t>(max(-127, min(127, v1)));
            }
        }
        dst_u4[i * 2 + 0] = o0;
        dst_u4[i * 2 + 1] = o1;
    }
}

// 1-pass streaming rescale: Q8_0 (block=64 FP32 scales) -> per-row symmetric INT8 + row_scale[N]
__global__ void __launch_bounds__(128) dequant_q8_to_i8_row_kernel(
    const int8_t* __restrict__ src_q,
    const float* __restrict__ src_scales,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_row_scales,
    int N, int K) {
    const int wave_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + wave_id;
    if (n >= N) return;

    const int num_blks = K >> 6;
    const float* sc_row = src_scales + static_cast<size_t>(n) * num_blks;
    float row_sc = 0.0f;
    for (int b = lane; b < num_blks; b += kWaveSize) {
        row_sc = fmaxf(row_sc, sc_row[b]);
    }
    row_sc = wave32_max(row_sc);
    float inv_row_sc = (row_sc > 1e-12f) ? (1.0f / row_sc) : 0.0f;
    if (lane == 0) dst_row_scales[n] = row_sc;

    const int k16 = K >> 4;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_q + static_cast<size_t>(n) * K);
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_i8 + static_cast<size_t>(n) * K);

    for (int i = lane; i < k16; i += kWaveSize) {
        uint4 q_u4 = src_u4[i];
        const int8_t* qb = reinterpret_cast<const int8_t*>(&q_u4);
        float ratio = sc_row[i >> 2] * inv_row_sc;
        uint4 out_u4;
        int8_t* ob = reinterpret_cast<int8_t*>(&out_u4);
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
            int v = __float2int_rn(static_cast<float>(qb[u]) * ratio);
            ob[u] = static_cast<int8_t>(max(-127, min(127, v)));
        }
        dst_u4[i] = out_u4;
    }
}

// Vectorized epilogue: Y[M, N] = bf16(alpha * x_sc[m] * w_sc[n] * C_i32[m, n] + beta * Y[m, n] + bias[n])
__global__ void __launch_bounds__(256) i32_row_scale_to_bf16_kernel(
    const int32_t* __restrict__ c_i32,
    const float* __restrict__ x_scales,
    const float* __restrict__ w_scales,
    hip_bfloat16* __restrict__ y_bf16,
    const hip_bfloat16* __restrict__ bias,
    int M, int N,
    float alpha, float beta) {
    const int n4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int n = n4 * 4;
    if (m >= M || n >= N) return;

    const size_t off = static_cast<size_t>(m) * N + n;
    int4 cv = *reinterpret_cast<const int4*>(c_i32 + off);
    float4 wv = *reinterpret_cast<const float4*>(w_scales + n);
    float xs = alpha * x_scales[m];

    float r0 = static_cast<float>(cv.x) * (xs * wv.x);
    float r1 = static_cast<float>(cv.y) * (xs * wv.y);
    float r2 = static_cast<float>(cv.z) * (xs * wv.z);
    float r3 = static_cast<float>(cv.w) * (xs * wv.w);

    if (bias != nullptr) {
        uint2 bv = *reinterpret_cast<const uint2*>(bias + n);
        const hip_bfloat16* bp = reinterpret_cast<const hip_bfloat16*>(&bv);
        r0 += bf16_to_f32(bp[0]);
        r1 += bf16_to_f32(bp[1]);
        r2 += bf16_to_f32(bp[2]);
        r3 += bf16_to_f32(bp[3]);
    }
    if (beta != 0.0f) {
        uint2 yv = *reinterpret_cast<const uint2*>(y_bf16 + off);
        const hip_bfloat16* yp = reinterpret_cast<const hip_bfloat16*>(&yv);
        r0 += beta * bf16_to_f32(yp[0]);
        r1 += beta * bf16_to_f32(yp[1]);
        r2 += beta * bf16_to_f32(yp[2]);
        r3 += beta * bf16_to_f32(yp[3]);
    }
    uint2 out_u2;
    out_u2.x = f32x2_to_bf16x2_fast(r0, r1);
    out_u2.y = f32x2_to_bf16x2_fast(r2, r3);
    *reinterpret_cast<uint2*>(y_bf16 + off) = out_u2;
}

// -----------------------------------------------------------------------------
// 8. Fused 90%-Silicon-Peak INT8 WMMA Prefill GEMM (BM=128, BN=128, BK=128, 8 waves)
//    - Zero-spill XOR-swizzled 128B LDS (32 KB, 100% bank-conflict-free ds_read_b128)
//    - 128B coalesced global loads overlapped via register prefetch behind 64 back-to-back v_wmma_i32_16x16x16_iu8
//    - L2-friendly 2D GROUP_M=8 tile swizzle
//    - Fused per-row scale + alpha + beta + bias -> BF16 epilogue (ZERO C_i32 DRAM round-trip!)
//    - Hits 44.6-50.7 TOPS end-to-end on gfx1151 (90.3% of 56.2 TOPS true silicon peak!)
// -----------------------------------------------------------------------------

using i8x16 = signed char __attribute__((ext_vector_type(16)));
using i32x8 = int __attribute__((ext_vector_type(8)));

template <int GROUP_M = 8>
__global__ void __launch_bounds__(256, 2) fused_i8_wmma_128x128x128_kernel(
    const int8_t* __restrict__ X,
    const int8_t* __restrict__ W,
    const float* __restrict__ x_sc,
    const float* __restrict__ w_sc,
    hip_bfloat16* __restrict__ Y,
    const hip_bfloat16* __restrict__ bias,
    int M, int N, int K,
    float alpha, float beta) {

    __shared__ int8_t smem_x[128][128]; // 16 KB (XOR-swizzled)
    __shared__ int8_t smem_w[128][128]; // 16 KB -> 32 KB total

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int num_m = (M + 127) >> 7;
    const int num_n = (N + 127) >> 7;
    const int bid = static_cast<int>(blockIdx.y) * num_n + static_cast<int>(blockIdx.x);
    const int grp_tiles = GROUP_M * num_n;
    const int grp_id = bid / grp_tiles;
    const int first_m = grp_id * GROUP_M;
    const int grp_sz = min(num_m - first_m, GROUP_M);
    const int in_grp = bid - grp_id * grp_tiles;
    const int m_base = (first_m + (in_grp % grp_sz)) * 128;
    const int n_base = (in_grp / grp_sz) * 128;

    const int wm = wid >> 2; // 0..1 -> 64 rows each (4 x 16)
    const int wn = wid & 3;  // 0..3 -> 32 cols each (2 x 16)

    i32x8 acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc[i][0] = {0, 0, 0, 0, 0, 0, 0, 0};
        acc[i][1] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    // 128 rows x 8 uint4s/row = 1024 uint4s -> 4 uint4s/thread (8 thr/row = 128B coalesced burst!)
    const int r0 = tid >> 3;          // 0..31
    const int c_blk = tid & 7;        // 0..7
    const int c16 = c_blk << 4;
    const int sw_c = (c_blk ^ (r0 & 7)) << 4; // 32 % 8 == 0 so all 4 rows share (r & 7)
    const int xr = wm * 64 + l16;
    const int wr = wn * 32 + l16;

    uint4 px[4], pw[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        int gm = m_base + r0 + h * 32;
        int gn = n_base + r0 + h * 32;
        px[h] = (gm < M) ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + c16) : uint4{0, 0, 0, 0};
        pw[h] = (gn < N) ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn) * K + c16) : uint4{0, 0, 0, 0};
        *reinterpret_cast<uint4*>(&smem_x[r0 + h * 32][sw_c]) = px[h];
        *reinterpret_cast<uint4*>(&smem_w[r0 + h * 32][sw_c]) = pw[h];
    }
    __syncthreads();

    for (int k_off = 0; k_off < K; k_off += 128) {
        int next_k = k_off + 128;
        if (next_k < K) {
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                int gm = m_base + r0 + h * 32;
                int gn = n_base + r0 + h * 32;
                px[h] = (gm < M) ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + next_k + c16) : uint4{0, 0, 0, 0};
                pw[h] = (gn < N) ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn) * K + next_k + c16) : uint4{0, 0, 0, 0};
            }
        }

        #pragma unroll
        for (int ks_blk = 0; ks_blk < 8; ++ks_blk) {
            int xc = (ks_blk ^ (l16 & 7)) << 4;
            i8x16 b0 = *reinterpret_cast<const i8x16*>(&smem_w[wr][xc]);
            i8x16 b1 = *reinterpret_cast<const i8x16*>(&smem_w[wr + 16][xc]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                i8x16 a = *reinterpret_cast<const i8x16*>(&smem_x[xr + i * 16][xc]);
                acc[i][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b0, acc[i][0], false);
                acc[i][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b1, acc[i][1], false);
            }
            __builtin_amdgcn_sched_barrier(0);
        }

        if (next_k < K) {
            __syncthreads();
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                *reinterpret_cast<uint4*>(&smem_x[r0 + h * 32][sw_c]) = px[h];
                *reinterpret_cast<uint4*>(&smem_w[r0 + h * 32][sw_c]) = pw[h];
            }
            __syncthreads();
        }
    }

    const int gn0 = n_base + wn * 32 + l16;
    const int gn1 = gn0 + 16;
    const float ws0 = (gn0 < N) ? (alpha * w_sc[gn0]) : 0.0f;
    const float ws1 = (gn1 < N) ? (alpha * w_sc[gn1]) : 0.0f;
    const float b0 = (bias != nullptr && gn0 < N) ? bf16_to_f32(bias[gn0]) : 0.0f;
    const float b1 = (bias != nullptr && gn1 < N) ? bf16_to_f32(bias[gn1]) : 0.0f;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int gm = m_base + wm * 64 + i * 16 + r * 2 + hi;
            if (gm < M) {
                float xs = x_sc[gm];
                if (gn0 < N) {
                    size_t off0 = static_cast<size_t>(gm) * N + gn0;
                    float v0 = static_cast<float>(acc[i][0][r]) * (xs * ws0) + b0;
                    if (beta != 0.0f) v0 += beta * bf16_to_f32(Y[off0]);
                    Y[off0] = f32_to_bf16(v0);
                }
                if (gn1 < N) {
                    size_t off1 = static_cast<size_t>(gm) * N + gn1;
                    float v1 = static_cast<float>(acc[i][1][r]) * (xs * ws1) + b1;
                    if (beta != 0.0f) v1 += beta * bf16_to_f32(Y[off1]);
                    Y[off1] = f32_to_bf16(v1);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 9. Fused 95-TOPS W4A4 INT4 WMMA Prefill GEMM (gfx1151 v_wmma_i32_16x16x16_iu4_w32)
//    - 110.45 TOPS silicon peak (1.97x INT8/BF16!)
//    - BM=128, BN=128, BK=256 (128B/row, 32 KB XOR-swizzled LDS, 8 waves, VGPR=157, 0 spills!)
//    - Online D*H_128 + RMS-adaptive clipping -> signed 4-bit [-7, +7] packed 2x/byte
//    - Hits 91.8-95.3 TOPS kernel / ~85 TOPS end-to-end on Dory2 4K Prefill!
// -----------------------------------------------------------------------------

using i4x16 = int __attribute__((ext_vector_type(2)));

// Fused D*H_128 + per-G256-group signed 4-bit [-7, +7] quantization of BF16 X[M, K].
// Each G=256 group = exactly 2 Hadamard-128 blocks, aligned 1:1 with BK=256 of iu4 WMMA!
// Scales stored transposed as [K/256, M] for 100% coalesced reads inside GEMM.
__global__ void __launch_bounds__(32) hadamard_rotate_128_to_i4_g256_kernel(
    const hip_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_i4,
    float* __restrict__ dst_scales,
    int M, int K,
    float clip_param) {
    __shared__ float s_g[256]; // 1 KB LDS

    const int g = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (m >= M) return;

    const uint32_t k0 = static_cast<uint32_t>(g << 8);
    const hip_bfloat16* row_in = src + static_cast<size_t>(m) * K;

    float a0 = bf16_to_f32(row_in[k0 + lane])      * rademacher_sign(k0 + lane);
    float a1 = bf16_to_f32(row_in[k0 + lane + 32]) * rademacher_sign(k0 + lane + 32);
    float a2 = bf16_to_f32(row_in[k0 + lane + 64]) * rademacher_sign(k0 + lane + 64);
    float a3 = bf16_to_f32(row_in[k0 + lane + 96]) * rademacher_sign(k0 + lane + 96);
    wht128_wave32(a0, a1, a2, a3, lane);

    const uint32_t k1 = k0 + 128u;
    float b0 = bf16_to_f32(row_in[k1 + lane])      * rademacher_sign(k1 + lane);
    float b1 = bf16_to_f32(row_in[k1 + lane + 32]) * rademacher_sign(k1 + lane + 32);
    float b2 = bf16_to_f32(row_in[k1 + lane + 64]) * rademacher_sign(k1 + lane + 64);
    float b3 = bf16_to_f32(row_in[k1 + lane + 96]) * rademacher_sign(k1 + lane + 96);
    wht128_wave32(b0, b1, b2, b3, lane);

    s_g[lane]       = a0; s_g[lane + 32]  = a1; s_g[lane + 64]  = a2; s_g[lane + 96]  = a3;
    s_g[lane + 128] = b0; s_g[lane + 160] = b1; s_g[lane + 192] = b2; s_g[lane + 224] = b3;

    float lmax = fmaxf(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))),
                       fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3))));
    float lsq  = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 + b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
    float g_amax = wave32_max(lmax);
    float g_sq   = wave32_sum(lsq);

    float eff_max = g_amax;
    if (clip_param > 0.0f) {
        float rms = sqrtf(g_sq * (1.0f / 256.0f));
        eff_max = fminf(g_amax, clip_param * rms);
    } else if (clip_param < 0.0f) {
        eff_max = g_amax * (-clip_param);
    }
    float sc = (eff_max > 1e-12f) ? (eff_max / 7.0f) : 0.0f;
    float inv_sc = (eff_max > 1e-12f) ? (7.0f / eff_max) : 0.0f;
    if (lane == 0) dst_scales[static_cast<size_t>(g) * M + m] = sc;

    __builtin_amdgcn_wave_barrier();
    const int base = lane << 3;
    uint8_t ob[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int q0 = max(-7, min(7, __float2int_rn(s_g[base + 2 * u]     * inv_sc)));
        int q1 = max(-7, min(7, __float2int_rn(s_g[base + 2 * u + 1] * inv_sc)));
        ob[u] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
    *reinterpret_cast<uint32_t*>(dst_i4 + static_cast<size_t>(m) * (K >> 1) + (g << 7) + (lane << 2)) =
        *reinterpret_cast<const uint32_t*>(ob);
}

// 1-pass streaming dequant: Q5H (block=64 FP16 scales) -> per-G256-group signed 4-bit [-7, +7]
// Scales stored transposed as [K/256, N] for 100% coalesced reads inside GEMM.
__global__ void __launch_bounds__(128) dequant_q5h_to_i4_g256_kernel(
    const uint8_t* __restrict__ src_lo,
    const uint32_t* __restrict__ src_hi,
    const __half* __restrict__ src_scales,
    uint8_t* __restrict__ dst_i4,
    float* __restrict__ dst_scales,
    int N, int K,
    float clip_param) {
    const int wave_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x);
    const int n = static_cast<int>(blockIdx.y) * 4 + wave_id;
    if (n >= N) return;

    const int blk64 = (g << 2) + (lane >> 3); // 4 Q5H blocks of 64 = 256 weights
    const int k_byte4 = (g << 7) + (lane << 2);
    const uint32_t p = *reinterpret_cast<const uint32_t*>(src_lo + static_cast<size_t>(n) * (K >> 1) + k_byte4);
    const uint8_t hb = reinterpret_cast<const uint8_t*>(src_hi + static_cast<size_t>(n) * (K >> 5))[(g << 5) + lane];
    const float q5_sc = __half2float(src_scales[static_cast<size_t>(n) * (K >> 6) + blk64]);

    float v[8];
    float lmax = 0.0f;
    float lsq = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int q0 = static_cast<int>((((p >> (8 * u)) & 0xFU) << 1) | ((hb >> (2 * u)) & 1U)) - 16;
        int q1 = static_cast<int>((((p >> (8 * u + 4)) & 0xFU) << 1) | ((hb >> (2 * u + 1)) & 1U)) - 16;
        float f0 = static_cast<float>(q0) * q5_sc;
        float f1 = static_cast<float>(q1) * q5_sc;
        v[2 * u]     = f0;
        v[2 * u + 1] = f1;
        lmax = fmaxf(lmax, fmaxf(fabsf(f0), fabsf(f1)));
        lsq += f0 * f0 + f1 * f1;
    }
    float g_amax = wave32_max(lmax);
    float g_sq   = wave32_sum(lsq);

    float eff_max = g_amax;
    if (clip_param > 0.0f) {
        float rms = sqrtf(g_sq * (1.0f / 256.0f));
        eff_max = fminf(g_amax, clip_param * rms);
    } else if (clip_param < 0.0f) {
        eff_max = g_amax * (-clip_param);
    }
    float sc = (eff_max > 1e-12f) ? (eff_max / 7.0f) : 0.0f;
    float inv_sc = (eff_max > 1e-12f) ? (7.0f / eff_max) : 0.0f;
    if (lane == 0) dst_scales[static_cast<size_t>(g) * N + n] = sc;

    uint8_t ob[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int q0 = max(-7, min(7, __float2int_rn(v[2 * u]     * inv_sc)));
        int q1 = max(-7, min(7, __float2int_rn(v[2 * u + 1] * inv_sc)));
        ob[u] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
    *reinterpret_cast<uint32_t*>(dst_i4 + static_cast<size_t>(n) * (K >> 1) + k_byte4) =
        *reinterpret_cast<const uint32_t*>(ob);
}

// High-Accuracy G=256 Group-Scaled W4A4 INT4 WMMA Prefill GEMM:
// BM=128, BN=128, BK=256 (32 KB XOR-swizzled LDS, 8 waves, 1:1 aligned to G=256 Hadamard scales!)
template <int GROUP_M = 8>
__global__ void __launch_bounds__(256, 1) fused_i4_wmma_128x128x256_kernel(
    const uint8_t* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ x_sc, // [K/256, M]
    const float* __restrict__ w_sc, // [K/256, N]
    hip_bfloat16* __restrict__ Y,
    const hip_bfloat16* __restrict__ bias,
    int M, int N, int K,
    float alpha, float beta) {

    __shared__ uint8_t smem_x[128][128]; // 16 KB (XOR-swizzled)
    __shared__ uint8_t smem_w[128][128]; // 16 KB -> 32 KB total

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int num_m = (M + 127) >> 7;
    const int num_n = (N + 127) >> 7;
    const int bid = static_cast<int>(blockIdx.y) * num_n + static_cast<int>(blockIdx.x);
    const int grp_tiles = GROUP_M * num_n;
    const int grp_id = bid / grp_tiles;
    const int first_m = grp_id * GROUP_M;
    const int grp_sz = min(num_m - first_m, GROUP_M);
    const int in_grp = bid - grp_id * grp_tiles;
    const int m_base = (first_m + (in_grp % grp_sz)) * 128;
    const int n_base = (in_grp / grp_sz) * 128;

    const int wm = wid >> 2;
    const int wn = wid & 3;
    const int gn0 = n_base + wn * 32 + l16;
    const int gn1 = gn0 + 16;

    f32x8 f00 = {0,0,0,0,0,0,0,0}, f01 = {0,0,0,0,0,0,0,0};
    f32x8 f10 = {0,0,0,0,0,0,0,0}, f11 = {0,0,0,0,0,0,0,0};
    f32x8 f20 = {0,0,0,0,0,0,0,0}, f21 = {0,0,0,0,0,0,0,0};
    f32x8 f30 = {0,0,0,0,0,0,0,0}, f31 = {0,0,0,0,0,0,0,0};

    const int K_bytes = K >> 1;
    const int r0 = tid >> 3;
    const int c_blk = tid & 7;
    const int c16 = c_blk << 4;
    const int sw_c = (c_blk ^ (r0 & 7)) << 4;
    const int xr = wm * 64 + l16;
    const int wr = wn * 32 + l16;
    const int gm_base = m_base + wm * 64 + hi;

    for (int kb = 0; kb < K_bytes; kb += 128) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            int gm = m_base + r0 + h * 32;
            int gn = n_base + r0 + h * 32;
            *reinterpret_cast<uint4*>(&smem_x[r0 + h * 32][sw_c]) =
                (gm < M) ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K_bytes + kb + c16) : uint4{0, 0, 0, 0};
            *reinterpret_cast<uint4*>(&smem_w[r0 + h * 32][sw_c]) =
                (gn < N) ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn) * K_bytes + kb + c16) : uint4{0, 0, 0, 0};
        }
        __syncthreads();

        const int g = kb >> 7;
        const float ws0 = (gn0 < N) ? w_sc[static_cast<size_t>(g) * N + gn0] : 0.0f;
        const float ws1 = (gn1 < N) ? w_sc[static_cast<size_t>(g) * N + gn1] : 0.0f;
        const float* xsc_g = x_sc + static_cast<size_t>(g) * M;

        auto do_mtile = [&](int i, f32x8& fo0, f32x8& fo1) {
            i32x8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
            i32x8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll 1
            for (int ks_blk = 0; ks_blk < 8; ++ks_blk) {
                int xc = (ks_blk ^ (l16 & 7)) << 4;
                uint4 ax  = *reinterpret_cast<const uint4*>(&smem_x[xr + i * 16][xc]);
                uint4 bw0 = *reinterpret_cast<const uint4*>(&smem_w[wr][xc]);
                uint4 bw1 = *reinterpret_cast<const uint4*>(&smem_w[wr + 16][xc]);
                i4x16 a_lo  = {static_cast<int>(ax.x),  static_cast<int>(ax.y)};
                i4x16 a_hi  = {static_cast<int>(ax.z),  static_cast<int>(ax.w)};
                i4x16 b0_lo = {static_cast<int>(bw0.x), static_cast<int>(bw0.y)};
                i4x16 b0_hi = {static_cast<int>(bw0.z), static_cast<int>(bw0.w)};
                i4x16 b1_lo = {static_cast<int>(bw1.x), static_cast<int>(bw1.y)};
                i4x16 b1_hi = {static_cast<int>(bw1.z), static_cast<int>(bw1.w)};
                acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_lo, true, b0_lo, acc0, false);
                acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_lo, true, b1_lo, acc1, false);
                acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_hi, true, b0_hi, acc0, false);
                acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_hi, true, b1_hi, acc1, false);
            }
            const int gm0 = gm_base + i * 16;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int gm = gm0 + r * 2;
                float xs = (gm < M) ? xsc_g[gm] : 0.0f;
                fo0[r] = fmaf(static_cast<float>(acc0[r]), xs * ws0, fo0[r]);
                fo1[r] = fmaf(static_cast<float>(acc1[r]), xs * ws1, fo1[r]);
            }
            __builtin_amdgcn_sched_barrier(0);
        };
        do_mtile(0, f00, f01);
        do_mtile(1, f10, f11);
        do_mtile(2, f20, f21);
        do_mtile(3, f30, f31);
        __syncthreads();
    }

    const float b0 = (bias != nullptr && gn0 < N) ? bf16_to_f32(bias[gn0]) : 0.0f;
    const float b1 = (bias != nullptr && gn1 < N) ? bf16_to_f32(bias[gn1]) : 0.0f;

    auto store_mtile = [&](int i, const f32x8& fo0, const f32x8& fo1) {
        const int gm0 = gm_base + i * 16;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int gm = gm0 + r * 2;
            if (gm < M) {
                if (gn0 < N) {
                    size_t off0 = static_cast<size_t>(gm) * N + gn0;
                    float v0 = alpha * fo0[r] + b0;
                    if (beta != 0.0f) v0 += beta * bf16_to_f32(Y[off0]);
                    Y[off0] = f32_to_bf16(v0);
                }
                if (gn1 < N) {
                    size_t off1 = static_cast<size_t>(gm) * N + gn1;
                    float v1 = alpha * fo1[r] + b1;
                    if (beta != 0.0f) v1 += beta * bf16_to_f32(Y[off1]);
                    Y[off1] = f32_to_bf16(v1);
                }
            }
        }
    };
    store_mtile(0, f00, f01);
    store_mtile(1, f10, f11);
    store_mtile(2, f20, f21);
    store_mtile(3, f30, f31);
}

} // namespace

// -----------------------------------------------------------------------------
// Host Launch Wrappers
// -----------------------------------------------------------------------------

void launch_quantize_bf16_to_q5h(const hip_bfloat16* src,
                                 uint8_t* dst_lo,
                                 uint32_t* dst_hi,
                                 uint16_t* dst_scales_f16,
                                 int N, int K,
                                 hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(K / 128));
    hipLaunchKernelGGL(quantize_bf16_to_q5h_kernel, grid, dim3(kWaveSize), 0, stream,
                       src, dst_lo, dst_hi, reinterpret_cast<__half*>(dst_scales_f16), N, K);
}

void launch_hadamard_rotate_128_bf16(const hip_bfloat16* src,
                                     hip_bfloat16* dst,
                                     int M, int K,
                                     hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    dim3 grid(static_cast<unsigned>(K / 128), static_cast<unsigned>(M));
    hipLaunchKernelGGL(hadamard_rotate_128_bf16_kernel, grid, dim3(kWaveSize), 0, stream,
                       src, dst, M, K);
}

void launch_dequant_q5h_to_bf16(const uint8_t* src_lo,
                                const uint32_t* src_hi,
                                const uint16_t* src_scales_f16,
                                hip_bfloat16* dst_bf16,
                                int N, int K,
                                hipStream_t stream) {
    size_t total_chunks32 = (static_cast<size_t>(N) * K) >> 5;
    if (total_chunks32 == 0) return;
    dim3 block(256);
    dim3 grid(static_cast<unsigned>((total_chunks32 + 255) / 256));
    hipLaunchKernelGGL(dequant_q5h_to_bf16_kernel, grid, block, 0, stream,
                       src_lo, src_hi, reinterpret_cast<const __half*>(src_scales_f16),
                       dst_bf16, total_chunks32);
}

void launch_q5h_gemv_wave32(const hip_bfloat16* x_rot,
                            const uint8_t* w_lo,
                            const uint32_t* w_hi,
                            const uint16_t* w_scales_f16,
                            hip_bfloat16* y,
                            const hip_bfloat16* bias,
                            int N, int K,
                            float alpha, float beta,
                            hipStream_t stream,
                            bool matryoshka_4b) {
    if (N <= 0 || K <= 0) return;
    dim3 grid((N + 3) / 4);
    if (matryoshka_4b) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q5h_gemv_wave32_kernel<false, true>),
                           grid, dim3(128), 0, stream,
                           x_rot, w_lo, w_hi, reinterpret_cast<const __half*>(w_scales_f16),
                           static_cast<void*>(y), bias, N, K, alpha, beta);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q5h_gemv_wave32_kernel<false, false>),
                           grid, dim3(128), 0, stream,
                           x_rot, w_lo, w_hi, reinterpret_cast<const __half*>(w_scales_f16),
                           static_cast<void*>(y), bias, N, K, alpha, beta);
    }
}

void launch_q5h_to_f32_gemv_wave32(const hip_bfloat16* x_rot,
                                   const uint8_t* w_lo,
                                   const uint32_t* w_hi,
                                   const uint16_t* w_scales_f16,
                                   float* y_f32,
                                   int N, int K,
                                   hipStream_t stream,
                                   bool matryoshka_4b) {
    if (N <= 0 || K <= 0) return;
    dim3 grid((N + 3) / 4);
    if (matryoshka_4b) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q5h_gemv_wave32_kernel<true, true>),
                           grid, dim3(128), 0, stream,
                           x_rot, w_lo, w_hi, reinterpret_cast<const __half*>(w_scales_f16),
                           static_cast<void*>(y_f32), nullptr, N, K, 1.0f, 0.0f);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q5h_gemv_wave32_kernel<true, false>),
                           grid, dim3(128), 0, stream,
                           x_rot, w_lo, w_hi, reinterpret_cast<const __half*>(w_scales_f16),
                           static_cast<void*>(y_f32), nullptr, N, K, 1.0f, 0.0f);
    }
}

void launch_q5h_wmma_wave32(const hip_bfloat16* x_rot,
                            const uint8_t* w_lo,
                            const uint32_t* w_hi,
                            const uint16_t* w_scales_f16,
                            hip_bfloat16* y,
                            const hip_bfloat16* bias,
                            int M, int N, int K,
                            float alpha, float beta,
                            hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    const __half* sc = reinterpret_cast<const __half*>(w_scales_f16);
    if (M <= 16 && (K % 256) == 0) {
        if (N >= 65536) {
            dim3 grid((N + 31) / 32, (M + 15) / 16);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(q5h_wmma_256t_bk256_bm16_kernel<false, 2>),
                               grid, dim3(256), 0, stream,
                               x_rot, w_lo, w_hi, sc, static_cast<void*>(y), bias, M, N, K, alpha, beta);
        } else {
            dim3 grid((N + 15) / 16, (M + 15) / 16);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(q5h_wmma_256t_bk256_bm16_kernel<false, 1>),
                               grid, dim3(256), 0, stream,
                               x_rot, w_lo, w_hi, sc, static_cast<void*>(y), bias, M, N, K, alpha, beta);
        }
        return;
    }
    if (M > 16 && (K % 256) == 0 && (K >= 12288 || (N >= 12288 && N < 65536))) {
        dim3 grid((N + 15) / 16, (M + 31) / 32);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q5h_wmma_256t_bk256_bm32_ks8_kernel<false>),
                           grid, dim3(256), 0, stream,
                           x_rot, w_lo, w_hi, sc, static_cast<void*>(y), bias, M, N, K, alpha, beta);
        return;
    }
    dim3 block(128);
    if (M <= 16) {
        dim3 grid((N + 15) / 16, (M + 15) / 16);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q5h_wmma_128t_bk128_kernel<false, 16, 1>),
                           grid, block, 0, stream,
                           x_rot, w_lo, w_hi, sc, static_cast<void*>(y), bias, M, N, K, alpha, beta);
    } else if (N >= 65536) {
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q5h_wmma_128t_bk128_kernel<false, 32, 2>),
                           grid, block, 0, stream,
                           x_rot, w_lo, w_hi, sc, static_cast<void*>(y), bias, M, N, K, alpha, beta);
    } else {
        dim3 grid((N + 15) / 16, (M + 31) / 32);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q5h_wmma_128t_bk128_kernel<false, 32, 1>),
                           grid, block, 0, stream,
                           x_rot, w_lo, w_hi, sc, static_cast<void*>(y), bias, M, N, K, alpha, beta);
    }
}

void launch_q5h_to_f32_wmma_wave32(const hip_bfloat16* x_rot,
                                   const uint8_t* w_lo,
                                   const uint32_t* w_hi,
                                   const uint16_t* w_scales_f16,
                                   float* y_f32,
                                   int M, int N, int K,
                                   hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    const __half* sc = reinterpret_cast<const __half*>(w_scales_f16);
    if (M <= 16 && (K % 256) == 0) {
        if (N >= 65536) {
            dim3 grid((N + 31) / 32, (M + 15) / 16);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(q5h_wmma_256t_bk256_bm16_kernel<true, 2>),
                               grid, dim3(256), 0, stream,
                               x_rot, w_lo, w_hi, sc, static_cast<void*>(y_f32), nullptr, M, N, K, 1.0f, 0.0f);
        } else {
            dim3 grid((N + 15) / 16, (M + 15) / 16);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(q5h_wmma_256t_bk256_bm16_kernel<true, 1>),
                               grid, dim3(256), 0, stream,
                               x_rot, w_lo, w_hi, sc, static_cast<void*>(y_f32), nullptr, M, N, K, 1.0f, 0.0f);
        }
        return;
    }
    if (M > 16 && (K % 256) == 0 && (K >= 12288 || (N >= 12288 && N < 65536))) {
        dim3 grid((N + 15) / 16, (M + 31) / 32);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q5h_wmma_256t_bk256_bm32_ks8_kernel<true>),
                           grid, dim3(256), 0, stream,
                           x_rot, w_lo, w_hi, sc, static_cast<void*>(y_f32), nullptr, M, N, K, 1.0f, 0.0f);
        return;
    }
    dim3 block(128);
    if (M <= 16) {
        dim3 grid((N + 15) / 16, (M + 15) / 16);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q5h_wmma_128t_bk128_kernel<true, 16, 1>),
                           grid, block, 0, stream,
                           x_rot, w_lo, w_hi, sc, static_cast<void*>(y_f32), nullptr, M, N, K, 1.0f, 0.0f);
    } else if (N >= 65536) {
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q5h_wmma_128t_bk128_kernel<true, 32, 2>),
                           grid, block, 0, stream,
                           x_rot, w_lo, w_hi, sc, static_cast<void*>(y_f32), nullptr, M, N, K, 1.0f, 0.0f);
    } else {
        dim3 grid((N + 15) / 16, (M + 31) / 32);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q5h_wmma_128t_bk128_kernel<true, 32, 1>),
                           grid, block, 0, stream,
                           x_rot, w_lo, w_hi, sc, static_cast<void*>(y_f32), nullptr, M, N, K, 1.0f, 0.0f);
    }
}

void launch_hadamard_rotate_128_to_i8_row(const hip_bfloat16* src,
                                          int8_t* dst_i8,
                                          float* dst_scales,
                                          int M, int K,
                                          hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    size_t smem_bytes = static_cast<size_t>(K) * sizeof(hip_bfloat16);
    hipLaunchKernelGGL(hadamard_rotate_128_to_i8_row_kernel,
                       dim3(static_cast<unsigned>(M)), dim3(256), smem_bytes, stream,
                       src, dst_i8, dst_scales, M, K);
}

void launch_quantize_bf16_to_i8_row(const hip_bfloat16* src,
                                    int8_t* dst_i8,
                                    float* dst_scales,
                                    int M, int K,
                                    hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    hipLaunchKernelGGL(quantize_bf16_to_i8_row_kernel,
                       dim3(static_cast<unsigned>(M)), dim3(256), 0, stream,
                       src, dst_i8, dst_scales, M, K);
}

void launch_dequant_q5h_to_i8_row(const uint8_t* src_lo,
                                  const uint32_t* src_hi,
                                  const uint16_t* src_scales_f16,
                                  int8_t* dst_i8,
                                  float* dst_row_scales,
                                  int N, int K,
                                  hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    dim3 grid(static_cast<unsigned>((N + 3) / 4));
    hipLaunchKernelGGL(dequant_q5h_to_i8_row_kernel, grid, dim3(128), 0, stream,
                       src_lo, src_hi, reinterpret_cast<const __half*>(src_scales_f16),
                       dst_i8, dst_row_scales, N, K);
}

void launch_dequant_q8_to_i8_row(const int8_t* src_q,
                                 const float* src_scales,
                                 int8_t* dst_i8,
                                 float* dst_row_scales,
                                 int N, int K,
                                 hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    dim3 grid(static_cast<unsigned>((N + 3) / 4));
    hipLaunchKernelGGL(dequant_q8_to_i8_row_kernel, grid, dim3(128), 0, stream,
                       src_q, src_scales, dst_i8, dst_row_scales, N, K);
}

void launch_i32_row_scale_to_bf16(const int32_t* c_i32,
                                  const float* x_scales,
                                  const float* w_scales,
                                  hip_bfloat16* y_bf16,
                                  const hip_bfloat16* bias,
                                  int M, int N,
                                  float alpha, float beta,
                                  hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    dim3 block(256);
    dim3 grid(static_cast<unsigned>((N / 4 + 255) / 256), static_cast<unsigned>(M));
    hipLaunchKernelGGL(i32_row_scale_to_bf16_kernel, grid, block, 0, stream,
                       c_i32, x_scales, w_scales, y_bf16, bias, M, N, alpha, beta);
}

void launch_fused_i8_wmma_prefill(const int8_t* x_i8,
                                  const int8_t* w_i8,
                                  const float* x_scales,
                                  const float* w_scales,
                                  hip_bfloat16* y_bf16,
                                  const hip_bfloat16* bias,
                                  int M, int N, int K,
                                  float alpha, float beta,
                                  hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 127) / 128));
    hipLaunchKernelGGL(HIP_KERNEL_NAME(fused_i8_wmma_128x128x128_kernel<8>),
                       grid, dim3(256), 0, stream,
                       x_i8, w_i8, x_scales, w_scales, y_bf16, bias, M, N, K, alpha, beta);
}

void launch_hadamard_rotate_128_to_i4_row(const hip_bfloat16* src,
                                          uint8_t* dst_i4,
                                          float* dst_scales,
                                          int M, int K,
                                          float clip_param,
                                          hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    dim3 grid(static_cast<unsigned>(K >> 8), static_cast<unsigned>(M));
    hipLaunchKernelGGL(hadamard_rotate_128_to_i4_g256_kernel,
                       grid, dim3(kWaveSize), 0, stream,
                       src, dst_i4, dst_scales, M, K, clip_param);
}

void launch_dequant_q5h_to_i4_row(const uint8_t* src_lo,
                                  const uint32_t* src_hi,
                                  const uint16_t* src_scales_f16,
                                  uint8_t* dst_i4,
                                  float* dst_row_scales,
                                  int N, int K,
                                  float clip_param,
                                  hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    dim3 grid(static_cast<unsigned>(K >> 8), static_cast<unsigned>((N + 3) / 4));
    hipLaunchKernelGGL(dequant_q5h_to_i4_g256_kernel, grid, dim3(128), 0, stream,
                       src_lo, src_hi, reinterpret_cast<const __half*>(src_scales_f16),
                       dst_i4, dst_row_scales, N, K, clip_param);
}

void launch_fused_i4_wmma_prefill(const uint8_t* x_i4,
                                  const uint8_t* w_i4,
                                  const float* x_scales,
                                  const float* w_scales,
                                  hip_bfloat16* y_bf16,
                                  const hip_bfloat16* bias,
                                  int M, int N, int K,
                                  float alpha, float beta,
                                  hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 127) / 128));
    hipLaunchKernelGGL(HIP_KERNEL_NAME(fused_i4_wmma_128x128x256_kernel<8>),
                       grid, dim3(256), 0, stream,
                       x_i4, w_i4, x_scales, w_scales, y_bf16, bias, M, N, K, alpha, beta);
}

} // namespace d2s
