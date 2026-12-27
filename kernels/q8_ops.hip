#include "d2s/kernels_hip.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace d2s {

namespace {

constexpr int kWaveSize = 32;
constexpr float kLog2E = 1.44269504088896340736f;

using bf16x16 = short __attribute__((ext_vector_type(16)));
using i8x16   = signed char __attribute__((ext_vector_type(16)));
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

__device__ __forceinline__ hip_bfloat16 f32_to_bf16_fast(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x7fffU + ((u >> 16) & 1U);
    hip_bfloat16 r;
    r.data = static_cast<uint16_t>(u >> 16);
    return r;
}

// Branchless RNE pack of two finite floats -> packed bf16x2 (for int8 * finite_scale dequant)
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

__device__ __forceinline__ int8_t quant_i8(float v, float inv_scale) {
    int q = __float2int_rn(v * inv_scale);
    q = max(-127, min(127, q));
    return static_cast<int8_t>(q);
}

// -----------------------------------------------------------------------------
// 1. On-load GPU Quantization: BF16 [N, K] -> Q8_0 (block=64, planar int8 + f32 scale)
// -----------------------------------------------------------------------------

__global__ void quantize_bf16_to_q8_64_kernel(const hip_bfloat16* __restrict__ src,
                                              int8_t* __restrict__ dst_q,
                                              float* __restrict__ dst_scales,
                                              int N, int K) {
    const int n = static_cast<int>(blockIdx.x);   // 0..N-1 (supports N=131072 > 65535!)
    const int blk = static_cast<int>(blockIdx.y); // 0..(K/64)-1
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    if (n >= N) return;

    const int num_blks = K >> 6;
    const size_t base = static_cast<size_t>(n) * K + static_cast<size_t>(blk) * 64;
    float v0 = bf16_to_f32(src[base + lane]);
    float v1 = bf16_to_f32(src[base + lane + 32]);

    float amax = wave32_max(fmaxf(fabsf(v0), fabsf(v1)));
    float scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv_scale = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;

    dst_q[base + lane]      = quant_i8(v0, inv_scale);
    dst_q[base + lane + 32] = quant_i8(v1, inv_scale);
    if (lane == 0) {
        dst_scales[static_cast<size_t>(n) * num_blks + blk] = scale;
    }
}

// Fast coalesced 1D dequantization: Q8_0 [N, K] -> BF16 [N, K] (for Prefill M > 64 -> hipBLASLt)
__global__ void dequant_q8_64_to_bf16_kernel(const int8_t* __restrict__ src_q,
                                             const float* __restrict__ src_scales,
                                             hip_bfloat16* __restrict__ dst_bf16,
                                             size_t total_u4) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_u4) return;

    uint4 q_u4 = reinterpret_cast<const uint4*>(src_q)[idx];
    const int8_t* qb = reinterpret_cast<const int8_t*>(&q_u4);
    float sc = src_scales[idx >> 2]; // 4 consecutive uint4s = 64 elements = 1 scale block

    uint4 o0, o1;
    uint32_t* p0 = reinterpret_cast<uint32_t*>(&o0);
    uint32_t* p1 = reinterpret_cast<uint32_t*>(&o1);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        p0[u] = f32x2_to_bf16x2_fast(static_cast<float>(qb[2 * u]) * sc,
                                     static_cast<float>(qb[2 * u + 1]) * sc);
        p1[u] = f32x2_to_bf16x2_fast(static_cast<float>(qb[8 + 2 * u]) * sc,
                                     static_cast<float>(qb[8 + 2 * u + 1]) * sc);
    }
    uint4* dst4 = reinterpret_cast<uint4*>(dst_bf16);
    dst4[idx * 2 + 0] = o0;
    dst4[idx * 2 + 1] = o1;
}

// -----------------------------------------------------------------------------
// 2. Wave32 Vectorized Q8_0 GEMV (M = 1, 512-byte coalesced W_q bursts, ~195-205 GB/s!)
// -----------------------------------------------------------------------------

template <bool OutF32>
__global__ void __launch_bounds__(128) q8_gemv_wave32_kernel(
    const hip_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_q,
    const float* __restrict__ w_scales,
    void* __restrict__ y_out,
    const hip_bfloat16* __restrict__ bias,
    int N, int K,
    float alpha, float beta) {

    const int wave_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + wave_id;
    if (n >= N) return;

    const int k16 = K >> 4;
    const int num_blks = K >> 6;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_q + static_cast<size_t>(n) * K);
    const float* s_row = w_scales + static_cast<size_t>(n) * num_blks;
    const uint4* x_vec = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int i = lane; i < k16; i += kWaveSize) {
        uint4 wq_u4 = w_vec[i];
        const int8_t* qb = reinterpret_cast<const int8_t*>(&wq_u4);
        float sc = s_row[i >> 2];

        uint4 xv0 = x_vec[i * 2 + 0];
        uint4 xv1 = x_vec[i * 2 + 1];
        const hip_bfloat16* xb0 = reinterpret_cast<const hip_bfloat16*>(&xv0);
        const hip_bfloat16* xb1 = reinterpret_cast<const hip_bfloat16*>(&xv1);

        float d0 = 0.0f, d1 = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            d0 = fmaf(bf16_to_f32(xb0[u]), static_cast<float>(qb[u]), d0);
            d1 = fmaf(bf16_to_f32(xb1[u]), static_cast<float>(qb[u + 8]), d1);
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

__global__ void __launch_bounds__(128) q8_gemv_gated_wave32_kernel(
    const hip_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_q,
    const float* __restrict__ w_scales,
    const float* __restrict__ cond_table,
    const int32_t* __restrict__ token_rows,
    int table_stride, int gate_offset,
    hip_bfloat16* __restrict__ y_out,
    int N, int K) {

    const int wave_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + wave_id;
    if (n >= N) return;

    const int k16 = K >> 4;
    const int num_blks = K >> 6;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_q + static_cast<size_t>(n) * K);
    const float* s_row = w_scales + static_cast<size_t>(n) * num_blks;
    const uint4* x_vec = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int i = lane; i < k16; i += kWaveSize) {
        uint4 wq_u4 = w_vec[i];
        const int8_t* qb = reinterpret_cast<const int8_t*>(&wq_u4);
        float sc = s_row[i >> 2];

        uint4 xv0 = x_vec[i * 2 + 0];
        uint4 xv1 = x_vec[i * 2 + 1];
        const hip_bfloat16* xb0 = reinterpret_cast<const hip_bfloat16*>(&xv0);
        const hip_bfloat16* xb1 = reinterpret_cast<const hip_bfloat16*>(&xv1);

        float d0 = 0.0f, d1 = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            d0 = fmaf(bf16_to_f32(xb0[u]), static_cast<float>(qb[u]), d0);
            d1 = fmaf(bf16_to_f32(xb1[u]), static_cast<float>(qb[u + 8]), d1);
        }
        acc = fmaf(sc, d0 + d1, acc);
    }

    float sum = wave32_sum(acc);
    if (lane == 0) {
        float g = cond_table[static_cast<size_t>(token_rows[0]) * table_stride + gate_offset + n];
        y_out[n] = f32_to_bf16(sum * g);
    }
}

// -----------------------------------------------------------------------------
// 3. On-the-Fly Q8_0 -> BF16 Wave32 WMMA GEMM (M = 2..64, K % 128 == 0)
//    Streaming BN=16*NT, BK=128: each of 128 threads loads ONE uint4 (16 int8s)
//    of W_q (100% coalesced 128B bursts, half DRAM traffic of BF16!), dequantizes
//    on-the-fly into 4.35 KB smem_w[16][136], and feeds hardware BF16 WMMA!
// -----------------------------------------------------------------------------

template <bool OutF32, int BM, int NT>
__global__ void __launch_bounds__(128) q8_wmma_wave32_kernel(
    const hip_bfloat16* __restrict__ X,
    const int8_t* __restrict__ W_q,
    const float* __restrict__ W_scales,
    void* __restrict__ Y_out,
    const hip_bfloat16* __restrict__ bias,
    int M, int N, int K,
    float alpha, float beta) {

    constexpr int M_TILES = BM / 16;       // 1 (BM=16), 2 (BM=32)
    constexpr int K_SPLITS = 4 / M_TILES;  // 4 (BM=16), 2 (BM=32)
    constexpr int KS_STEPS = 8 / K_SPLITS; // 2 (BM=16), 4 (BM=32)

    __shared__ hip_bfloat16 smem_w[16][136]; // 4.35 KB
    __shared__ hip_bfloat16 smem_x[BM][136]; // 4.35 / 8.70 KB
    __shared__ float smem_red[4][16][16];    // 4.00 KB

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

    // 16 rows x 128 int8s = 128 uint4s -> EXACTLY 1 uint4 per thread!
    const int w_r = tid >> 3;          // 0..15
    const int w_c16 = (tid & 7) << 4;  // 0, 16, ..., 112
    const int num_blks = K >> 6;
    constexpr int X_U4 = (BM * 128) / 8;

    for (int k_off = 0; k_off < K; k_off += 128) {
        // Coalesced load X[BM, 128] once for all NT weight tiles
        #pragma unroll
        for (int v = tid; v < X_U4; v += 128) {
            int xr = v >> 4;
            int xc8 = (v & 15) << 3;
            int gm = m_base + xr;
            if (gm < M) {
                *reinterpret_cast<uint4*>(&smem_x[xr][xc8]) =
                    *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_off + xc8);
            } else {
                *reinterpret_cast<uint4*>(&smem_x[xr][xc8]) = uint4{0, 0, 0, 0};
            }
        }

        // Stream NT tiles of W_q[16, 128] -> dequantize into smem_w[16][136]
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int gn = n_base + nt * 16 + w_r;
            if (gn < N) {
                uint4 wq_u4 = *reinterpret_cast<const uint4*>(W_q + static_cast<size_t>(gn) * K + k_off + w_c16);
                const int8_t* qb = reinterpret_cast<const int8_t*>(&wq_u4);
                float sc = W_scales[static_cast<size_t>(gn) * num_blks + ((k_off + w_c16) >> 6)];
                uint4 b0, b1;
                uint32_t* p0 = reinterpret_cast<uint32_t*>(&b0);
                uint32_t* p1 = reinterpret_cast<uint32_t*>(&b1);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    p0[u] = f32x2_to_bf16x2_fast(static_cast<float>(qb[2 * u]) * sc,
                                                 static_cast<float>(qb[2 * u + 1]) * sc);
                    p1[u] = f32x2_to_bf16x2_fast(static_cast<float>(qb[8 + 2 * u]) * sc,
                                                 static_cast<float>(qb[8 + 2 * u + 1]) * sc);
                }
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
        for (int i = 0; i < 8; ++i) {
            smem_red[wid][i * 2 + hi][l16] = acc[nt][i];
        }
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
                        for (int ks = 1; ks < K_SPLITS; ++ks) {
                            sum += smem_red[ks * M_TILES + mt][row][l16];
                        }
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

// 256-thread (8-wave) BK=256 Q8_0 -> BF16 Wave32 WMMA GEMM (M <= 16, K % 256 == 0)
// 16 threads per W_q row => full 256B coalesced DRAM bursts (hits 179-224 GB/s on M=8..16!)
// Unioned LDS: 16.9 KB -> high occupancy on gfx1151.
template <bool OutF32, int NT>
__global__ void __launch_bounds__(256) q8_wmma_256t_bk256_bm16_kernel(
    const hip_bfloat16* __restrict__ X,
    const int8_t* __restrict__ W_q,
    const float* __restrict__ W_scales,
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
    const int k_sub0 = wid * 32; // 8 waves split BK=256 => 2 WMMA steps/wave

    f32x8 acc[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int w_r = tid >> 4;          // 0..15
    const int w_c16 = (tid & 15) << 4; // 0, 16, ..., 240 (16 threads/row = 256B burst!)
    const int num_blks = K >> 6;
    constexpr int X_U4 = (16 * 256) / 8;

    for (int k_off = 0; k_off < K; k_off += 256) {
        #pragma unroll
        for (int v = tid; v < X_U4; v += 256) {
            int xr = v >> 5;
            int xc8 = (v & 31) << 3;
            int gm = m_base + xr;
            *reinterpret_cast<uint4*>(&smem.tile.x[xr][xc8]) = (gm < M)
                ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_off + xc8)
                : uint4{0, 0, 0, 0};
        }
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int gn = n_base + nt * 16 + w_r;
            if (gn < N) {
                uint4 wq_u4 = *reinterpret_cast<const uint4*>(W_q + static_cast<size_t>(gn) * K + k_off + w_c16);
                const int8_t* qb = reinterpret_cast<const int8_t*>(&wq_u4);
                float sc = W_scales[static_cast<size_t>(gn) * num_blks + ((k_off + w_c16) >> 6)];
                uint4 b0, b1;
                uint32_t* p0 = reinterpret_cast<uint32_t*>(&b0);
                uint32_t* p1 = reinterpret_cast<uint32_t*>(&b1);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    p0[u] = f32x2_to_bf16x2_fast(static_cast<float>(qb[2 * u]) * sc,
                                                 static_cast<float>(qb[2 * u + 1]) * sc);
                    p1[u] = f32x2_to_bf16x2_fast(static_cast<float>(qb[8 + 2 * u]) * sc,
                                                 static_cast<float>(qb[8 + 2 * u + 1]) * sc);
                }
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

// 256-thread (8-wave) BK=256 BM=32 K_SPLITS=8 Q8_0 -> BF16 Wave32 WMMA GEMM (M=17..64, K % 256 == 0)
// Reuses each b_frag across 2 M-tiles (a0, a1); unioned LDS = 25.3 KB (2 blocks/CU on gfx1151!).
template <bool OutF32>
__global__ void __launch_bounds__(256) q8_wmma_256t_bk256_bm32_ks8_kernel(
    const hip_bfloat16* __restrict__ X,
    const int8_t* __restrict__ W_q,
    const float* __restrict__ W_scales,
    void* __restrict__ Y_out,
    const hip_bfloat16* __restrict__ bias,
    int M, int N, int K,
    float alpha, float beta) {

    __shared__ union {
        struct {
            hip_bfloat16 w[16][264]; // 8.45 KB
            hip_bfloat16 x[32][264]; // 16.90 KB -> total 25.34 KB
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
    constexpr int X_U4 = (32 * 256) / 8;

    for (int k_off = 0; k_off < K; k_off += 256) {
        #pragma unroll
        for (int v = tid; v < X_U4; v += 256) {
            int xr = v >> 5;
            int xc8 = (v & 31) << 3;
            int gm = m_base + xr;
            *reinterpret_cast<uint4*>(&smem.tile.x[xr][xc8]) = (gm < M)
                ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_off + xc8)
                : uint4{0, 0, 0, 0};
        }
        int gn = n_base + w_r;
        if (gn < N) {
            uint4 wq_u4 = *reinterpret_cast<const uint4*>(W_q + static_cast<size_t>(gn) * K + k_off + w_c16);
            const int8_t* qb = reinterpret_cast<const int8_t*>(&wq_u4);
            float sc = W_scales[static_cast<size_t>(gn) * num_blks + ((k_off + w_c16) >> 6)];
            uint4 b0, b1;
            uint32_t* p0 = reinterpret_cast<uint32_t*>(&b0);
            uint32_t* p1 = reinterpret_cast<uint32_t*>(&b1);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                p0[u] = f32x2_to_bf16x2_fast(static_cast<float>(qb[2 * u]) * sc,
                                             static_cast<float>(qb[2 * u + 1]) * sc);
                p1[u] = f32x2_to_bf16x2_fast(static_cast<float>(qb[8 + 2 * u]) * sc,
                                             static_cast<float>(qb[8 + 2 * u + 1]) * sc);
            }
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

// -----------------------------------------------------------------------------
// 4. Q8 Attention KV Cache Write + Q8 FlashDecoding + Q8 WMMA FlashAttention-2
//    Per-head (head_dim=128) symmetric INT8 + FP32 scale -> 132B/head (1.94x smaller!)
// -----------------------------------------------------------------------------

__global__ void kv_cache_write_q8_kernel(const hip_bfloat16* __restrict__ qkv,
                                         int qkv_stride,
                                         int q_dim, int kv_dim,
                                         int8_t* __restrict__ k_cache_q8,
                                         int8_t* __restrict__ v_cache_q8,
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
    // Grid: (T, num_kv_heads), Block: 32 (1 Wave32 per head, 4 contiguous elems/lane)
    // HND Layout: [slot, num_kv_heads, kv_stride, head_dim] int8 + [slot, num_kv_heads, kv_stride] FP16 scale
    const int t = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (t >= T || kvh >= num_kv_heads) return;

    const int seq = token_seq_ids[t];
    const int pos = token_positions[t];
    const int slot = state_slots[seq];
    const bool active = (stash == nullptr) || (loop_counts == nullptr) || (loop_counts[t] > loop);

    const int head_off = kvh * head_dim + lane * 4;
    const hip_bfloat16* kv_in = qkv + static_cast<size_t>(t) * qkv_stride + q_dim;
    hip_bfloat16* stash_row = stash ? (stash + static_cast<size_t>(t) * (2 * kv_dim)) : nullptr;

    uint2 ku = active ? *reinterpret_cast<const uint2*>(kv_in + head_off)
                      : *reinterpret_cast<const uint2*>(stash_row + head_off);
    uint2 vu = active ? *reinterpret_cast<const uint2*>(kv_in + kv_dim + head_off)
                      : *reinterpret_cast<const uint2*>(stash_row + kv_dim + head_off);
    if (stash_row) {
        *reinterpret_cast<uint2*>(stash_row + head_off)          = ku;
        *reinterpret_cast<uint2*>(stash_row + kv_dim + head_off) = vu;
    }

    float k0 = __uint_as_float((ku.x & 0xFFFFu) << 16);
    float k1 = __uint_as_float(ku.x & 0xFFFF0000u);
    float k2 = __uint_as_float((ku.y & 0xFFFFu) << 16);
    float k3 = __uint_as_float(ku.y & 0xFFFF0000u);

    float v0 = __uint_as_float((vu.x & 0xFFFFu) << 16);
    float v1 = __uint_as_float(vu.x & 0xFFFF0000u);
    float v2 = __uint_as_float((vu.y & 0xFFFFu) << 16);
    float v3 = __uint_as_float(vu.y & 0xFFFF0000u);

    float kamax = wave32_max(fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3))));
    float vamax = wave32_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    float ks = (kamax > 1e-12f) ? (kamax / 127.0f) : 0.0f;
    float ki = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
    float vs = (vamax > 1e-12f) ? (vamax / 127.0f) : 0.0f;
    float vi = (vamax > 1e-12f) ? (127.0f / vamax) : 0.0f;

    int8_t kq[4] = {quant_i8(k0, ki), quant_i8(k1, ki), quant_i8(k2, ki), quant_i8(k3, ki)};
    int8_t vq[4] = {quant_i8(v0, vi), quant_i8(v1, vi), quant_i8(v2, vi), quant_i8(v3, vi)};

    const size_t head_tok_off = (static_cast<size_t>(slot) * num_kv_heads + kvh) * kv_stride + pos;
    const size_t cache_base = head_tok_off * head_dim + lane * 4;
    *reinterpret_cast<uint32_t*>(k_cache_q8 + cache_base) = *reinterpret_cast<const uint32_t*>(kq);
    *reinterpret_cast<uint32_t*>(v_cache_q8 + cache_base) = *reinterpret_cast<const uint32_t*>(vq);

    if (lane == 0) {
        k_scales[head_tok_off] = __float2half(ks);
        v_scales[head_tok_off] = __float2half(vs);
    }
}

// 1-Wave32 GQA-3 HND Split-K Decode (head_dim=128, 512B uint4 burst + hardware sdot4 + 4-subgroup merge!):
// - 4 subgroups x 8 lanes = 32 lanes: ALL 32 lanes issue ONE contiguous 512B global_load_b128 for 4 tokens!
// - Shares EVERY K/V load across all 3 GQA Q heads inside ONE Wave32 (3x fewer L2/DRAM fetches!)
// - Hardware v_dot4_i32_i8 (sdot4) + 3-shuffle subgroup reduction + zero cross-subgroup sync in loop!
__global__ void __launch_bounds__(32) nope_gqa_splitk_q8_hnd_1w_kernel(
    const hip_bfloat16* __restrict__ qkv,
    int qkv_stride,
    const int8_t* __restrict__ k_cache_q8,
    const int8_t* __restrict__ v_cache_q8,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    hip_bfloat16* __restrict__ attn_out,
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

    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int sg   = lane >> 3;                     // 0..3 (token offset in 4-token burst)
    const int l8   = lane & 7;                      // 0..7 (16-byte chunk in head_dim=128)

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

    // Quantize all 3 GQA Q heads ONCE into int32x4 (for sdot4) + q_sc[3]
    int32_t qi[3][4];
    float q_sc[3];
    float m_val[3], l_val[3];
    float o[3][16];

    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int qh = kvh * 3 + g;
        const hip_bfloat16* q_ptr = qkv + static_cast<size_t>(t) * qkv_stride + qh * 128 + (l8 << 4);
        const uint4 q0 = *reinterpret_cast<const uint4*>(q_ptr);
        const uint4 q1 = *reinterpret_cast<const uint4*>(q_ptr + 8);
        const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        float qf[16];
        float amax = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            qf[2 * u]     = __uint_as_float((w[u] & 0xFFFFu) << 16);
            qf[2 * u + 1] = __uint_as_float(w[u] & 0xFFFF0000u);
            amax = fmaxf(amax, fmaxf(fabsf(qf[2 * u]), fabsf(qf[2 * u + 1])));
        }
        amax = fmaxf(amax, __shfl_xor(amax, 4, 8));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 8));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 8));
        q_sc[g] = (amax > 1e-12f) ? ((amax / 127.0f) * scale_log2) : 0.0f;
        float q_inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        int8_t qb[16];
        #pragma unroll
        for (int u = 0; u < 16; ++u) qb[u] = quant_i8(qf[u], q_inv);
        const int32_t* qp = reinterpret_cast<const int32_t*>(qb);
        qi[g][0] = qp[0]; qi[g][1] = qp[1]; qi[g][2] = qp[2]; qi[g][3] = qp[3];

        m_val[g] = -1e30f;
        l_val[g] = 0.0f;
        #pragma unroll
        for (int u = 0; u < 16; ++u) o[g][u] = 0.0f;
    }

    const size_t head_base = (static_cast<size_t>(slot) * num_kv_heads + kvh) * kv_stride;
    const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache_q8 + head_base * 128);
    const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache_q8 + head_base * 128);
    const __half* k_sc_h = k_scales + head_base;
    const __half* v_sc_h = v_scales + head_base;

    auto process_tok = [&](const uint4 ku, const uint4 vu, float ks, float vs) {
        const int8_t* vb = reinterpret_cast<const int8_t*>(&vu);
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            int32_t idot = 0;
            idot = __builtin_amdgcn_sudot4(true, qi[g][0], true, static_cast<int32_t>(ku.x), idot, false);
            idot = __builtin_amdgcn_sudot4(true, qi[g][1], true, static_cast<int32_t>(ku.y), idot, false);
            idot = __builtin_amdgcn_sudot4(true, qi[g][2], true, static_cast<int32_t>(ku.z), idot, false);
            idot = __builtin_amdgcn_sudot4(true, qi[g][3], true, static_cast<int32_t>(ku.w), idot, false);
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
            for (int u = 0; u < 16; ++u) {
                o[g][u] = fmaf(pv, static_cast<float>(vb[u]), o[g][u]);
            }
            l_val[g] += pr;
            m_val[g] = m_new;
        }
    };

    if (use_window && split == 0) {
        for (int p0 = 0; p0 < 64; p0 += 8) {
            const size_t idx0 = static_cast<size_t>(p0 + sg) * 8 + l8;
            const size_t idx1 = idx0 + 32;
            uint4 ku0 = k_u4[idx0];
            uint4 ku1 = k_u4[idx1];
            float ks0 = __half2float(k_sc_h[p0 + sg]);
            float ks1 = __half2float(k_sc_h[p0 + 4 + sg]);
            uint4 vu0 = v_u4[idx0];
            uint4 vu1 = v_u4[idx1];
            float vs0 = __half2float(v_sc_h[p0 + sg]);
            float vs1 = __half2float(v_sc_h[p0 + 4 + sg]);
            process_tok(ku0, vu0, ks0, vs0);
            process_tok(ku1, vu1, ks1, vs1);
        }
    }

    int p = s_begin;
    // 2x unrolled 512B bursts (1 KB K + 1 KB V in flight per wave!)
    for (; p + 7 < s_end; p += 8) {
        const size_t idx0 = static_cast<size_t>(p + sg) * 8 + l8;
        const size_t idx1 = idx0 + 32;
        uint4 ku0 = k_u4[idx0];
        uint4 ku1 = k_u4[idx1];
        float ks0 = __half2float(k_sc_h[p + sg]);
        float ks1 = __half2float(k_sc_h[p + 4 + sg]);
        uint4 vu0 = v_u4[idx0];
        uint4 vu1 = v_u4[idx1];
        float vs0 = __half2float(v_sc_h[p + sg]);
        float vs1 = __half2float(v_sc_h[p + 4 + sg]);
        process_tok(ku0, vu0, ks0, vs0);
        process_tok(ku1, vu1, ks1, vs1);
    }
    for (; p + 3 < s_end; p += 4) {
        const size_t idx0 = static_cast<size_t>(p + sg) * 8 + l8;
        uint4 ku0 = k_u4[idx0];
        float ks0 = __half2float(k_sc_h[p + sg]);
        uint4 vu0 = v_u4[idx0];
        float vs0 = __half2float(v_sc_h[p + sg]);
        process_tok(ku0, vu0, ks0, vs0);
    }
    if (p + sg < s_end) {
        const size_t idx0 = static_cast<size_t>(p + sg) * 8 + l8;
        uint4 ku0 = k_u4[idx0];
        float ks0 = __half2float(k_sc_h[p + sg]);
        uint4 vu0 = v_u4[idx0];
        float vs0 = __half2float(v_sc_h[p + sg]);
        process_tok(ku0, vu0, ks0, vs0);
    }

    // Epilogue: merge the 4 subgroups (sg=0..3) ONCE per split!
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
            if (num_splits == 1) {
                float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
                hip_bfloat16* dst = attn_out + (static_cast<size_t>(t) * num_q_heads + qh) * 128 + (l8 << 4);
                #pragma unroll
                for (int u = 0; u < 16; ++u) dst[u] = f32_to_bf16(o[g][u] * inv_l);
            } else {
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
}

__global__ void nope_gqa_splitk_q8_kernel(const hip_bfloat16* __restrict__ qkv,
                                          int qkv_stride,
                                          const int8_t* __restrict__ k_cache_q8,
                                          const int8_t* __restrict__ v_cache_q8,
                                          const __half* __restrict__ k_scales,
                                          const __half* __restrict__ v_scales,
                                          hip_bfloat16* __restrict__ attn_out,
                                          float* __restrict__ splitk_ws,
                                          int num_splits,
                                          const int32_t* __restrict__ token_seq_ids,
                                          const int32_t* __restrict__ token_positions,
                                          const int32_t* __restrict__ state_slots,
                                          int T, int kv_stride,
                                          int num_q_heads, int num_kv_heads, int head_dim) {
    const int t_kvh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int t = t_kvh / num_kv_heads;
    const int kvh = t_kvh % num_kv_heads;
    if (t >= T) return;

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int q_sub = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (q_sub >= gqa_ratio) return;
    const int qh = kvh * gqa_ratio + q_sub;

    const int seq = token_seq_ids[t];
    const int pos = token_positions[t];
    const int kv_len = pos + 1;
    const int slot = state_slots[seq];

    const int chunk = (kv_len + num_splits - 1) / num_splits;
    const int s_begin = split * chunk;
    const int s_end = min(kv_len, s_begin + chunk);

    const float scale_log2 = rsqrtf(static_cast<float>(head_dim)) * kLog2E;
    const hip_bfloat16* q_ptr = qkv + static_cast<size_t>(t) * qkv_stride + qh * head_dim;

    uint2 qv = *reinterpret_cast<const uint2*>(q_ptr + lane * 4);
    float q0 = __uint_as_float((qv.x & 0xFFFFu) << 16) * scale_log2;
    float q1 = __uint_as_float(qv.x & 0xFFFF0000u) * scale_log2;
    float q2 = __uint_as_float((qv.y & 0xFFFFu) << 16) * scale_log2;
    float q3 = __uint_as_float(qv.y & 0xFFFF0000u) * scale_log2;

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const size_t sc_slot_base = (static_cast<size_t>(slot) * num_kv_heads + kvh) * kv_stride;
    const size_t slot_base = sc_slot_base * head_dim + lane * 4;

    int p = s_begin;
    for (; p + 3 < s_end; p += 4) {
        const size_t off0 = slot_base + static_cast<size_t>(p) * head_dim;
        const size_t off1 = off0 + head_dim;
        const size_t off2 = off1 + head_dim;
        const size_t off3 = off2 + head_dim;
        const size_t sc0 = sc_slot_base + static_cast<size_t>(p);

        uint32_t k0u = *reinterpret_cast<const uint32_t*>(k_cache_q8 + off0);
        uint32_t k1u = *reinterpret_cast<const uint32_t*>(k_cache_q8 + off1);
        uint32_t k2u = *reinterpret_cast<const uint32_t*>(k_cache_q8 + off2);
        uint32_t k3u = *reinterpret_cast<const uint32_t*>(k_cache_q8 + off3);
        float ks0 = __half2float(k_scales[sc0]);
        float ks1 = __half2float(k_scales[sc0 + 1]);
        float ks2 = __half2float(k_scales[sc0 + 2]);
        float ks3 = __half2float(k_scales[sc0 + 3]);

        uint32_t v0u = *reinterpret_cast<const uint32_t*>(v_cache_q8 + off0);
        uint32_t v1u = *reinterpret_cast<const uint32_t*>(v_cache_q8 + off1);
        uint32_t v2u = *reinterpret_cast<const uint32_t*>(v_cache_q8 + off2);
        uint32_t v3u = *reinterpret_cast<const uint32_t*>(v_cache_q8 + off3);
        float vs0 = __half2float(v_scales[sc0]);
        float vs1 = __half2float(v_scales[sc0 + 1]);
        float vs2 = __half2float(v_scales[sc0 + 2]);
        float vs3 = __half2float(v_scales[sc0 + 3]);

        const int8_t* k0b = reinterpret_cast<const int8_t*>(&k0u);
        const int8_t* k1b = reinterpret_cast<const int8_t*>(&k1u);
        const int8_t* k2b = reinterpret_cast<const int8_t*>(&k2u);
        const int8_t* k3b = reinterpret_cast<const int8_t*>(&k3u);

        float dot0 = fmaf(q0, static_cast<float>(k0b[0]),
                     fmaf(q1, static_cast<float>(k0b[1]),
                     fmaf(q2, static_cast<float>(k0b[2]), q3 * static_cast<float>(k0b[3])))) * ks0;
        float dot1 = fmaf(q0, static_cast<float>(k1b[0]),
                     fmaf(q1, static_cast<float>(k1b[1]),
                     fmaf(q2, static_cast<float>(k1b[2]), q3 * static_cast<float>(k1b[3])))) * ks1;
        float dot2 = fmaf(q0, static_cast<float>(k2b[0]),
                     fmaf(q1, static_cast<float>(k2b[1]),
                     fmaf(q2, static_cast<float>(k2b[2]), q3 * static_cast<float>(k2b[3])))) * ks2;
        float dot3 = fmaf(q0, static_cast<float>(k3b[0]),
                     fmaf(q1, static_cast<float>(k3b[1]),
                     fmaf(q2, static_cast<float>(k3b[2]), q3 * static_cast<float>(k3b[3])))) * ks3;

        float r0 = wave32_sum(dot0);
        float r1 = wave32_sum(dot1);
        float r2 = wave32_sum(dot2);
        float r3 = wave32_sum(dot3);

        float r_max = fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
        float m_new = m_val;
        if (m_val <= -1e29f) {
            m_new = r_max;
            l_val = 0.0f;
            o0 = 0.0f; o1 = 0.0f; o2 = 0.0f; o3 = 0.0f;
        } else if (r_max > m_val + 4.0f) {
            m_new = r_max;
            float alpha = exp2f(m_val - m_new);
            o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
            l_val *= alpha;
        }
        float pr0 = exp2f(r0 - m_new);
        float pr1 = exp2f(r1 - m_new);
        float pr2 = exp2f(r2 - m_new);
        float pr3 = exp2f(r3 - m_new);
        float pv0 = pr0 * vs0;
        float pv1 = pr1 * vs1;
        float pv2 = pr2 * vs2;
        float pv3 = pr3 * vs3;

        const int8_t* v0b = reinterpret_cast<const int8_t*>(&v0u);
        const int8_t* v1b = reinterpret_cast<const int8_t*>(&v1u);
        const int8_t* v2b = reinterpret_cast<const int8_t*>(&v2u);
        const int8_t* v3b = reinterpret_cast<const int8_t*>(&v3u);

        o0 = fmaf(pv3, static_cast<float>(v3b[0]), fmaf(pv2, static_cast<float>(v2b[0]),
             fmaf(pv1, static_cast<float>(v1b[0]), fmaf(pv0, static_cast<float>(v0b[0]), o0))));
        o1 = fmaf(pv3, static_cast<float>(v3b[1]), fmaf(pv2, static_cast<float>(v2b[1]),
             fmaf(pv1, static_cast<float>(v1b[1]), fmaf(pv0, static_cast<float>(v0b[1]), o1))));
        o2 = fmaf(pv3, static_cast<float>(v3b[2]), fmaf(pv2, static_cast<float>(v2b[2]),
             fmaf(pv1, static_cast<float>(v1b[2]), fmaf(pv0, static_cast<float>(v0b[2]), o2))));
        o3 = fmaf(pv3, static_cast<float>(v3b[3]), fmaf(pv2, static_cast<float>(v2b[3]),
             fmaf(pv1, static_cast<float>(v1b[3]), fmaf(pv0, static_cast<float>(v0b[3]), o3))));
        l_val += (pr0 + pr1) + (pr2 + pr3);
        m_val = m_new;
    }
    for (; p < s_end; ++p) {
        const size_t off0 = slot_base + static_cast<size_t>(p) * head_dim;
        const size_t sc0 = sc_slot_base + static_cast<size_t>(p);
        uint32_t k0u = *reinterpret_cast<const uint32_t*>(k_cache_q8 + off0);
        uint32_t v0u = *reinterpret_cast<const uint32_t*>(v_cache_q8 + off0);
        const int8_t* k0b = reinterpret_cast<const int8_t*>(&k0u);
        const int8_t* v0b = reinterpret_cast<const int8_t*>(&v0u);
        float dot0 = fmaf(q0, static_cast<float>(k0b[0]),
                     fmaf(q1, static_cast<float>(k0b[1]),
                     fmaf(q2, static_cast<float>(k0b[2]), q3 * static_cast<float>(k0b[3])))) * __half2float(k_scales[sc0]);
        float r0 = wave32_sum(dot0);
        float m_new = fmaxf(m_val, r0);
        float alpha = (l_val > 0.0f) ? exp2f(m_val - m_new) : 0.0f;
        float pr0 = exp2f(r0 - m_new);
        float pv0 = pr0 * __half2float(v_scales[sc0]);
        o0 = fmaf(pv0, static_cast<float>(v0b[0]), o0 * alpha);
        o1 = fmaf(pv0, static_cast<float>(v0b[1]), o1 * alpha);
        o2 = fmaf(pv0, static_cast<float>(v0b[2]), o2 * alpha);
        o3 = fmaf(pv0, static_cast<float>(v0b[3]), o3 * alpha);
        l_val = l_val * alpha + pr0;
        m_val = m_new;
    }

    if (num_splits == 1) {
        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        uint2 out_u;
        hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&out_u);
        ob[0] = f32_to_bf16(o0 * inv_l);
        ob[1] = f32_to_bf16(o1 * inv_l);
        ob[2] = f32_to_bf16(o2 * inv_l);
        ob[3] = f32_to_bf16(o3 * inv_l);
        hip_bfloat16* dst = attn_out + (static_cast<size_t>(t) * num_q_heads + qh) * head_dim;
        *reinterpret_cast<uint2*>(dst + lane * 4) = out_u;
    } else {
        const size_t ws_stride = static_cast<size_t>(head_dim + 2);
        float* ws = splitk_ws + ((static_cast<size_t>(t) * num_q_heads + qh) * num_splits + split) * ws_stride;
        if (lane == 0) {
            ws[0] = m_val;
            ws[1] = l_val;
        }
        float* wo = ws + 2 + lane * 4;
        wo[0] = o0; wo[1] = o1; wo[2] = o2; wo[3] = o3;
    }
}

__global__ void nope_gqa_splitk_q8_reduce_kernel(const float* __restrict__ splitk_ws,
                                                 hip_bfloat16* __restrict__ attn_out,
                                                 int T, int num_q_heads, int head_dim, int num_splits) {
    const int t_qh = static_cast<int>(blockIdx.x);
    const int t = t_qh / num_q_heads;
    const int qh = t_qh % num_q_heads;
    if (t >= T) return;
    const int lane = static_cast<int>(threadIdx.x);

    const size_t ws_stride = static_cast<size_t>(head_dim + 2);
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
            const float* wo = ws + 2 + lane * 4;
            o0 = fmaf(w, wo[0], o0);
            o1 = fmaf(w, wo[1], o1);
            o2 = fmaf(w, wo[2], o2);
            o3 = fmaf(w, wo[3], o3);
        }
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    uint2 out_u;
    hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&out_u);
    ob[0] = f32_to_bf16(o0 * inv_l);
    ob[1] = f32_to_bf16(o1 * inv_l);
    ob[2] = f32_to_bf16(o2 * inv_l);
    ob[3] = f32_to_bf16(o3 * inv_l);
    hip_bfloat16* dst = attn_out + (static_cast<size_t>(t) * num_q_heads + qh) * head_dim;
    *reinterpret_cast<uint2*>(dst + lane * 4) = out_u;
}

// Shared-KV Split-K FlashDecoding for multi-token speculative verification (num_seqs == 1, M = 2..16):
// Reads 64K-256K Q8 K/V cache ONCE and shares every loaded row across all M query tokens!
// Cuts loop_draft Verify attention DRAM traffic by M_count (5x-8x at 256K)!
template <int M_MAX>
__global__ void __launch_bounds__(96) nope_gqa_splitk_q8_shared_m_kernel(
    const hip_bfloat16* __restrict__ qkv,
    int qkv_stride,
    const int8_t* __restrict__ k_cache_q8,
    const int8_t* __restrict__ v_cache_q8,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    float* __restrict__ splitk_ws,
    int num_splits,
    const int32_t* __restrict__ token_positions,
    const int32_t* __restrict__ state_slots,
    int m_offset, int m_count,
    int kv_stride, int num_q_heads, int num_kv_heads, int head_dim) {

    const int kvh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    if (kvh >= num_kv_heads) return;

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int q_sub = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (q_sub >= gqa_ratio) return;
    const int qh = kvh * gqa_ratio + q_sub;
    const int slot = state_slots[0];

    const float scale_log2 = rsqrtf(static_cast<float>(head_dim)) * kLog2E;

    float q0[M_MAX], q1[M_MAX], q2[M_MAX], q3[M_MAX];
    float o0[M_MAX], o1[M_MAX], o2[M_MAX], o3[M_MAX];
    float m_val[M_MAX], l_val[M_MAX];
    int qpos[M_MAX];
    int min_pos = 0x7fffffff;
    int max_pos = -1;

    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < m_count) {
            int t = m_offset + m;
            int pos = token_positions[t];
            qpos[m] = pos;
            min_pos = min(min_pos, pos);
            max_pos = max(max_pos, pos);
            const hip_bfloat16* q_ptr = qkv + static_cast<size_t>(t) * qkv_stride + qh * head_dim;
            uint2 qv = *reinterpret_cast<const uint2*>(q_ptr + lane * 4);
            q0[m] = __uint_as_float((qv.x & 0xFFFFu) << 16) * scale_log2;
            q1[m] = __uint_as_float(qv.x & 0xFFFF0000u) * scale_log2;
            q2[m] = __uint_as_float((qv.y & 0xFFFFu) << 16) * scale_log2;
            q3[m] = __uint_as_float(qv.y & 0xFFFF0000u) * scale_log2;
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

    const size_t sc_slot_base = (static_cast<size_t>(slot) * num_kv_heads + kvh) * kv_stride;
    const size_t slot_base = sc_slot_base * head_dim + lane * 4;

    int p = s_begin;
    for (; p + 3 < fast_end; p += 4) {
        const size_t off0 = slot_base + static_cast<size_t>(p) * head_dim;
        const size_t off1 = off0 + head_dim;
        const size_t off2 = off1 + head_dim;
        const size_t off3 = off2 + head_dim;
        const size_t sc0 = sc_slot_base + static_cast<size_t>(p);

        uint32_t k0u = *reinterpret_cast<const uint32_t*>(k_cache_q8 + off0);
        uint32_t k1u = *reinterpret_cast<const uint32_t*>(k_cache_q8 + off1);
        uint32_t k2u = *reinterpret_cast<const uint32_t*>(k_cache_q8 + off2);
        uint32_t k3u = *reinterpret_cast<const uint32_t*>(k_cache_q8 + off3);
        float ks0 = __half2float(k_scales[sc0]);
        float ks1 = __half2float(k_scales[sc0 + 1]);
        float ks2 = __half2float(k_scales[sc0 + 2]);
        float ks3 = __half2float(k_scales[sc0 + 3]);

        uint32_t v0u = *reinterpret_cast<const uint32_t*>(v_cache_q8 + off0);
        uint32_t v1u = *reinterpret_cast<const uint32_t*>(v_cache_q8 + off1);
        uint32_t v2u = *reinterpret_cast<const uint32_t*>(v_cache_q8 + off2);
        uint32_t v3u = *reinterpret_cast<const uint32_t*>(v_cache_q8 + off3);
        float vs0 = __half2float(v_scales[sc0]);
        float vs1 = __half2float(v_scales[sc0 + 1]);
        float vs2 = __half2float(v_scales[sc0 + 2]);
        float vs3 = __half2float(v_scales[sc0 + 3]);

        const int8_t* k0b = reinterpret_cast<const int8_t*>(&k0u);
        const int8_t* k1b = reinterpret_cast<const int8_t*>(&k1u);
        const int8_t* k2b = reinterpret_cast<const int8_t*>(&k2u);
        const int8_t* k3b = reinterpret_cast<const int8_t*>(&k3u);
        const int8_t* v0b = reinterpret_cast<const int8_t*>(&v0u);
        const int8_t* v1b = reinterpret_cast<const int8_t*>(&v1u);
        const int8_t* v2b = reinterpret_cast<const int8_t*>(&v2u);
        const int8_t* v3b = reinterpret_cast<const int8_t*>(&v3u);

        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m >= m_count) break;
            float dot0 = fmaf(q0[m], static_cast<float>(k0b[0]),
                         fmaf(q1[m], static_cast<float>(k0b[1]),
                         fmaf(q2[m], static_cast<float>(k0b[2]), q3[m] * static_cast<float>(k0b[3])))) * ks0;
            float dot1 = fmaf(q0[m], static_cast<float>(k1b[0]),
                         fmaf(q1[m], static_cast<float>(k1b[1]),
                         fmaf(q2[m], static_cast<float>(k1b[2]), q3[m] * static_cast<float>(k1b[3])))) * ks1;
            float dot2 = fmaf(q0[m], static_cast<float>(k2b[0]),
                         fmaf(q1[m], static_cast<float>(k2b[1]),
                         fmaf(q2[m], static_cast<float>(k2b[2]), q3[m] * static_cast<float>(k2b[3])))) * ks2;
            float dot3 = fmaf(q0[m], static_cast<float>(k3b[0]),
                         fmaf(q1[m], static_cast<float>(k3b[1]),
                         fmaf(q2[m], static_cast<float>(k3b[2]), q3[m] * static_cast<float>(k3b[3])))) * ks3;

            float r0 = wave32_sum(dot0);
            float r1 = wave32_sum(dot1);
            float r2 = wave32_sum(dot2);
            float r3 = wave32_sum(dot3);

            float r_max = fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
            float m_new = m_val[m];
            if (m_val[m] <= -1e29f) {
                m_new = r_max;
                l_val[m] = 0.0f;
                o0[m] = o1[m] = o2[m] = o3[m] = 0.0f;
            } else if (r_max > m_val[m] + 4.0f) {
                m_new = r_max;
                float alpha = exp2f(m_val[m] - m_new);
                o0[m] *= alpha; o1[m] *= alpha; o2[m] *= alpha; o3[m] *= alpha;
                l_val[m] *= alpha;
            }
            float pr0 = exp2f(r0 - m_new);
            float pr1 = exp2f(r1 - m_new);
            float pr2 = exp2f(r2 - m_new);
            float pr3 = exp2f(r3 - m_new);
            float pv0 = pr0 * vs0;
            float pv1 = pr1 * vs1;
            float pv2 = pr2 * vs2;
            float pv3 = pr3 * vs3;

            o0[m] = fmaf(pv3, static_cast<float>(v3b[0]), fmaf(pv2, static_cast<float>(v2b[0]),
                    fmaf(pv1, static_cast<float>(v1b[0]), fmaf(pv0, static_cast<float>(v0b[0]), o0[m]))));
            o1[m] = fmaf(pv3, static_cast<float>(v3b[1]), fmaf(pv2, static_cast<float>(v2b[1]),
                    fmaf(pv1, static_cast<float>(v1b[1]), fmaf(pv0, static_cast<float>(v0b[1]), o1[m]))));
            o2[m] = fmaf(pv3, static_cast<float>(v3b[2]), fmaf(pv2, static_cast<float>(v2b[2]),
                    fmaf(pv1, static_cast<float>(v1b[2]), fmaf(pv0, static_cast<float>(v0b[2]), o2[m]))));
            o3[m] = fmaf(pv3, static_cast<float>(v3b[3]), fmaf(pv2, static_cast<float>(v2b[3]),
                    fmaf(pv1, static_cast<float>(v1b[3]), fmaf(pv0, static_cast<float>(v0b[3]), o3[m]))));
            l_val[m] += (pr0 + pr1) + (pr2 + pr3);
            m_val[m] = m_new;
        }
    }

    for (; p < s_end; ++p) {
        const size_t off0 = slot_base + static_cast<size_t>(p) * head_dim;
        const size_t sc0 = sc_slot_base + static_cast<size_t>(p);
        uint32_t k0u = *reinterpret_cast<const uint32_t*>(k_cache_q8 + off0);
        uint32_t v0u = *reinterpret_cast<const uint32_t*>(v_cache_q8 + off0);
        float ks0 = __half2float(k_scales[sc0]);
        float vs0 = __half2float(v_scales[sc0]);
        const int8_t* k0b = reinterpret_cast<const int8_t*>(&k0u);
        const int8_t* v0b = reinterpret_cast<const int8_t*>(&v0u);

        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m >= m_count) break;
            if (p <= qpos[m]) {
                float dot0 = fmaf(q0[m], static_cast<float>(k0b[0]),
                             fmaf(q1[m], static_cast<float>(k0b[1]),
                             fmaf(q2[m], static_cast<float>(k0b[2]), q3[m] * static_cast<float>(k0b[3])))) * ks0;
                float r0 = wave32_sum(dot0);
                float m_new = fmaxf(m_val[m], r0);
                float alpha = (l_val[m] > 0.0f) ? exp2f(m_val[m] - m_new) : 0.0f;
                float pr0 = exp2f(r0 - m_new);
                float pv0 = pr0 * vs0;
                o0[m] = fmaf(pv0, static_cast<float>(v0b[0]), o0[m] * alpha);
                o1[m] = fmaf(pv0, static_cast<float>(v0b[1]), o1[m] * alpha);
                o2[m] = fmaf(pv0, static_cast<float>(v0b[2]), o2[m] * alpha);
                o3[m] = fmaf(pv0, static_cast<float>(v0b[3]), o3[m] * alpha);
                l_val[m] = l_val[m] * alpha + pr0;
                m_val[m] = m_new;
            }
        }
    }

    const size_t ws_stride = static_cast<size_t>(head_dim + 2);
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m >= m_count) break;
        int t = m_offset + m;
        float* ws = splitk_ws + ((static_cast<size_t>(t) * num_q_heads + qh) * num_splits + split) * ws_stride;
        if (lane == 0) {
            ws[0] = m_val[m];
            ws[1] = l_val[m];
        }
        float* wo = ws + 2 + lane * 4;
        wo[0] = o0[m]; wo[1] = o1[m]; wo[2] = o2[m]; wo[3] = o3[m];
    }
}

// Zero-s_p Transposed Wave32 FA2 Q8 Prefill (3:1 GQA, head_dim=128, 24.5 KB LDS -> 2 blocks/CU!):
// - Computes S^T = K @ Q^T via iu8 WMMA so each lane l16 owns ONE fixed Q row (hi=0: even K, hi=1: odd K).
// - Softmax needs ONLY 1 __shfl_xor(..., 16) per row (4x fewer shuffles!) and 1 scalar m/l/qsc per lane!
// - Exchanges BF16 P even/odd between hi=0 and hi=1 in registers via 4x __shfl_xor(..., 16) -> ZERO s_p (24 KB LDS eliminated)!
// - Total LDS = 24.5 KB (<= 32 KB) -> unlocks 2 blocks/CU occupancy + 8 KB contiguous HND K/V bursts!
__global__ void __launch_bounds__(384, 2) nope_gqa_prefill_fa2_q8_kernel(
    const hip_bfloat16* __restrict__ qkv,
    int qkv_stride,
    const int8_t* __restrict__ k_cache_q8,
    const int8_t* __restrict__ v_cache_q8,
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
    const int qt = seq_num_qt - 1 - bx; // Reverse causal scheduling (heaviest tiles first!)
    const int q_local0 = qt * BQ;
    const int q_count = min(BQ, q_len - q_local0);

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int q_sub = wid % 3;
    const int qt_w  = wid / 3; // 0..3 -> 16 Q rows each (64 total)
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int qh = kvh * 3 + q_sub;
    const int slot = state_slots[seq];

    const float q_scale_log2 = rsqrtf(static_cast<float>(HD)) * kLog2E;

    __shared__ __align__(16) int8_t       s_k[BC][HD];   //  8 KB (raw int8, XOR-swizzled 16B)
    __shared__ __align__(16) hip_bfloat16 s_vT[HD][BC];  // 16 KB (dequant bf16, XOR-swizzled)
    __shared__ float s_ksc[BC];                          // 256 B
    __shared__ int   s_qpos[BQ];                         // 256 B -> 24.5 KB total (2 blocks/CU!)

    if (tid < BQ) {
        s_qpos[tid] = (tid < q_count) ? token_positions[bos + q_local0 + tid] : -1;
    }

    // Step 0 (ONCE per block): quantize Q[my_qr, 0..127] -> i8x16 q_frag[8] + scalar my_qsc
    const int my_qr = qt_w * 16 + l16;
    const hip_bfloat16* my_q_ptr = (my_qr < q_count)
        ? (qkv + static_cast<size_t>(bos + q_local0 + my_qr) * qkv_stride + qh * HD)
        : nullptr;

    i8x16 q_frag[8];
    float my_qsc = 0.0f;
    if (my_q_ptr) {
        float amax = 0.0f;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const uint4 q0 = *reinterpret_cast<const uint4*>(my_q_ptr + kt * 16);
            const uint4 q1 = *reinterpret_cast<const uint4*>(my_q_ptr + kt * 16 + 8);
            const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float a = fabsf(__uint_as_float((w[u] & 0xFFFFu) << 16));
                float b = fabsf(__uint_as_float(w[u] & 0xFFFF0000u));
                amax = fmaxf(amax, fmaxf(a, b));
            }
        }
        float q_sc  = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float q_inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        my_qsc = q_sc * q_scale_log2;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const uint4 q0 = *reinterpret_cast<const uint4*>(my_q_ptr + kt * 16);
            const uint4 q1 = *reinterpret_cast<const uint4*>(my_q_ptr + kt * 16 + 8);
            const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            signed char tmp[16];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                tmp[2 * u]     = quant_i8(__uint_as_float((w[u] & 0xFFFFu) << 16), q_inv);
                tmp[2 * u + 1] = quant_i8(__uint_as_float(w[u] & 0xFFFF0000u), q_inv);
            }
            q_frag[kt] = *reinterpret_cast<const i8x16*>(tmp);
        }
    } else {
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) q_frag[kt] = i8x16{0};
    }
    __syncthreads();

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
    const size_t slot_base = sc_slot_base * HD;

    for (int kv0 = 0; kv0 <= max_pos; kv0 += BC) {
        const int tile_len = min(BC, max_pos + 1 - kv0);
        const bool full_causal = (kv0 + BC - 1 <= min_pos);

        // 1a) Direct 8 KB CONTIGUOUS 16B int8 K loads (HND layout!) -> XOR-swizzled s_k
        for (int idx = tid; idx < 512; idx += NTHR) {
            int row = idx >> 3;
            int c_blk = idx & 7;
            int sw_col = (c_blk ^ (row & 7)) << 4;
            if (row < tile_len) {
                size_t g_off = slot_base + static_cast<size_t>(kv0 + row) * HD + (c_blk << 4);
                *reinterpret_cast<uint4*>(&s_k[row][sw_col]) =
                    *reinterpret_cast<const uint4*>(k_cache_q8 + g_off);
            } else {
                *reinterpret_cast<uint4*>(&s_k[row][sw_col]) = uint4{0, 0, 0, 0};
            }
        }

        // 1b) All-384-thread 8 KB CONTIGUOUS 2-row Q8 V loads (HND layout!) -> XOR-swizzled bf16 s_vT
        for (int idx = tid; idx < 512; idx += NTHR) {
            int rpair = idx >> 4;
            int col8 = (idx & 15) << 3;
            int row0 = rpair << 1;
            int c8 = row0 >> 3;
            int in8 = row0 & 7;
            uint2 vu0 = uint2{0, 0};
            uint2 vu1 = uint2{0, 0};
            float vs0 = 0.0f, vs1 = 0.0f;
            if (row0 < tile_len) {
                size_t g0 = slot_base + static_cast<size_t>(kv0 + row0) * HD + col8;
                vs0 = __half2float(v_scales[sc_slot_base + static_cast<size_t>(kv0 + row0)]);
                vu0 = *reinterpret_cast<const uint2*>(v_cache_q8 + g0);
            }
            if (row0 + 1 < tile_len) {
                size_t g1 = slot_base + static_cast<size_t>(kv0 + row0 + 1) * HD + col8;
                vs1 = __half2float(v_scales[sc_slot_base + static_cast<size_t>(kv0 + row0 + 1)]);
                vu1 = *reinterpret_cast<const uint2*>(v_cache_q8 + g1);
            }
            const int8_t* vb0 = reinterpret_cast<const int8_t*>(&vu0);
            const int8_t* vb1 = reinterpret_cast<const int8_t*>(&vu1);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int d = col8 + u;
                int sw_col = ((c8 ^ (d & 7)) << 3) | in8;
                *reinterpret_cast<uint32_t*>(&s_vT[d][sw_col]) =
                    f32x2_to_bf16x2_fast(static_cast<float>(vb0[u]) * vs0,
                                         static_cast<float>(vb1[u]) * vs1);
            }
        }

        if (tid < BC) {
            s_ksc[tid] = (tid < tile_len)
                ? __half2float(k_scales[sc_slot_base + static_cast<size_t>(kv0 + tid)])
                : 0.0f;
        }
        __syncthreads();

        // 2) S^T = K @ Q^T: 32 iu8 WMMAs per wave -> lane l16 holds Q-row my_qr, i*2+hi holds K-col!
        i32x8 s_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8 s_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8 s_acc2 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8 s_acc3 = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            int sw_col = (kt ^ (l16 & 7)) << 4;
            i8x16 a0 = *reinterpret_cast<const i8x16*>(&s_k[0  + l16][sw_col]);
            i8x16 a1 = *reinterpret_cast<const i8x16*>(&s_k[16 + l16][sw_col]);
            s_acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, q_frag[kt], s_acc0, false);
            s_acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, q_frag[kt], s_acc1, false);
            i8x16 a2 = *reinterpret_cast<const i8x16*>(&s_k[32 + l16][sw_col]);
            i8x16 a3 = *reinterpret_cast<const i8x16*>(&s_k[48 + l16][sw_col]);
            s_acc2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a2, true, q_frag[kt], s_acc2, false);
            s_acc3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a3, true, q_frag[kt], s_acc3, false);
            __builtin_amdgcn_sched_barrier(0);
        }

        // 3) Online Softmax (ONLY 1 __shfl_xor(..., 16)!) + immediately pack P into 16 VGPRs (kills 32-VGPR s_acc!)
        //    Index s_ksc via single base ptr `ksc_p = s_ksc + hi` + compile-time immediate offsets (saves 31 VGPRs!)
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

        // Pack 32 FP32 scores -> 16 uint32_t (bf16x2) in registers, freeing all 32 score VGPRs before P @ V!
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

        // 4) Register-Only P Assembly (4x __shfl_xor(..., 16), ZERO s_p LDS!) + P @ V WMMA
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

    float ls = my_l + __shfl_xor(my_l, 16, 32);
    float my_inv_l = (ls > 0.0f) ? (1.0f / ls) : 0.0f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int row = qt_w * 16 + i * 2 + hi;
        float inv_l = __shfl(my_inv_l, i * 2 + hi, 16);
        if (row < q_count) {
            int tok = bos + q_local0 + row;
            hip_bfloat16* dst = attn_out + (static_cast<size_t>(tok) * num_q_heads + qh) * HD;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) dst[dt * 16 + l16] = f32_to_bf16(o_acc[dt][i] * inv_l);
        }
    }
}

} // namespace

// -----------------------------------------------------------------------------
// Host launchers
// -----------------------------------------------------------------------------

void launch_quantize_bf16_to_q8_64(const hip_bfloat16* src,
                                   int8_t* dst_q,
                                   float* dst_scales,
                                   int N, int K,
                                   hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    dim3 grid(N, K / 64);
    hipLaunchKernelGGL(quantize_bf16_to_q8_64_kernel, grid, dim3(32), 0, stream,
                       src, dst_q, dst_scales, N, K);
}

void launch_dequant_q8_64_to_bf16(const int8_t* src_q,
                                  const float* src_scales,
                                  hip_bfloat16* dst_bf16,
                                  int N, int K,
                                  hipStream_t stream) {
    size_t total_u4 = (static_cast<size_t>(N) * K) >> 4;
    if (total_u4 == 0) return;
    int threads = 256;
    int blocks = static_cast<int>((total_u4 + threads - 1) / threads);
    hipLaunchKernelGGL(dequant_q8_64_to_bf16_kernel, dim3(blocks), dim3(threads), 0, stream,
                       src_q, src_scales, dst_bf16, total_u4);
}

void launch_q8_gemv_wave32(const hip_bfloat16* x,
                           const int8_t* w_q,
                           const float* w_scales,
                           hip_bfloat16* y,
                           const hip_bfloat16* bias,
                           int N, int K,
                           float alpha, float beta,
                           hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    dim3 grid((N + 3) / 4);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(q8_gemv_wave32_kernel<false>),
                       grid, dim3(128), 0, stream,
                       x, w_q, w_scales, static_cast<void*>(y), bias, N, K, alpha, beta);
}

void launch_q8_gemv_gated_wave32(const hip_bfloat16* x,
                                 const int8_t* w_q,
                                 const float* w_scales,
                                 const float* cond_table,
                                 const int32_t* token_rows,
                                 int table_stride,
                                 int gate_offset,
                                 hip_bfloat16* y,
                                 int N, int K,
                                 hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    dim3 grid((N + 3) / 4);
    hipLaunchKernelGGL(q8_gemv_gated_wave32_kernel,
                       grid, dim3(128), 0, stream,
                       x, w_q, w_scales, cond_table, token_rows, table_stride, gate_offset, y, N, K);
}

void launch_q8_to_f32_gemv_wave32(const hip_bfloat16* x,
                                  const int8_t* w_q,
                                  const float* w_scales,
                                  float* y_f32,
                                  int N, int K,
                                  hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    dim3 grid((N + 3) / 4);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(q8_gemv_wave32_kernel<true>),
                       grid, dim3(128), 0, stream,
                       x, w_q, w_scales, static_cast<void*>(y_f32), nullptr, N, K, 1.0f, 0.0f);
}

void launch_q8_wmma_wave32(const hip_bfloat16* x,
                           const int8_t* w_q,
                           const float* w_scales,
                           hip_bfloat16* y,
                           const hip_bfloat16* bias,
                           int M, int N, int K,
                           float alpha, float beta,
                           hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    if (M <= 16 && (K % 256) == 0) {
        if (N >= 65536) {
            dim3 grid((N + 31) / 32, (M + 15) / 16);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(q8_wmma_256t_bk256_bm16_kernel<false, 2>),
                               grid, dim3(256), 0, stream,
                               x, w_q, w_scales, static_cast<void*>(y), bias, M, N, K, alpha, beta);
        } else {
            dim3 grid((N + 15) / 16, (M + 15) / 16);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(q8_wmma_256t_bk256_bm16_kernel<false, 1>),
                               grid, dim3(256), 0, stream,
                               x, w_q, w_scales, static_cast<void*>(y), bias, M, N, K, alpha, beta);
        }
        return;
    }
    if (M > 16 && (K % 256) == 0 && (K >= 12288 || (N >= 12288 && N < 65536))) {
        dim3 grid((N + 15) / 16, (M + 31) / 32);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q8_wmma_256t_bk256_bm32_ks8_kernel<false>),
                           grid, dim3(256), 0, stream,
                           x, w_q, w_scales, static_cast<void*>(y), bias, M, N, K, alpha, beta);
        return;
    }
    dim3 block(128);
    if (M <= 16) {
        dim3 grid((N + 15) / 16, (M + 15) / 16);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q8_wmma_wave32_kernel<false, 16, 1>),
                           grid, block, 0, stream,
                           x, w_q, w_scales, static_cast<void*>(y), bias, M, N, K, alpha, beta);
    } else if (N >= 65536) {
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q8_wmma_wave32_kernel<false, 32, 2>),
                           grid, block, 0, stream,
                           x, w_q, w_scales, static_cast<void*>(y), bias, M, N, K, alpha, beta);
    } else {
        dim3 grid((N + 15) / 16, (M + 31) / 32);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q8_wmma_wave32_kernel<false, 32, 1>),
                           grid, block, 0, stream,
                           x, w_q, w_scales, static_cast<void*>(y), bias, M, N, K, alpha, beta);
    }
}

void launch_q8_to_f32_wmma_wave32(const hip_bfloat16* x,
                                  const int8_t* w_q,
                                  const float* w_scales,
                                  float* y_f32,
                                  int M, int N, int K,
                                  hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    if (M <= 16 && (K % 256) == 0) {
        if (N >= 65536) {
            dim3 grid((N + 31) / 32, (M + 15) / 16);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(q8_wmma_256t_bk256_bm16_kernel<true, 2>),
                               grid, dim3(256), 0, stream,
                               x, w_q, w_scales, static_cast<void*>(y_f32), nullptr, M, N, K, 1.0f, 0.0f);
        } else {
            dim3 grid((N + 15) / 16, (M + 15) / 16);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(q8_wmma_256t_bk256_bm16_kernel<true, 1>),
                               grid, dim3(256), 0, stream,
                               x, w_q, w_scales, static_cast<void*>(y_f32), nullptr, M, N, K, 1.0f, 0.0f);
        }
        return;
    }
    if (M > 16 && (K % 256) == 0 && (K >= 12288 || (N >= 12288 && N < 65536))) {
        dim3 grid((N + 15) / 16, (M + 31) / 32);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q8_wmma_256t_bk256_bm32_ks8_kernel<true>),
                           grid, dim3(256), 0, stream,
                           x, w_q, w_scales, static_cast<void*>(y_f32), nullptr, M, N, K, 1.0f, 0.0f);
        return;
    }
    dim3 block(128);
    if (M <= 16) {
        dim3 grid((N + 15) / 16, (M + 15) / 16);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q8_wmma_wave32_kernel<true, 16, 1>),
                           grid, block, 0, stream,
                           x, w_q, w_scales, static_cast<void*>(y_f32), nullptr, M, N, K, 1.0f, 0.0f);
    } else if (N >= 65536) {
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q8_wmma_wave32_kernel<true, 32, 2>),
                           grid, block, 0, stream,
                           x, w_q, w_scales, static_cast<void*>(y_f32), nullptr, M, N, K, 1.0f, 0.0f);
    } else {
        dim3 grid((N + 15) / 16, (M + 31) / 32);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(q8_wmma_wave32_kernel<true, 32, 1>),
                           grid, block, 0, stream,
                           x, w_q, w_scales, static_cast<void*>(y_f32), nullptr, M, N, K, 1.0f, 0.0f);
    }
}

void launch_kv_cache_write_q8(const hip_bfloat16* qkv,
                              int qkv_stride,
                              int q_dim, int kv_dim,
                              int8_t* k_cache_q8,
                              int8_t* v_cache_q8,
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
    hipLaunchKernelGGL(kv_cache_write_q8_kernel, dim3(T, num_kv_heads), dim3(32), 0, stream,
                       qkv, qkv_stride, q_dim, kv_dim,
                       k_cache_q8, v_cache_q8,
                       reinterpret_cast<__half*>(k_scales_f16),
                       reinterpret_cast<__half*>(v_scales_f16),
                       stash,
                       token_seq_ids, token_positions, state_slots, loop_counts,
                       T, kv_stride, num_kv_heads, head_dim, loop);
}

void launch_nope_gqa_attention_q8(const hip_bfloat16* qkv,
                                  int qkv_stride,
                                  const int8_t* k_cache_q8,
                                  const int8_t* v_cache_q8,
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
        hipLaunchKernelGGL(nope_gqa_prefill_fa2_q8_kernel, grid, block, 0, stream,
                           qkv, qkv_stride, k_cache_q8, v_cache_q8, k_sc, v_sc, attn_out,
                           token_positions, seq_starts, state_slots,
                           num_seqs, kv_stride, num_q_heads, num_kv_heads);
        return;
    }

    // Shared-KV Split-K FlashDecoding for single-sequence multi-token Verify (M=2..16, e.g. loop_draft!)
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
            hipLaunchKernelGGL(HIP_KERNEL_NAME(nope_gqa_splitk_q8_shared_m_kernel<4>),
                               grid, block, 0, stream,
                               qkv, qkv_stride, k_cache_q8, v_cache_q8, k_sc, v_sc,
                               splitk_workspace, num_splits, token_positions, state_slots,
                               0, T, kv_stride, num_q_heads, num_kv_heads, head_dim);
        } else {
            for (int m_off = 0; m_off < T; m_off += 8) {
                int mc = std::min(8, T - m_off);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(nope_gqa_splitk_q8_shared_m_kernel<8>),
                                   grid, block, 0, stream,
                                   qkv, qkv_stride, k_cache_q8, v_cache_q8, k_sc, v_sc,
                                   splitk_workspace, num_splits, token_positions, state_slots,
                                   m_off, mc, kv_stride, num_q_heads, num_kv_heads, head_dim);
            }
        }
        hipLaunchKernelGGL(nope_gqa_splitk_q8_reduce_kernel,
                           dim3(T * num_q_heads), dim3(kWaveSize), 0, stream,
                           splitk_workspace, attn_out, T, num_q_heads, head_dim, num_splits);
        return;
    }

    // Dynamic CU-aligned Split-K FlashDecoding (multiples of 5 for 40 CU / 8 kv_heads = 5!)
    int num_splits = 1;
    if (splitk_workspace != nullptr) {
        if (draft_kv_window > 0 && max_splits >= 20) {
            num_splits = 20;
        } else if (T <= 4 && kv_stride >= 131072 && max_splits >= 120) {
            num_splits = 120;
        } else if (T <= 4 && kv_stride >= 65536 && max_splits >= 80) {
            num_splits = 80;
        } else if (T <= 4 && kv_stride >= 16384 && max_splits >= 40) {
            num_splits = 40;
        } else if (T <= 8 && max_splits >= 20) {
            num_splits = 20;
        } else if (T <= 16 && max_splits >= 10) {
            num_splits = 10;
        }
    }

    const int gqa_ratio = num_q_heads / num_kv_heads;
    if (head_dim == 128 && gqa_ratio == 3) {
        // 1-Wave32 GQA-3 HND 512B uint4 burst + hardware sdot4 Decode (~200 GB/s!)
        dim3 grid(T * num_kv_heads, num_splits);
        hipLaunchKernelGGL(nope_gqa_splitk_q8_hnd_1w_kernel, grid, dim3(kWaveSize), 0, stream,
                           qkv, qkv_stride, k_cache_q8, v_cache_q8, k_sc, v_sc,
                           attn_out, splitk_workspace, num_splits,
                           token_seq_ids, token_positions, state_slots,
                           T, kv_stride, num_q_heads, num_kv_heads, draft_kv_window);
    } else {
        dim3 block(gqa_ratio * kWaveSize);
        dim3 grid(T * num_kv_heads, num_splits);
        hipLaunchKernelGGL(nope_gqa_splitk_q8_kernel, grid, block, 0, stream,
                           qkv, qkv_stride, k_cache_q8, v_cache_q8, k_sc, v_sc,
                           attn_out, splitk_workspace, num_splits,
                           token_seq_ids, token_positions, state_slots,
                           T, kv_stride, num_q_heads, num_kv_heads, head_dim);
    }

    if (num_splits > 1) {
        hipLaunchKernelGGL(nope_gqa_splitk_q8_reduce_kernel,
                           dim3(T * num_q_heads), dim3(kWaveSize), 0, stream,
                           splitk_workspace, attn_out, T, num_q_heads, head_dim, num_splits);
    }
}

} // namespace d2s
