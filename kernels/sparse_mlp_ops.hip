#include "d2s/kernels_hip.hpp"

#include <algorithm>
#include <cstdint>
#include <hip/hip_fp16.h>

namespace d2s {

namespace {

constexpr int kWaveSize = 32;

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

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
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

__device__ __forceinline__ uint32_t quant_u5(float v, float inv_scale) {
    int q = __float2int_rn(v * inv_scale);
    q = max(-15, min(15, q));
    return static_cast<uint32_t>(q + 16); // [1..31]
}

__device__ __forceinline__ int8_t quant_i8(float v, float inv_scale) {
    int q = __float2int_rn(v * inv_scale);
    q = max(-127, min(127, q));
    return static_cast<int8_t>(q);
}

// -----------------------------------------------------------------------------
// 1. Bank-Conflict-Free 32x32 LDS Transpose: BF16 [R, C] -> [C, R]
// -----------------------------------------------------------------------------
__global__ void transpose_bf16_2d_kernel(const hip_bfloat16* __restrict__ src,
                                         hip_bfloat16* __restrict__ dst,
                                         int R, int C) {
    __shared__ hip_bfloat16 tile[32][33];
    const int c = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y) * 32 + static_cast<int>(threadIdx.y);
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        if (r + j < R && c < C) {
            tile[threadIdx.y + j][threadIdx.x] = src[static_cast<size_t>(r + j) * C + c];
        }
    }
    __syncthreads();
    const int dc = static_cast<int>(blockIdx.y) * 32 + static_cast<int>(threadIdx.x);
    const int dr = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.y);
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        if (dr + j < C && dc < R) {
            dst[static_cast<size_t>(dr + j) * R + dc] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

// -----------------------------------------------------------------------------
// 2. On-load Column-Major Unrotated Quantizers: BF16 [K, N] -> Q5_0_COL / Q8_COL
//    Block-64 along N (matches N=3072 -> 48 blocks/row).
//    Q5_0_COL layout:
//      dst_lo:     uint8_t  [K, N/2]  (2 consecutive nibbles/byte: lo=even, hi=odd)
//      dst_hi:     uint32_t [K, N/32] (bit l = high bit of element 32*w + l)
//      dst_scales: __half   [K, N/64] (FP16 scale per 64 elements)
// -----------------------------------------------------------------------------
__global__ void quantize_bf16_to_q5_col_kernel(const hip_bfloat16* __restrict__ src_kn,
                                               uint8_t* __restrict__ dst_lo,
                                               uint32_t* __restrict__ dst_hi,
                                               __half* __restrict__ dst_scales,
                                               int K, int N) {
    const int k = static_cast<int>(blockIdx.x);
    const int blk64 = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (k >= K) return;

    const size_t base = static_cast<size_t>(k) * N + static_cast<size_t>(blk64) * 64;
    const float v0 = bf16_to_f32(src_kn[base + lane]);
    const float v1 = bf16_to_f32(src_kn[base + lane + 32]);

    const float amax = wave32_max(fmaxf(fabsf(v0), fabsf(v1)));
    // 7-Candidate Clip-MSE optimal scale selection
    __half sc_h = __float2half((amax > 1e-12f) ? (amax / 15.0f) : 0.0f);
    if (amax > 1e-12f) {
        constexpr float kAlphas[7] = {1.00f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f};
        float best_mse = 1e30f;
        #pragma unroll
        for (int a = 0; a < 7; ++a) {
            const __half cand_h = __float2half((amax * kAlphas[a]) / 15.0f);
            const float sc = __half2float(cand_h);
            const float inv_c = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
            const float d0 = (static_cast<float>(quant_u5(v0, inv_c)) - 16.0f) * sc - v0;
            const float d1 = (static_cast<float>(quant_u5(v1, inv_c)) - 16.0f) * sc - v1;
            const float mse = wave32_sum(d0 * d0 + d1 * d1);
            if (mse < best_mse) {
                best_mse = mse;
                sc_h = cand_h;
            }
        }
    }
    const float sc_f = __half2float(sc_h);
    const float inv = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;

    const uint32_t u0 = quant_u5(v0, inv);
    const uint32_t u1 = quant_u5(v1, inv);

    const uint32_t hi0 = static_cast<uint32_t>(__ballot((u0 & 16u) != 0));
    const uint32_t hi1 = static_cast<uint32_t>(__ballot((u1 & 16u) != 0));

    const uint32_t p0 = __shfl_xor(u0, 1, 32);
    const uint32_t p1 = __shfl_xor(u1, 1, 32);
    if ((lane & 1) == 0) {
        const size_t lo_base = static_cast<size_t>(k) * (N >> 1) + static_cast<size_t>(blk64) * 32;
        const int half_l = lane >> 1;
        dst_lo[lo_base + half_l]      = static_cast<uint8_t>((u0 & 0xFu) | ((p0 & 0xFu) << 4));
        dst_lo[lo_base + 16 + half_l] = static_cast<uint8_t>((u1 & 0xFu) | ((p1 & 0xFu) << 4));
    }
    if (lane == 0) {
        const size_t hi_base = static_cast<size_t>(k) * (N >> 5) + static_cast<size_t>(blk64) * 2;
        dst_hi[hi_base + 0] = hi0;
        dst_hi[hi_base + 1] = hi1;
        dst_scales[static_cast<size_t>(k) * (N >> 6) + blk64] = sc_h;
    }
}

__global__ void quantize_bf16_to_q8_col_kernel(const hip_bfloat16* __restrict__ src_kn,
                                               int8_t* __restrict__ dst_q8,
                                               __half* __restrict__ dst_scales,
                                               int K, int N) {
    const int k = static_cast<int>(blockIdx.x);
    const int blk64 = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (k >= K) return;

    const size_t base = static_cast<size_t>(k) * N + static_cast<size_t>(blk64) * 64;
    const float v0 = bf16_to_f32(src_kn[base + lane]);
    const float v1 = bf16_to_f32(src_kn[base + lane + 32]);

    const float amax = wave32_max(fmaxf(fabsf(v0), fabsf(v1)));
    const __half sc_h = __float2half((amax > 1e-12f) ? (amax / 127.0f) : 0.0f);
    const float sc_f = __half2float(sc_h);
    const float inv = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;

    dst_q8[base + lane]      = quant_i8(v0, inv);
    dst_q8[base + lane + 32] = quant_i8(v1, inv);
    if (lane == 0) {
        dst_scales[static_cast<size_t>(k) * (N >> 6) + blk64] = sc_h;
    }
}

// -----------------------------------------------------------------------------
// 3. Zero-Atomic, HIP-Graph-Compatible Fused ReLU^2 + Index Compaction
//    Grid: (M), Block: 512 (16 Wave32s). Exact tau = 0.0.
//    Dory 2.0-4B MLP layers exhibit 86-91% exact zeros after ReLU^2!
// -----------------------------------------------------------------------------
__global__ void relu2_compact_bf16_kernel(hip_bfloat16* __restrict__ src,
                                          int32_t* __restrict__ out_k,
                                          float* __restrict__ out_v,
                                          int32_t* __restrict__ out_nnz,
                                          int M, int K,
                                          bool write_relu2_inplace) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..511
    const int wid = tid >> 5;                      // 0..15
    const int lane = tid & 31;

    hip_bfloat16* src_row = src + static_cast<size_t>(m) * K;
    int32_t* ak_row = out_k + static_cast<size_t>(m) * K;
    float* av_row = out_v + static_cast<size_t>(m) * K;

    __shared__ int s_wcnt[16];
    __shared__ int s_woff[16];
    __shared__ int s_chunk_tot;

    int total_nnz = 0;
    const uint32_t lane_mask = (1u << lane) - 1u;

    for (int base = 0; base < K; base += 512) {
        const int k = base + tid;
        const float x = (k < K) ? bf16_to_f32(src_row[k]) : 0.0f;
        const bool act = (k < K) && (x > 0.0f);
        if (write_relu2_inplace && k < K) {
            src_row[k] = act ? f32_to_bf16(x * x) : f32_to_bf16(0.0f);
        }
        const uint32_t mask = static_cast<uint32_t>(__ballot(act));
        const int wcnt = __popc(mask);
        const int loff = __popc(mask & lane_mask);

        if (lane == 0) s_wcnt[wid] = wcnt;
        __syncthreads();

        if (wid == 0) {
            int val = (lane < 16) ? s_wcnt[lane] : 0;
            int incl = val;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                int n = __shfl_up(incl, off, 32);
                if (lane >= off) incl += n;
            }
            if (lane < 16) s_woff[lane] = incl - val;
            if (lane == 15) s_chunk_tot = incl;
        }
        __syncthreads();

        if (act) {
            const int pos = total_nnz + s_woff[wid] + loff;
            // Exact BF16 ReLU^2 rounding parity
            const float y = bf16_to_f32(f32_to_bf16(x * x));
            ak_row[pos] = k;
            av_row[pos] = y;
        }
        total_nnz += s_chunk_tot;
        __syncthreads();
    }

    if (tid == 0) out_nnz[m] = total_nnz;
}

// -----------------------------------------------------------------------------
// 4A. Sparse Column-Major Q5_0 AXPY GEMV (tau=0.0)
//     Grid: (N/64, M), Block: 256 (8 Wave32s x 8 active neurons/iter = 64 neurons/iter)
//     For N=3072: 48 blocks across 40 CU on gfx1151, coalesced 32B lo + 8B hi loads!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) gemv_mlp_down_sparse_q5_col_kernel(
    const int32_t* __restrict__ active_k,
    const float* __restrict__ active_v,
    const int32_t* __restrict__ d_nnz,
    const uint8_t* __restrict__ w_lo,
    const uint32_t* __restrict__ w_hi,
    const __half* __restrict__ w_scales,
    hip_bfloat16* __restrict__ C,
    int M, int N, int K) {
    const int bn = static_cast<int>(blockIdx.x); // 0..(N/64 - 1)
    const int m  = static_cast<int>(blockIdx.y); // 0..(M - 1)
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;                    // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;                     // 0..7 (8 active neurons/wave)
    const int q = lane & 3;                      // 0..3 (4 lanes x 16 outputs = 64 outputs/block)

    const int nnz = d_nnz[m];
    const int32_t* ak = active_k + static_cast<size_t>(m) * K;
    const float* av = active_v + static_cast<size_t>(m) * K;

    const int N16 = N >> 4;
    const int N64 = N >> 6;
    const int n16 = bn * 4 + q;
    const uint2* w_lo_u2 = reinterpret_cast<const uint2*>(w_lo);
    const uint16_t* w_hi_u16 = reinterpret_cast<const uint16_t*>(w_hi);

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    for (int idx = wid * 8 + g; idx < nnz; idx += 64) {
        const int k = ak[idx];
        const float xv = av[idx];
        const uint2 lo_w = w_lo_u2[static_cast<size_t>(k) * N16 + n16];
        const uint32_t hi16 = w_hi_u16[static_cast<size_t>(k) * N16 + n16];
        const float sc = __half2float(w_scales[static_cast<size_t>(k) * N64 + bn]) * xv;

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q0 = static_cast<int>((lo_w.x >> (j * 4)) & 0xFu) |
                           (static_cast<int>((hi16 >> j) & 1u) << 4);
            acc[j] = fmaf(sc, static_cast<float>(q0 - 16), acc[j]);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q1 = static_cast<int>((lo_w.y >> (j * 4)) & 0xFu) |
                           (static_cast<int>((hi16 >> (j + 8)) & 1u) << 4);
            acc[j + 8] = fmaf(sc, static_cast<float>(q1 - 16), acc[j + 8]);
        }
    }

    // Reduce across g=0..7 within each Wave32 (XOR offsets 4, 8, 16)
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc[i] += __shfl_xor(acc[i], 4, 32);
        acc[i] += __shfl_xor(acc[i], 8, 32);
        acc[i] += __shfl_xor(acc[i], 16, 32);
    }

    __shared__ float s_out[8][64];
    if (g == 0) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_out[wid][q * 16 + i] = acc[i];
        }
    }
    __syncthreads();

    if (tid < 64) {
        const float sum = (s_out[0][tid] + s_out[1][tid]) + (s_out[2][tid] + s_out[3][tid])
                        + (s_out[4][tid] + s_out[5][tid]) + (s_out[6][tid] + s_out[7][tid]);
        C[static_cast<size_t>(m) * N + bn * 64 + tid] = f32_to_bf16(sum);
    }
}

// -----------------------------------------------------------------------------
// 4B. Sparse Column-Major Q8 AXPY GEMV (128-bit uint4 = 16 int8s, 64B full line!)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) gemv_mlp_down_sparse_q8_col_kernel(
    const int32_t* __restrict__ active_k,
    const float* __restrict__ active_v,
    const int32_t* __restrict__ d_nnz,
    const int8_t* __restrict__ w_q8,
    const __half* __restrict__ w_scales,
    hip_bfloat16* __restrict__ C,
    int M, int N, int K) {
    const int bn = static_cast<int>(blockIdx.x);
    const int m  = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int q = lane & 3;

    const int nnz = d_nnz[m];
    const int32_t* ak = active_k + static_cast<size_t>(m) * K;
    const float* av = active_v + static_cast<size_t>(m) * K;

    const int N16 = N >> 4;
    const int N64 = N >> 6;
    const int n16 = bn * 4 + q;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_q8);

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    for (int idx = wid * 8 + g; idx < nnz; idx += 64) {
        const int k = ak[idx];
        const float xv = av[idx];
        const uint4 raw = w_u4[static_cast<size_t>(k) * N16 + n16];
        const float sc = __half2float(w_scales[static_cast<size_t>(k) * N64 + bn]) * xv;
        const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc[i] = fmaf(sc, static_cast<float>(b[i]), acc[i]);
        }
    }

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc[i] += __shfl_xor(acc[i], 4, 32);
        acc[i] += __shfl_xor(acc[i], 8, 32);
        acc[i] += __shfl_xor(acc[i], 16, 32);
    }

    __shared__ float s_out[8][64];
    if (g == 0) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_out[wid][q * 16 + i] = acc[i];
    }
    __syncthreads();

    if (tid < 64) {
        const float sum = (s_out[0][tid] + s_out[1][tid]) + (s_out[2][tid] + s_out[3][tid])
                        + (s_out[4][tid] + s_out[5][tid]) + (s_out[6][tid] + s_out[7][tid]);
        C[static_cast<size_t>(m) * N + bn * 64 + tid] = f32_to_bf16(sum);
    }
}

// -----------------------------------------------------------------------------
// 4C. Sparse Column-Major BF16 AXPY GEMV
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) gemv_mlp_down_sparse_bf16_col_kernel(
    const int32_t* __restrict__ active_k,
    const float* __restrict__ active_v,
    const int32_t* __restrict__ d_nnz,
    const hip_bfloat16* __restrict__ w_bf16,
    hip_bfloat16* __restrict__ C,
    int M, int N, int K) {
    const int bn = static_cast<int>(blockIdx.x);
    const int m  = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int q = lane & 3;

    const int nnz = d_nnz[m];
    const int32_t* ak = active_k + static_cast<size_t>(m) * K;
    const float* av = active_v + static_cast<size_t>(m) * K;

    const int N8 = N >> 3;
    const int n8 = (bn * 4 + q) * 2;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_bf16);

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    for (int idx = wid * 8 + g; idx < nnz; idx += 64) {
        const int k = ak[idx];
        const float xv = av[idx];
        const uint4 r0 = w_u4[static_cast<size_t>(k) * N8 + n8];
        const uint4 r1 = w_u4[static_cast<size_t>(k) * N8 + n8 + 1];
        const hip_bfloat16* b0 = reinterpret_cast<const hip_bfloat16*>(&r0);
        const hip_bfloat16* b1 = reinterpret_cast<const hip_bfloat16*>(&r1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i]     = fmaf(xv, bf16_to_f32(b0[i]), acc[i]);
            acc[i + 8] = fmaf(xv, bf16_to_f32(b1[i]), acc[i + 8]);
        }
    }

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc[i] += __shfl_xor(acc[i], 4, 32);
        acc[i] += __shfl_xor(acc[i], 8, 32);
        acc[i] += __shfl_xor(acc[i], 16, 32);
    }

    __shared__ float s_out[8][64];
    if (g == 0) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_out[wid][q * 16 + i] = acc[i];
    }
    __syncthreads();

    if (tid < 64) {
        const float sum = (s_out[0][tid] + s_out[1][tid]) + (s_out[2][tid] + s_out[3][tid])
                        + (s_out[4][tid] + s_out[5][tid]) + (s_out[6][tid] + s_out[7][tid]);
        C[static_cast<size_t>(m) * N + bn * 64 + tid] = f32_to_bf16(sum);
    }
}

} // namespace

void launch_transpose_bf16_2d(const hip_bfloat16* src, hip_bfloat16* dst,
                              int R, int C, hipStream_t stream) {
    if (R <= 0 || C <= 0) return;
    dim3 block(32, 8);
    dim3 grid((C + 31) / 32, (R + 31) / 32);
    hipLaunchKernelGGL(transpose_bf16_2d_kernel, grid, block, 0, stream, src, dst, R, C);
}

void launch_quantize_bf16_to_q5_col(const hip_bfloat16* src_kn,
                                    uint8_t* dst_lo,
                                    uint32_t* dst_hi,
                                    uint16_t* dst_scales_f16,
                                    int K, int N,
                                    hipStream_t stream) {
    if (K <= 0 || N <= 0) return;
    dim3 grid(K, N / 64);
    hipLaunchKernelGGL(quantize_bf16_to_q5_col_kernel, grid, dim3(kWaveSize), 0, stream,
                       src_kn, dst_lo, dst_hi, reinterpret_cast<__half*>(dst_scales_f16), K, N);
}

void launch_quantize_bf16_to_q8_col(const hip_bfloat16* src_kn,
                                    int8_t* dst_q8,
                                    uint16_t* dst_scales_f16,
                                    int K, int N,
                                    hipStream_t stream) {
    if (K <= 0 || N <= 0) return;
    dim3 grid(K, N / 64);
    hipLaunchKernelGGL(quantize_bf16_to_q8_col_kernel, grid, dim3(kWaveSize), 0, stream,
                       src_kn, dst_q8, reinterpret_cast<__half*>(dst_scales_f16), K, N);
}

void launch_relu2_compact_bf16(hip_bfloat16* src,
                               int32_t* out_k,
                               float* out_v,
                               int32_t* out_nnz,
                               int M, int K,
                               bool write_relu2_inplace,
                               hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    hipLaunchKernelGGL(relu2_compact_bf16_kernel, dim3(M), dim3(512), 0, stream,
                       src, out_k, out_v, out_nnz, M, K, write_relu2_inplace);
}

void launch_gemv_mlp_down_sparse_q5_col(const int32_t* active_k,
                                        const float* active_v,
                                        const int32_t* d_nnz,
                                        const uint8_t* w_lo,
                                        const uint32_t* w_hi,
                                        const uint16_t* w_scales_f16,
                                        hip_bfloat16* C,
                                        int M, int N, int K,
                                        hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 grid(N / 64, M);
    hipLaunchKernelGGL(gemv_mlp_down_sparse_q5_col_kernel, grid, dim3(256), 0, stream,
                       active_k, active_v, d_nnz, w_lo, w_hi,
                       reinterpret_cast<const __half*>(w_scales_f16), C, M, N, K);
}

void launch_gemv_mlp_down_sparse_q8_col(const int32_t* active_k,
                                        const float* active_v,
                                        const int32_t* d_nnz,
                                        const int8_t* w_q8,
                                        const uint16_t* w_scales_f16,
                                        hip_bfloat16* C,
                                        int M, int N, int K,
                                        hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 grid(N / 64, M);
    hipLaunchKernelGGL(gemv_mlp_down_sparse_q8_col_kernel, grid, dim3(256), 0, stream,
                       active_k, active_v, d_nnz, w_q8,
                       reinterpret_cast<const __half*>(w_scales_f16), C, M, N, K);
}

void launch_gemv_mlp_down_sparse_bf16_col(const int32_t* active_k,
                                          const float* active_v,
                                          const int32_t* d_nnz,
                                          const hip_bfloat16* w_bf16,
                                          hip_bfloat16* C,
                                          int M, int N, int K,
                                          hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 grid(N / 64, M);
    hipLaunchKernelGGL(gemv_mlp_down_sparse_bf16_col_kernel, grid, dim3(256), 0, stream,
                       active_k, active_v, d_nnz, w_bf16, C, M, N, K);
}

} // namespace d2s
