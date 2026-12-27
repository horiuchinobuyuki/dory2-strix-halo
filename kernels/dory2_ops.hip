#include "d2s/kernels_hip.hpp"

#include <cmath>
#include <cstdint>

namespace d2s {

namespace {

constexpr int kWaveSize = 32;
constexpr float kLog2E = 1.44269504088896340736f;

using bf16x16 = short __attribute__((ext_vector_type(16)));
using f32x8   = float __attribute__((ext_vector_type(8)));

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

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

// -----------------------------------------------------------------------------
// 1. Wave32 Vectorized BF16 GEMV (128-bit uint4 = 8 BF16s per load, BM in 1..8)
// -----------------------------------------------------------------------------

template <bool OutF32, int BM>
__global__ void bf16_gemv_wave32_kernel(const hip_bfloat16* __restrict__ x,
                                        const hip_bfloat16* __restrict__ w,
                                        void* __restrict__ y_out,
                                        const hip_bfloat16* __restrict__ bias,
                                        int M, int N, int K,
                                        float alpha, float beta) {
    // 4 waves (128 threads) per block, each wave computes 1 output row n for all m in 0..M-1
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + wave_id;
    if (n >= N) return;

    const hip_bfloat16* w_row = w + static_cast<size_t>(n) * K;
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    if ((K & 7) == 0) {
        const int k8 = K >> 3;
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
        for (int i = lane; i < k8; i += kWaveSize) {
            uint4 wv = w_vec[i];
            const hip_bfloat16* wb = reinterpret_cast<const hip_bfloat16*>(&wv);
            float wf[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) wf[u] = bf16_to_f32(wb[u]);

            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K)[i];
                    const hip_bfloat16* xb = reinterpret_cast<const hip_bfloat16*>(&xv);
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        acc[m] = fmaf(bf16_to_f32(xb[u]), wf[u], acc[m]);
                    }
                }
            }
        }
    } else {
        for (int k = lane; k < K; k += kWaveSize) {
            float wf = bf16_to_f32(w_row[k]);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    acc[m] = fmaf(bf16_to_f32(x[static_cast<size_t>(m) * K + k]), wf, acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float sum = wave32_sum(acc[m]);
            if (lane == 0) {
                float val = alpha * sum;
                if (bias) val += bf16_to_f32(bias[n]);
                if constexpr (OutF32) {
                    float* yf = static_cast<float*>(y_out);
                    if (beta != 0.0f) val += beta * yf[static_cast<size_t>(m) * N + n];
                    yf[static_cast<size_t>(m) * N + n] = val;
                } else {
                    hip_bfloat16* yb = static_cast<hip_bfloat16*>(y_out);
                    if (beta != 0.0f) val += beta * bf16_to_f32(yb[static_cast<size_t>(m) * N + n]);
                    yb[static_cast<size_t>(m) * N + n] = f32_to_bf16(val);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 1b. Medium-Batch Coalesced Wave32 BF16 WMMA GEMM (M = 2..32, K % 128 == 0)
//     Loads X[BM, 128] once into LDS, then streams NT tiles of W[16, 128] in
//     100% coalesced 256-byte bursts (16 threads x uint4 per row) through a
//     4.35 KB smem_w[16][136] buffer. Hits ~210-220 GB/s on gfx1151!
// -----------------------------------------------------------------------------

template <bool OutF32, int BM, int NT>
__global__ void __launch_bounds__(128) bf16_wmma_wave32_kernel(
    const hip_bfloat16* __restrict__ X,
    const hip_bfloat16* __restrict__ W,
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
    const int wid = tid >> 5;   // 0..3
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

    const int w_r0 = tid >> 4;        // 0..7
    const int w_c8 = (tid & 15) << 3; // 0, 8, ..., 120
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

        // Stream NT tiles of W[16, 128]
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int gn0 = n_base + nt * 16;
            #pragma unroll
            for (int dr = 0; dr < 16; dr += 8) {
                int r = w_r0 + dr;
                int gn = gn0 + r;
                if (gn < N) {
                    *reinterpret_cast<uint4*>(&smem_w[r][w_c8]) =
                        *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn) * K + k_off + w_c8);
                } else {
                    *reinterpret_cast<uint4*>(&smem_w[r][w_c8]) = uint4{0, 0, 0, 0};
                }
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

__device__ __forceinline__ uint64_t splitmix64_dev(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float u01_from_u64_dev(uint64_t x) {
    // Strictly in (0, 1) so logf(u) is always finite
    return static_cast<float>((x >> 40) + 1ULL) * (1.0f / 16777217.0f);
}

__global__ void argmax_f32_kernel(const float* __restrict__ logits,
                                  int32_t* __restrict__ out_ids,
                                  int32_t* __restrict__ nan_flags,
                                  int B, int V) {
    int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    const float* row = logits + static_cast<size_t>(b) * V;

    float best_v = -1e38f;
    int32_t best_i = 0;
    int local_nan = 0;
    for (int i = static_cast<int>(threadIdx.x); i < V; i += static_cast<int>(blockDim.x)) {
        float v = row[i];
        if (!isfinite(v)) {
            local_nan = 1;
            continue;
        }
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    // Wave32 reduction
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_v, off, 32);
        int32_t oi = __shfl_xor(best_i, off, 32);
        local_nan |= __shfl_xor(local_nan, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_val[16];
    __shared__ int32_t s_idx[16];
    __shared__ int s_nan[16];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
        s_nan[wid] = local_nan;
    }
    __syncthreads();

    if (wid == 0) {
        int nwaves = static_cast<int>(blockDim.x) >> 5;
        float v = (lane < nwaves) ? s_val[lane] : -1e38f;
        int32_t idx = (lane < nwaves) ? s_idx[lane] : 0;
        int nf = (lane < nwaves) ? s_nan[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(v, off, 32);
            int32_t oi = __shfl_xor(idx, off, 32);
            nf |= __shfl_xor(nf, off, 32);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            out_ids[b] = (v > -1e37f) ? idx : 0;
            if (nan_flags != nullptr) nan_flags[b] = nf;
        }
    }
}

__global__ void apply_repetition_penalty_f32_kernel(float* __restrict__ logits,
                                                    const int32_t* __restrict__ recent_tokens,
                                                    const int32_t* __restrict__ recent_offsets,
                                                    const float* __restrict__ penalties,
                                                    int B, int V) {
    int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    float pen = penalties[b];
    if (pen == 1.0f || pen <= 0.0f) return;
    int beg = recent_offsets[b];
    int end = recent_offsets[b + 1];
    float* row = logits + static_cast<size_t>(b) * V;
    for (int i = beg + static_cast<int>(threadIdx.x); i < end; i += static_cast<int>(blockDim.x)) {
        int32_t tok = recent_tokens[i];
        if (tok >= 0 && tok < V) {
            float v = row[tok];
            if (isfinite(v)) {
                row[tok] = (v > 0.0f) ? (v / pen) : (v * pen);
            }
        }
    }
}

__global__ void sample_logits_f32_kernel(const float* __restrict__ logits,
                                         int32_t* __restrict__ out_ids,
                                         int32_t* __restrict__ nan_flags,
                                         const float* __restrict__ temperatures,
                                         const int32_t* __restrict__ top_ks,
                                         const float* __restrict__ top_ps,
                                         const uint64_t* __restrict__ seeds,
                                         int B, int V) {
    int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    const float* row = logits + static_cast<size_t>(b) * V;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int nwaves = static_cast<int>(blockDim.x) >> 5;

    const float temp = temperatures[b];
    const int top_k = top_ks[b];
    const float top_p = top_ps[b];
    const uint64_t seed = seeds[b];

    // Pass 1: Global max + argmax + NaN/Inf detection
    float best_v = -1e38f;
    int32_t best_i = 0;
    int local_nan = 0;
    for (int i = tid; i < V; i += static_cast<int>(blockDim.x)) {
        float v = row[i];
        if (!isfinite(v)) {
            local_nan = 1;
            continue;
        }
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_v, off, 32);
        int32_t oi = __shfl_xor(best_i, off, 32);
        local_nan |= __shfl_xor(local_nan, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_val[16];
    __shared__ int32_t s_idx[16];
    __shared__ int s_nan[16];
    __shared__ float s_max_v;
    __shared__ int32_t s_argmax_i;
    __shared__ int s_has_nan;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
        s_nan[wid] = local_nan;
    }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < nwaves) ? s_val[lane] : -1e38f;
        int32_t idx = (lane < nwaves) ? s_idx[lane] : 0;
        int nf = (lane < nwaves) ? s_nan[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(v, off, 32);
            int32_t oi = __shfl_xor(idx, off, 32);
            nf |= __shfl_xor(nf, off, 32);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            s_max_v = v;
            s_argmax_i = (v > -1e37f) ? idx : 0;
            s_has_nan = nf;
            if (nan_flags != nullptr) nan_flags[b] = nf;
        }
    }
    __syncthreads();

    const float max_v = s_max_v;
    if (max_v <= -1e37f || temp <= 0.0f || top_k == 1) {
        if (tid == 0) out_ids[b] = s_argmax_i;
        return;
    }

    const float inv_temp = 1.0f / temp;

    // Pass 2 fast path: pure temperature sampling (exact Gumbel-Max trick, zero top-k/top-p filtering)
    if (top_k <= 0 && top_p >= 1.0f) {
        float g_best = -1e38f;
        int32_t g_idx = s_argmax_i;
        for (int i = tid; i < V; i += static_cast<int>(blockDim.x)) {
            float v = row[i];
            if (!isfinite(v)) continue;
            float u = u01_from_u64_dev(splitmix64_dev(seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL)));
            float g = (v - max_v) * inv_temp - logf(-logf(u));
            if (g > g_best) {
                g_best = g;
                g_idx = i;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(g_best, off, 32);
            int32_t oi = __shfl_xor(g_idx, off, 32);
            if (ov > g_best || (ov == g_best && oi < g_idx)) {
                g_best = ov;
                g_idx = oi;
            }
        }
        if (lane == 0) {
            s_val[wid] = g_best;
            s_idx[wid] = g_idx;
        }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < nwaves) ? s_val[lane] : -1e38f;
            int32_t idx = (lane < nwaves) ? s_idx[lane] : s_argmax_i;
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor(v, off, 32);
                int32_t oi = __shfl_xor(idx, off, 32);
                if (ov > v || (ov == v && oi < idx)) {
                    v = ov;
                    idx = oi;
                }
            }
            if (lane == 0) out_ids[b] = idx;
        }
        return;
    }

    // Pass 2: 64-bin distance histogram (bin width = 0.25 nat over [0, 15.75), bin 63 = tail)
    // Avoids shared atomic contention on bin 63 by reducing bin 63 in registers!
    __shared__ int s_bin_cnt[64];
    __shared__ float s_bin_mass[64];
    __shared__ float s_total_mass;
    __shared__ int s_b_cut;
    __shared__ int s_cand_total;
    if (tid < 64) {
        s_bin_cnt[tid] = 0;
        s_bin_mass[tid] = 0.0f;
    }
    __syncthreads();

    int tail_cnt = 0;
    float tail_mass = 0.0f;
    for (int i = tid; i < V; i += static_cast<int>(blockDim.x)) {
        float v = row[i];
        if (!isfinite(v)) continue;
        float d = (max_v - v) * inv_temp;
        float w = (d < 80.0f) ? expf(-d) : 0.0f;
        if (d < 15.75f) {
            int bin = static_cast<int>(d * 4.0f);
            atomicAdd(&s_bin_cnt[bin], 1);
            atomicAdd(&s_bin_mass[bin], w);
        } else {
            ++tail_cnt;
            tail_mass += w;
        }
    }
    // Reduce tail_cnt and tail_mass across block
    tail_mass = wave32_sum(tail_mass);
    for (int off = 16; off > 0; off >>= 1) tail_cnt += __shfl_xor(tail_cnt, off, 32);
    if (lane == 0) {
        s_val[wid] = tail_mass;
        s_idx[wid] = tail_cnt;
    }
    __syncthreads();

    if (tid == 0) {
        float tm = 0.0f;
        int tc = 0;
        for (int w = 0; w < nwaves; ++w) {
            tm += s_val[w];
            tc += s_idx[w];
        }
        s_bin_cnt[63] = tc;
        s_bin_mass[63] = tm;

        float Z = 0.0f;
        for (int k = 0; k < 64; ++k) Z += s_bin_mass[k];
        s_total_mass = Z;

        int b_cut_k = 63;
        if (top_k > 0) {
            int cc = 0;
            for (int k = 0; k < 64; ++k) {
                cc += s_bin_cnt[k];
                if (cc >= top_k) { b_cut_k = k; break; }
            }
        }
        int b_cut_p = 63;
        if (top_p < 1.0f && top_p > 0.0f) {
            float cm = 0.0f;
            float thresh = top_p * Z;
            for (int k = 0; k < 64; ++k) {
                cm += s_bin_mass[k];
                if (cm >= thresh) { b_cut_p = k; break; }
            }
        }
        int b_cut = (b_cut_k < b_cut_p) ? b_cut_k : b_cut_p;
        int tot = 0;
        for (int k = 0; k <= b_cut; ++k) tot += s_bin_cnt[k];
        s_b_cut = b_cut;
        s_cand_total = tot;
    }
    __syncthreads();

    const int b_cut = s_b_cut;
    const int cand_total = s_cand_total;
    const float d_thresh = (b_cut < 63) ? (static_cast<float>(b_cut + 1) * 0.25f) : 1e30f;

    // Exact shared-memory sort & sample when candidate pool fits in 512 slots (99.9% of steps)
    if (cand_total > 0 && cand_total <= 512) {
        __shared__ float s_cval[512];
        __shared__ int32_t s_cidx[512];
        __shared__ int s_ccnt;
        if (tid == 0) s_ccnt = 0;
        __syncthreads();

        for (int i = tid; i < V; i += static_cast<int>(blockDim.x)) {
            float v = row[i];
            if (!isfinite(v)) continue;
            float d = (max_v - v) * inv_temp;
            if (d < d_thresh) {
                int pos = atomicAdd(&s_ccnt, 1);
                if (pos < 512) {
                    s_cval[pos] = v;
                    s_cidx[pos] = i;
                }
            }
        }
        __syncthreads();

        int n_cand = s_ccnt;
        if (n_cand > 512) n_cand = 512;
        if (tid >= n_cand) {
            s_cval[tid] = -1e38f;
            s_cidx[tid] = 0x7fffffff;
        }
        __syncthreads();

        // Parallel 512-element bitonic sort descending by s_cval (tie-break smaller s_cidx)
        for (int k = 2; k <= 512; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                int ixj = tid ^ j;
                if (ixj > tid) {
                    bool dir_desc = ((tid & k) == 0);
                    float va = s_cval[tid], vb = s_cval[ixj];
                    int32_t ia = s_cidx[tid], ib = s_cidx[ixj];
                    bool a_gt_b = (va > vb) || (va == vb && ia < ib);
                    bool need_swap = dir_desc ? !a_gt_b : a_gt_b;
                    if (need_swap) {
                        s_cval[tid] = vb; s_cidx[tid] = ib;
                        s_cval[ixj] = va; s_cidx[ixj] = ia;
                    }
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            int limit = (top_k > 0 && top_k < n_cand) ? top_k : n_cand;
            if (limit < 1) {
                out_ids[b] = s_argmax_i;
                return;
            }
            float Z = s_total_mass;
            float p_thresh = (top_p > 0.0f && top_p < 1.0f) ? (top_p * Z) : 1e38f;
            float keep_sum = 0.0f;
            int keep = 0;
            for (int j = 0; j < limit; ++j) {
                float w = expf((s_cval[j] - max_v) * inv_temp);
                s_cval[j] = w;
                keep_sum += w;
                keep = j + 1;
                if (keep_sum >= p_thresh) break;
            }
            float u = u01_from_u64_dev(splitmix64_dev(seed)) * keep_sum;
            float acc = 0.0f;
            int32_t picked = s_cidx[0];
            for (int j = 0; j < keep; ++j) {
                acc += s_cval[j];
                if (acc >= u) {
                    picked = s_cidx[j];
                    break;
                }
            }
            out_ids[b] = picked;
        }
        return;
    }

    // Fallback when >512 tokens fall within cutoff bin: exact Gumbel-Max over filtered bin <= b_cut
    float g_best = -1e38f;
    int32_t g_idx = s_argmax_i;
    for (int i = tid; i < V; i += static_cast<int>(blockDim.x)) {
        float v = row[i];
        if (!isfinite(v)) continue;
        float d = (max_v - v) * inv_temp;
        if (d < d_thresh) {
            float u = u01_from_u64_dev(splitmix64_dev(seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL)));
            float g = -d - logf(-logf(u));
            if (g > g_best) {
                g_best = g;
                g_idx = i;
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(g_best, off, 32);
        int32_t oi = __shfl_xor(g_idx, off, 32);
        if (ov > g_best || (ov == g_best && oi < g_idx)) {
            g_best = ov;
            g_idx = oi;
        }
    }
    if (lane == 0) {
        s_val[wid] = g_best;
        s_idx[wid] = g_idx;
    }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwaves) ? s_val[lane] : -1e38f;
        int32_t idx = (lane < nwaves) ? s_idx[lane] : s_argmax_i;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(v, off, 32);
            int32_t oi = __shfl_xor(idx, off, 32);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) out_ids[b] = idx;
    }
}

__global__ void add_bias_bf16_kernel(hip_bfloat16* __restrict__ y,
                                     const hip_bfloat16* __restrict__ bias,
                                     int M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M) * N;
    if (idx < total) {
        int n = static_cast<int>(idx % static_cast<size_t>(N));
        y[idx] = f32_to_bf16(bf16_to_f32(y[idx]) + bf16_to_f32(bias[n]));
    }
}

// -----------------------------------------------------------------------------
// 2. Embedding / RMSNorm / Loop FiLM / Residual / ReLU^2
// -----------------------------------------------------------------------------

__global__ void embed_lookup_bf16_kernel(const hip_bfloat16* __restrict__ embed,
                                         const int32_t* __restrict__ token_ids,
                                         hip_bfloat16* __restrict__ out,
                                         int T, int H) {
    int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    int32_t tid = token_ids[t];
    const hip_bfloat16* src = embed + static_cast<size_t>(tid) * H;
    hip_bfloat16* dst = out + static_cast<size_t>(t) * H;
    if ((H & 7) == 0) {
        int h8 = H >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int i = static_cast<int>(threadIdx.x); i < h8; i += static_cast<int>(blockDim.x)) {
            d4[i] = s4[i];
        }
    } else {
        for (int d = static_cast<int>(threadIdx.x); d < H; d += static_cast<int>(blockDim.x)) {
            dst[d] = src[d];
        }
    }
}

__global__ void rmsnorm_bf16_kernel(const hip_bfloat16* __restrict__ x,
                                    const hip_bfloat16* __restrict__ w,
                                    hip_bfloat16* __restrict__ out,
                                    int T, int H, float eps) {
    int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const hip_bfloat16* xr = x + static_cast<size_t>(t) * H;
    hip_bfloat16* orow = out + static_cast<size_t>(t) * H;

    __shared__ float s_sum[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int nwaves = static_cast<int>(blockDim.x) >> 5;

    if (H == 3072 && blockDim.x == 192) {
        // Single-pass vectorized: 192 threads x 2 uint4s (16 BF16s) = 3072 exact!
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        const uint4* w4 = reinterpret_cast<const uint4*>(w);
        uint4* o4 = reinterpret_cast<uint4*>(orow);
        uint4 vx0 = x4[tid];
        uint4 vx1 = x4[tid + 192];
        const hip_bfloat16* xb0 = reinterpret_cast<const hip_bfloat16*>(&vx0);
        const hip_bfloat16* xb1 = reinterpret_cast<const hip_bfloat16*>(&vx1);
        float xf[16];
        float local = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            xf[u]     = bf16_to_f32(xb0[u]);
            xf[u + 8] = bf16_to_f32(xb1[u]);
            local = fmaf(xf[u], xf[u], fmaf(xf[u + 8], xf[u + 8], local));
        }
        local = wave32_sum(local);
        if (lane == 0) s_sum[wid] = local;
        __syncthreads();
        if (wid == 0) {
            float total = (lane < 6) ? s_sum[lane] : 0.0f;
            total = wave32_sum(total);
            if (lane == 0) s_sum[0] = rsqrtf(total / 3072.0f + eps);
        }
        __syncthreads();
        float rstd = s_sum[0];

        uint4 vw0 = w4[tid];
        uint4 vw1 = w4[tid + 192];
        const hip_bfloat16* wb0 = reinterpret_cast<const hip_bfloat16*>(&vw0);
        const hip_bfloat16* wb1 = reinterpret_cast<const hip_bfloat16*>(&vw1);
        uint4 vo0, vo1;
        hip_bfloat16* ob0 = reinterpret_cast<hip_bfloat16*>(&vo0);
        hip_bfloat16* ob1 = reinterpret_cast<hip_bfloat16*>(&vo1);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            ob0[u] = f32_to_bf16(xf[u]     * rstd * bf16_to_f32(wb0[u]));
            ob1[u] = f32_to_bf16(xf[u + 8] * rstd * bf16_to_f32(wb1[u]));
        }
        o4[tid]       = vo0;
        o4[tid + 192] = vo1;
        return;
    }

    float local = 0.0f;
    for (int d = tid; d < H; d += static_cast<int>(blockDim.x)) {
        float v = bf16_to_f32(xr[d]);
        local = fmaf(v, v, local);
    }
    local = wave32_sum(local);
    if (lane == 0) s_sum[wid] = local;
    __syncthreads();

    if (wid == 0) {
        float total = (lane < nwaves) ? s_sum[lane] : 0.0f;
        total = wave32_sum(total);
        if (lane == 0) s_sum[0] = rsqrtf(total / static_cast<float>(H) + eps);
    }
    __syncthreads();
    float rstd = s_sum[0];

    for (int d = tid; d < H; d += static_cast<int>(blockDim.x)) {
        float v = bf16_to_f32(xr[d]) * rstd * bf16_to_f32(w[d]);
        orow[d] = f32_to_bf16(v);
    }
}

__global__ void rmsnorm_film_bf16_kernel(const hip_bfloat16* __restrict__ x,
                                         const hip_bfloat16* __restrict__ w,
                                         const float* __restrict__ table,
                                         const int32_t* __restrict__ token_rows,
                                         hip_bfloat16* __restrict__ out,
                                         int T, int H, int table_stride, float eps) {
    int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const hip_bfloat16* xr = x + static_cast<size_t>(t) * H;
    hip_bfloat16* orow = out + static_cast<size_t>(t) * H;
    const float* trow = table + static_cast<size_t>(token_rows[t]) * table_stride;
    const float* scale = trow;
    const float* shift = trow + H;

    __shared__ float s_sum[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int nwaves = static_cast<int>(blockDim.x) >> 5;

    if (H == 3072 && blockDim.x == 192) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        const uint4* w4 = reinterpret_cast<const uint4*>(w);
        uint4* o4 = reinterpret_cast<uint4*>(orow);
        uint4 vx0 = x4[tid];
        uint4 vx1 = x4[tid + 192];
        const hip_bfloat16* xb0 = reinterpret_cast<const hip_bfloat16*>(&vx0);
        const hip_bfloat16* xb1 = reinterpret_cast<const hip_bfloat16*>(&vx1);
        float xf[16];
        float local = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            xf[u]     = bf16_to_f32(xb0[u]);
            xf[u + 8] = bf16_to_f32(xb1[u]);
            local = fmaf(xf[u], xf[u], fmaf(xf[u + 8], xf[u + 8], local));
        }
        local = wave32_sum(local);
        if (lane == 0) s_sum[wid] = local;
        __syncthreads();
        if (wid == 0) {
            float total = (lane < 6) ? s_sum[lane] : 0.0f;
            total = wave32_sum(total);
            if (lane == 0) s_sum[0] = rsqrtf(total / 3072.0f + eps);
        }
        __syncthreads();
        float rstd = s_sum[0];

        uint4 vw0 = w4[tid];
        uint4 vw1 = w4[tid + 192];
        const hip_bfloat16* wb0 = reinterpret_cast<const hip_bfloat16*>(&vw0);
        const hip_bfloat16* wb1 = reinterpret_cast<const hip_bfloat16*>(&vw1);
        const float* sc0 = scale + tid * 8;
        const float* sh0 = shift + tid * 8;
        const float* sc1 = scale + (tid + 192) * 8;
        const float* sh1 = shift + (tid + 192) * 8;
        uint4 vo0, vo1;
        hip_bfloat16* ob0 = reinterpret_cast<hip_bfloat16*>(&vo0);
        hip_bfloat16* ob1 = reinterpret_cast<hip_bfloat16*>(&vo1);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            float n0 = xf[u]     * rstd * bf16_to_f32(wb0[u]);
            float n1 = xf[u + 8] * rstd * bf16_to_f32(wb1[u]);
            ob0[u] = f32_to_bf16(fmaf(sc0[u], n0, sh0[u]));
            ob1[u] = f32_to_bf16(fmaf(sc1[u], n1, sh1[u]));
        }
        o4[tid]       = vo0;
        o4[tid + 192] = vo1;
        return;
    }

    float local = 0.0f;
    for (int d = tid; d < H; d += static_cast<int>(blockDim.x)) {
        float v = bf16_to_f32(xr[d]);
        local = fmaf(v, v, local);
    }
    local = wave32_sum(local);
    if (lane == 0) s_sum[wid] = local;
    __syncthreads();

    if (wid == 0) {
        float total = (lane < nwaves) ? s_sum[lane] : 0.0f;
        total = wave32_sum(total);
        if (lane == 0) s_sum[0] = rsqrtf(total / static_cast<float>(H) + eps);
    }
    __syncthreads();
    float rstd = s_sum[0];

    for (int d = tid; d < H; d += static_cast<int>(blockDim.x)) {
        float normed = bf16_to_f32(xr[d]) * rstd * bf16_to_f32(w[d]);
        float y = fmaf(scale[d], normed, shift[d]);
        orow[d] = f32_to_bf16(y);
    }
}

__global__ void adapter_gate_mul_bf16_kernel(hip_bfloat16* __restrict__ h_low,
                                             const float* __restrict__ table,
                                             const int32_t* __restrict__ token_rows,
                                             int T, int H, int R, int table_stride) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * R;
    if (idx >= total) return;
    int t = static_cast<int>(idx / static_cast<size_t>(R));
    int r = static_cast<int>(idx % static_cast<size_t>(R));
    const float* ag = table + static_cast<size_t>(token_rows[t]) * table_stride + 3 * H;
    h_low[idx] = f32_to_bf16(bf16_to_f32(h_low[idx]) * ag[r]);
}

__global__ void residual_add_bf16_vec8_kernel(hip_bfloat16* __restrict__ x,
                                              const hip_bfloat16* __restrict__ mixer_out,
                                              const float* __restrict__ table,
                                              const int32_t* __restrict__ token_rows,
                                              int T, int H, int table_stride) {
    const int h8 = H >> 3;
    const size_t idx8 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total8 = static_cast<size_t>(T) * h8;
    if (idx8 >= total8) return;

    uint4 vx = reinterpret_cast<uint4*>(x)[idx8];
    uint4 vm = reinterpret_cast<const uint4*>(mixer_out)[idx8];
    hip_bfloat16* xb = reinterpret_cast<hip_bfloat16*>(&vx);
    const hip_bfloat16* mb = reinterpret_cast<const hip_bfloat16*>(&vm);

    if (table != nullptr) {
        int t = static_cast<int>(idx8 / static_cast<size_t>(h8));
        int d = static_cast<int>(idx8 % static_cast<size_t>(h8)) << 3;
        const float* gp = table + static_cast<size_t>(token_rows[t]) * table_stride + 2 * H + d;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            xb[u] = f32_to_bf16(fmaf(bf16_to_f32(mb[u]), gp[u], bf16_to_f32(xb[u])));
        }
    } else {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            xb[u] = f32_to_bf16(bf16_to_f32(xb[u]) + bf16_to_f32(mb[u]));
        }
    }
    reinterpret_cast<uint4*>(x)[idx8] = vx;
}

__global__ void residual_add_rmsnorm_bf16_h3072_kernel(hip_bfloat16* __restrict__ x,
                                                       const hip_bfloat16* __restrict__ mixer_out,
                                                       const float* __restrict__ prev_table,
                                                       const hip_bfloat16* __restrict__ next_w,
                                                       const float* __restrict__ next_table,
                                                       const int32_t* __restrict__ token_rows,
                                                       hip_bfloat16* __restrict__ out,
                                                       int T, int table_stride, float eps) {
    // 192 threads x 2 uint4s (16 BF16s) = 3072 exact! Bit-identical to residual_add + rmsnorm(_film).
    int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    constexpr int H = 3072;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const size_t row_off = static_cast<size_t>(t) * H;

    uint4* x4 = reinterpret_cast<uint4*>(x + row_off);
    const uint4* m4 = reinterpret_cast<const uint4*>(mixer_out + row_off);
    const uint4* w4 = reinterpret_cast<const uint4*>(next_w);
    uint4* o4 = reinterpret_cast<uint4*>(out + row_off);

    uint4 vx0 = x4[tid];
    uint4 vx1 = x4[tid + 192];
    uint4 vm0 = m4[tid];
    uint4 vm1 = m4[tid + 192];
    hip_bfloat16* xb0 = reinterpret_cast<hip_bfloat16*>(&vx0);
    hip_bfloat16* xb1 = reinterpret_cast<hip_bfloat16*>(&vx1);
    const hip_bfloat16* mb0 = reinterpret_cast<const hip_bfloat16*>(&vm0);
    const hip_bfloat16* mb1 = reinterpret_cast<const hip_bfloat16*>(&vm1);

    const int row_idx = (token_rows != nullptr) ? token_rows[t] : 0;
    float xf[16];
    float local = 0.0f;
    if (prev_table != nullptr) {
        const float* gp0 = prev_table + static_cast<size_t>(row_idx) * table_stride + 2 * H + tid * 8;
        const float* gp1 = prev_table + static_cast<size_t>(row_idx) * table_stride + 2 * H + (tid + 192) * 8;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            xb0[u] = f32_to_bf16(fmaf(bf16_to_f32(mb0[u]), gp0[u], bf16_to_f32(xb0[u])));
            xb1[u] = f32_to_bf16(fmaf(bf16_to_f32(mb1[u]), gp1[u], bf16_to_f32(xb1[u])));
            xf[u]     = bf16_to_f32(xb0[u]);
            xf[u + 8] = bf16_to_f32(xb1[u]);
            local = fmaf(xf[u], xf[u], fmaf(xf[u + 8], xf[u + 8], local));
        }
    } else {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            xb0[u] = f32_to_bf16(bf16_to_f32(xb0[u]) + bf16_to_f32(mb0[u]));
            xb1[u] = f32_to_bf16(bf16_to_f32(xb1[u]) + bf16_to_f32(mb1[u]));
            xf[u]     = bf16_to_f32(xb0[u]);
            xf[u + 8] = bf16_to_f32(xb1[u]);
            local = fmaf(xf[u], xf[u], fmaf(xf[u + 8], xf[u + 8], local));
        }
    }
    x4[tid]       = vx0;
    x4[tid + 192] = vx1;

    __shared__ float s_sum[8];
    local = wave32_sum(local);
    if (lane == 0) s_sum[wid] = local;
    __syncthreads();
    if (wid == 0) {
        float total = (lane < 6) ? s_sum[lane] : 0.0f;
        total = wave32_sum(total);
        if (lane == 0) s_sum[0] = rsqrtf(total / 3072.0f + eps);
    }
    __syncthreads();
    float rstd = s_sum[0];

    uint4 vw0 = w4[tid];
    uint4 vw1 = w4[tid + 192];
    const hip_bfloat16* wb0 = reinterpret_cast<const hip_bfloat16*>(&vw0);
    const hip_bfloat16* wb1 = reinterpret_cast<const hip_bfloat16*>(&vw1);
    uint4 vo0, vo1;
    hip_bfloat16* ob0 = reinterpret_cast<hip_bfloat16*>(&vo0);
    hip_bfloat16* ob1 = reinterpret_cast<hip_bfloat16*>(&vo1);

    if (next_table != nullptr) {
        const float* trow = next_table + static_cast<size_t>(row_idx) * table_stride;
        const float* sc0 = trow + tid * 8;
        const float* sh0 = trow + H + tid * 8;
        const float* sc1 = trow + (tid + 192) * 8;
        const float* sh1 = trow + H + (tid + 192) * 8;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            float n0 = xf[u]     * rstd * bf16_to_f32(wb0[u]);
            float n1 = xf[u + 8] * rstd * bf16_to_f32(wb1[u]);
            ob0[u] = f32_to_bf16(fmaf(sc0[u], n0, sh0[u]));
            ob1[u] = f32_to_bf16(fmaf(sc1[u], n1, sh1[u]));
        }
    } else {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            ob0[u] = f32_to_bf16(xf[u]     * rstd * bf16_to_f32(wb0[u]));
            ob1[u] = f32_to_bf16(xf[u + 8] * rstd * bf16_to_f32(wb1[u]));
        }
    }
    o4[tid]       = vo0;
    o4[tid + 192] = vo1;
}

__global__ void residual_add_bf16_kernel(hip_bfloat16* __restrict__ x,
                                         const hip_bfloat16* __restrict__ mixer_out,
                                         const float* __restrict__ table,
                                         const int32_t* __restrict__ token_rows,
                                         int T, int H, int table_stride) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * H;
    if (idx >= total) return;
    float xv = bf16_to_f32(x[idx]);
    float mv = bf16_to_f32(mixer_out[idx]);
    if (table != nullptr) {
        int t = static_cast<int>(idx / static_cast<size_t>(H));
        int d = static_cast<int>(idx % static_cast<size_t>(H));
        float g = table[static_cast<size_t>(token_rows[t]) * table_stride + 2 * H + d];
        x[idx] = f32_to_bf16(fmaf(mv, g, xv));
    } else {
        x[idx] = f32_to_bf16(xv + mv);
    }
}

__global__ void relu2_inplace_bf16_vec8_kernel(hip_bfloat16* __restrict__ x, size_t n8) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n8) return;
    uint4 v = reinterpret_cast<uint4*>(x)[idx];
    hip_bfloat16* xb = reinterpret_cast<hip_bfloat16*>(&v);
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        float f = bf16_to_f32(xb[u]);
        xb[u] = f32_to_bf16((f > 0.0f) ? (f * f) : 0.0f);
    }
    reinterpret_cast<uint4*>(x)[idx] = v;
}

__global__ void relu2_inplace_bf16_kernel(hip_bfloat16* __restrict__ x, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = bf16_to_f32(x[idx]);
        float r = (v > 0.0f) ? (v * v) : 0.0f;
        x[idx] = f32_to_bf16(r);
    }
}

// -----------------------------------------------------------------------------
// 3. Loop Entry Seam & Fused State Update + Exit Seam
// -----------------------------------------------------------------------------

__global__ void loop_entry_seam_bf16_kernel(const hip_bfloat16* __restrict__ state,
                                            const hip_bfloat16* __restrict__ input_h,
                                            const hip_bfloat16* __restrict__ entry_norm_w,
                                            const float* __restrict__ seam_table,
                                            const int32_t* __restrict__ token_rows,
                                            hip_bfloat16* __restrict__ loop_input_out,
                                            hip_bfloat16* __restrict__ x_out,
                                            int T, int H, float eps, int loop) {
    int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const size_t off = static_cast<size_t>(t) * H;
    const hip_bfloat16* st = state + off;
    const hip_bfloat16* ih = input_h + off;
    hip_bfloat16* li = loop_input_out + off;
    hip_bfloat16* xo = x_out + off;

    if (loop == 0) {
        for (int d = static_cast<int>(threadIdx.x); d < H; d += static_cast<int>(blockDim.x)) {
            hip_bfloat16 sum = f32_to_bf16(bf16_to_f32(st[d]) + bf16_to_f32(ih[d]));
            li[d] = sum;
            xo[d] = sum;
        }
        return;
    }

    __shared__ float s_sum[8];
    float local = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < H; d += static_cast<int>(blockDim.x)) {
        // Match BF16 loop_input = state + input_h semantics
        hip_bfloat16 sum_bf16 = f32_to_bf16(bf16_to_f32(st[d]) + bf16_to_f32(ih[d]));
        li[d] = sum_bf16;
        float v = bf16_to_f32(sum_bf16);
        local = fmaf(v, v, local);
    }
    local = wave32_sum(local);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) s_sum[wid] = local;
    __syncthreads();

    if (wid == 0) {
        float total = (lane < 8) ? s_sum[lane] : 0.0f;
        total = wave32_sum(total);
        if (lane == 0) s_sum[0] = rsqrtf(total / static_cast<float>(H) + eps);
    }
    __syncthreads();
    float rstd = s_sum[0];

    const float* srow = seam_table + static_cast<size_t>(token_rows[t]) * (4 * H);
    const float* entry_scale = srow;
    const float* entry_shift = srow + H;
    const float* input_mix = srow + 3 * H;

    for (int d = static_cast<int>(threadIdx.x); d < H; d += static_cast<int>(blockDim.x)) {
        float normed = bf16_to_f32(li[d]) * rstd * bf16_to_f32(entry_norm_w[d]);
        float val = fmaf(entry_scale[d], normed, entry_shift[d]);
        val = fmaf(input_mix[d], bf16_to_f32(ih[d]), val);
        xo[d] = f32_to_bf16(val);
    }
}

__global__ void state_update_exit_bf16_kernel(hip_bfloat16* __restrict__ state,
                                              const hip_bfloat16* __restrict__ x,
                                              const hip_bfloat16* __restrict__ proj_logits,
                                              const hip_bfloat16* __restrict__ base_alpha_raw,
                                              const float* __restrict__ seam_table,
                                              const int32_t* __restrict__ token_rows,
                                              const int32_t* __restrict__ loop_counts,
                                              int T, int H, int loop) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * H;
    if (idx >= total) return;
    int t = static_cast<int>(idx / static_cast<size_t>(H));
    if (loop_counts[t] <= loop) return; // Inactive token keeps its state unchanged!

    int d = static_cast<int>(idx % static_cast<size_t>(H));
    float st = bf16_to_f32(state[idx]);
    float xt = bf16_to_f32(x[idx]);
    float lg = bf16_to_f32(proj_logits[idx]);
    float alpha = bf16_to_f32(base_alpha_raw[d]);
    float beta = sigmoid_f32(lg) * softplus_f32(alpha);
    float new_state = st + beta * (xt - st);
    float exit_gate = seam_table[static_cast<size_t>(token_rows[t]) * (4 * H) + 2 * H + d];
    float out = st + exit_gate * (new_state - st);
    state[idx] = f32_to_bf16(out);
}

// -----------------------------------------------------------------------------
// 4. GDP Causal Conv1d (k=4, no bias) + SiLU
// -----------------------------------------------------------------------------

__global__ void gdp_causal_conv1d_silu_kernel(const hip_bfloat16* __restrict__ in_proj_out,
                                              int in_proj_stride,
                                              int conv_col_offset,
                                              const hip_bfloat16* __restrict__ conv_weight,
                                              hip_bfloat16* __restrict__ conv_state,
                                              hip_bfloat16* __restrict__ conv_out,
                                              hip_bfloat16* __restrict__ step_conv_out,
                                              const int32_t* __restrict__ seq_starts,
                                              const int32_t* __restrict__ state_slots,
                                              const uint8_t* __restrict__ has_initial_state,
                                              int num_seqs, int conv_dim) {
    int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    int s = static_cast<int>(blockIdx.y);
    if (s >= num_seqs || c >= conv_dim) return;

    int bos = seq_starts[s];
    int eos = seq_starts[s + 1];
    if (bos >= eos) return;

    int slot = state_slots[s];
    hip_bfloat16* st_ptr = conv_state + (static_cast<size_t>(slot) * conv_dim + c) * 3;

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    if (has_initial_state[s]) {
        w0 = bf16_to_f32(st_ptr[0]);
        w1 = bf16_to_f32(st_ptr[1]);
        w2 = bf16_to_f32(st_ptr[2]);
    }

    const hip_bfloat16* cw = conv_weight + static_cast<size_t>(c) * 4;
    float cw0 = bf16_to_f32(cw[0]);
    float cw1 = bf16_to_f32(cw[1]);
    float cw2 = bf16_to_f32(cw[2]);
    float cw3 = bf16_to_f32(cw[3]);

    for (int tok = bos; tok < eos; ++tok) {
        float x_cur = bf16_to_f32(in_proj_out[static_cast<size_t>(tok) * in_proj_stride + conv_col_offset + c]);
        float acc = w0 * cw0 + w1 * cw1 + w2 * cw2 + x_cur * cw3;
        conv_out[static_cast<size_t>(tok) * conv_dim + c] = f32_to_bf16(silu_f32(acc));
        w0 = w1;
        w1 = w2;
        w2 = x_cur;
        if (step_conv_out != nullptr && s == 0 && (tok + 1 < eos)) {
            hip_bfloat16* sp = step_conv_out + (static_cast<size_t>(tok - bos) * conv_dim + c) * 3;
            sp[0] = f32_to_bf16(w0);
            sp[1] = f32_to_bf16(w1);
            sp[2] = f32_to_bf16(w2);
        }
    }

    st_ptr[0] = f32_to_bf16(w0);
    st_ptr[1] = f32_to_bf16(w1);
    st_ptr[2] = f32_to_bf16(w2);
}

// 2D Parallel 128-bit Coalesced Causal Conv1d + SiLU for Prefill (1.91x faster, ~203 GB/s!).
// Read-only on conv_state (race-free for any has_initial_state & multi-seq); state update runs right after.
template <int BT = 32>
__global__ void __launch_bounds__(128) gdp_causal_conv1d_silu_prefill_u4_kernel(
    const hip_bfloat16* __restrict__ in_proj_out,
    int in_proj_stride, int conv_col_offset,
    const hip_bfloat16* __restrict__ conv_weight,
    const hip_bfloat16* __restrict__ conv_state,
    hip_bfloat16* __restrict__ conv_out,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ state_slots,
    const uint8_t* __restrict__ has_initial_state,
    int num_seqs, int conv_dim) {

    const int c8 = (static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x)) * 8;
    const int tb = static_cast<int>(blockIdx.y);
    const int s  = static_cast<int>(blockIdx.z);
    if (s >= num_seqs || c8 >= conv_dim) return;

    const int bos = seq_starts[s];
    const int eos = seq_starts[s + 1];
    const int t_start = bos + tb * BT;
    if (t_start >= eos) return;
    const int t_end = min(eos, t_start + BT);

    const int slot = state_slots[s];
    const bool has_init = (has_initial_state[s] != 0);

    float cw0[8], cw1[8], cw2[8], cw3[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        uint2 wv = *reinterpret_cast<const uint2*>(conv_weight + static_cast<size_t>(c8 + u) * 4);
        const hip_bfloat16* wb = reinterpret_cast<const hip_bfloat16*>(&wv);
        cw0[u] = bf16_to_f32(wb[0]);
        cw1[u] = bf16_to_f32(wb[1]);
        cw2[u] = bf16_to_f32(wb[2]);
        cw3[u] = bf16_to_f32(wb[3]);
    }

    float w0[8], w1[8], w2[8];
    auto load_in8 = [&](int tok, float dst[8]) {
        uint4 xv = *reinterpret_cast<const uint4*>(
            in_proj_out + static_cast<size_t>(tok) * in_proj_stride + conv_col_offset + c8);
        const hip_bfloat16* xb = reinterpret_cast<const hip_bfloat16*>(&xv);
        #pragma unroll
        for (int u = 0; u < 8; ++u) dst[u] = bf16_to_f32(xb[u]);
    };

    if (t_start >= bos + 3) {
        load_in8(t_start - 3, w0);
        load_in8(t_start - 2, w1);
        load_in8(t_start - 1, w2);
    } else {
        const hip_bfloat16* st_base = conv_state + static_cast<size_t>(slot) * conv_dim * 3;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const hip_bfloat16* sp = st_base + static_cast<size_t>(c8 + u) * 3;
            w0[u] = has_init ? bf16_to_f32(sp[0]) : 0.0f;
            w1[u] = has_init ? bf16_to_f32(sp[1]) : 0.0f;
            w2[u] = has_init ? bf16_to_f32(sp[2]) : 0.0f;
        }
        for (int tok = bos; tok < t_start; ++tok) {
            float tmp[8];
            load_in8(tok, tmp);
            #pragma unroll
            for (int u = 0; u < 8; ++u) { w0[u] = w1[u]; w1[u] = w2[u]; w2[u] = tmp[u]; }
        }
    }

    for (int tok = t_start; tok < t_end; ++tok) {
        uint4 xv = *reinterpret_cast<const uint4*>(
            in_proj_out + static_cast<size_t>(tok) * in_proj_stride + conv_col_offset + c8);
        const hip_bfloat16* xb = reinterpret_cast<const hip_bfloat16*>(&xv);
        uint4 ov;
        hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&ov);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            float x_cur = bf16_to_f32(xb[u]);
            float acc = fmaf(w0[u], cw0[u], fmaf(w1[u], cw1[u], fmaf(w2[u], cw2[u], x_cur * cw3[u])));
            ob[u] = f32_to_bf16(silu_f32(acc));
            w0[u] = w1[u]; w1[u] = w2[u]; w2[u] = x_cur;
        }
        *reinterpret_cast<uint4*>(conv_out + static_cast<size_t>(tok) * conv_dim + c8) = ov;
    }
}

// Race-free 2-microsecond epilogue: save final 3 input tokens into conv_state[slot, c, 0..2].
__global__ void gdp_causal_conv1d_save_state_kernel(
    const hip_bfloat16* __restrict__ in_proj_out,
    int in_proj_stride, int conv_col_offset,
    hip_bfloat16* __restrict__ conv_state,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ state_slots,
    const uint8_t* __restrict__ has_initial_state,
    int num_seqs, int conv_dim) {
    int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    int s = static_cast<int>(blockIdx.y);
    if (s >= num_seqs || c >= conv_dim) return;
    int bos = seq_starts[s];
    int eos = seq_starts[s + 1];
    int len = eos - bos;
    if (len <= 0) return;

    int slot = state_slots[s];
    hip_bfloat16* st_ptr = conv_state + (static_cast<size_t>(slot) * conv_dim + c) * 3;
    hip_bfloat16 z = f32_to_bf16(0.0f);
    if (len >= 3) {
        st_ptr[0] = in_proj_out[static_cast<size_t>(eos - 3) * in_proj_stride + conv_col_offset + c];
        st_ptr[1] = in_proj_out[static_cast<size_t>(eos - 2) * in_proj_stride + conv_col_offset + c];
        st_ptr[2] = in_proj_out[static_cast<size_t>(eos - 1) * in_proj_stride + conv_col_offset + c];
    } else {
        hip_bfloat16 w0 = has_initial_state[s] ? st_ptr[0] : z;
        hip_bfloat16 w1 = has_initial_state[s] ? st_ptr[1] : z;
        hip_bfloat16 w2 = has_initial_state[s] ? st_ptr[2] : z;
        for (int tok = bos; tok < eos; ++tok) {
            hip_bfloat16 xc = in_proj_out[static_cast<size_t>(tok) * in_proj_stride + conv_col_offset + c];
            w0 = w1; w1 = w2; w2 = xc;
        }
        st_ptr[0] = w0; st_ptr[1] = w1; st_ptr[2] = w2;
    }
}

// -----------------------------------------------------------------------------
// 5. Wave32 1-Pass Householder m=3 Gated DeltaProduct (head_v_dim=32, head_k_dim=64)
// -----------------------------------------------------------------------------

__global__ void gdp_wave32_fused_kernel(const hip_bfloat16* __restrict__ conv_out,
                                        const hip_bfloat16* __restrict__ in_proj_out,
                                        int in_proj_stride,
                                        int b_col_offset,
                                        int a_col_offset,
                                        const hip_bfloat16* __restrict__ A_log,
                                        const hip_bfloat16* __restrict__ dt_bias,
                                        float* __restrict__ ssm_state,
                                        hip_bfloat16* __restrict__ out,
                                        float* __restrict__ step_ssm_out,
                                        const int32_t* __restrict__ seq_starts,
                                        const int32_t* __restrict__ state_slots,
                                        const uint8_t* __restrict__ has_initial_state,
                                        int num_seqs,
                                        int HV, int H, int V, int K, int M) {
    // 1 Wave32 (32 lanes) per (seq, hv). lane == v_idx in 0..31.
    const int i_nh = static_cast<int>(blockIdx.x);
    const int seq = i_nh / HV;
    const int hv = i_nh % HV;
    if (seq >= num_seqs) return;

    const int lane = static_cast<int>(threadIdx.x); // 0..31 == v_idx
    const int kh = hv / (HV / H);                   // key group 0..7
    const int bos = seq_starts[seq];
    const int eos = seq_starts[seq + 1];
    if (bos >= eos) return;

    const int slot = state_slots[seq];
    const int vdim = HV * V; // 3072
    const int kdim = H * K;  // 512
    const int conv_dim = M * vdim + (M + 1) * kdim; // 11264
    const float q_scale = rsqrtf(static_cast<float>(K)); // 0.125f

    float* h_ptr = ssm_state + ((static_cast<size_t>(slot) * HV + hv) * V + lane) * K;

    float h[64];
    if (has_initial_state[seq]) {
        #pragma unroll
        for (int j = 0; j < 64; ++j) h[j] = h_ptr[j];
    } else {
        #pragma unroll
        for (int j = 0; j < 64; ++j) h[j] = 0.0f;
    }

    const float neg_A = -expf(bf16_to_f32(A_log[hv]));
    const float dt_b = bf16_to_f32(dt_bias[hv]);

    __shared__ float s_kq[64];

    for (int tok = bos; tok < eos; ++tok) {
        const hip_bfloat16* co = conv_out + static_cast<size_t>(tok) * conv_dim;
        const hip_bfloat16* ip = in_proj_out + static_cast<size_t>(tok) * in_proj_stride;

        // 1) Decay applied once on sub-step 0
        float a_val = bf16_to_f32(ip[a_col_offset + hv]);
        float g_val = neg_A * softplus_f32(a_val + dt_b);
        float decay = expf(g_val);
        #pragma unroll
        for (int j = 0; j < 64; ++j) h[j] *= decay;

        // 2) M Householder / Delta-rule updates (m=3)
        for (int s = 0; s < M; ++s) {
            const hip_bfloat16* k_src = co + M * vdim + s * kdim + kh * K;
            float k0 = bf16_to_f32(k_src[lane]);
            float k1 = bf16_to_f32(k_src[lane + 32]);
            float k_ss = wave32_sum(k0 * k0 + k1 * k1);
            float k_inv = rsqrtf(k_ss + 1e-6f);
            s_kq[lane] = k0 * k_inv;
            s_kq[lane + 32] = k1 * k_inv;
            __syncthreads();

            float v_val = bf16_to_f32(co[s * vdim + hv * V + lane]);
            float beta_val = sigmoid_f32(bf16_to_f32(ip[b_col_offset + s * HV + hv]));

            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 64; ++j) {
                dot = fmaf(h[j], s_kq[j], dot);
            }
            float delta = (v_val - dot) * beta_val;
            #pragma unroll
            for (int j = 0; j < 64; ++j) {
                h[j] = fmaf(delta, s_kq[j], h[j]);
            }
        }

        // 3) Readout with L2-normalized, scaled query
        const hip_bfloat16* q_src = co + M * vdim + M * kdim + kh * K;
        float q0 = bf16_to_f32(q_src[lane]);
        float q1 = bf16_to_f32(q_src[lane + 32]);
        float q_ss = wave32_sum(q0 * q0 + q1 * q1);
        float q_inv = rsqrtf(q_ss + 1e-6f) * q_scale;
        s_kq[lane] = q0 * q_inv;
        s_kq[lane + 32] = q1 * q_inv;
        __syncthreads();

        float o_val = 0.0f;
        #pragma unroll
        for (int j = 0; j < 64; ++j) {
            o_val = fmaf(h[j], s_kq[j], o_val);
        }
        out[static_cast<size_t>(tok) * vdim + hv * V + lane] = f32_to_bf16(o_val);

        if (step_ssm_out != nullptr && seq == 0 && (tok + 1 < eos)) {
            float* sh = step_ssm_out + ((static_cast<size_t>(tok - bos) * HV + hv) * V + lane) * K;
            #pragma unroll
            for (int j = 0; j < 64; j += 4) {
                *reinterpret_cast<float4*>(sh + j) = make_float4(h[j], h[j + 1], h[j + 2], h[j + 3]);
            }
        }
    }

    // Store final state once
    #pragma unroll
    for (int j = 0; j < 64; j += 4) {
        *reinterpret_cast<float4*>(h_ptr + j) = make_float4(h[j], h[j + 1], h[j + 2], h[j + 3]);
    }
}

__global__ void memcpy_batch_u4_kernel(void* const* __restrict__ dst_bases, size_t dst_byte_off,
                                       const void* const* __restrict__ src_bases, size_t src_byte_off,
                                       size_t count_u4, int num_layers) {
    int l = static_cast<int>(blockIdx.y);
    if (l >= num_layers) return;
    uint4* dst = reinterpret_cast<uint4*>(static_cast<uint8_t*>(dst_bases[l]) + dst_byte_off);
    const uint4* src = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(src_bases[l]) + src_byte_off);
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < count_u4; i += stride) {
        dst[i] = src[i];
    }
}

// Packed 8-Wave32 (256-thread) Register-Resident GDP Prefill Kernel:
// Step 1 (gdp_prep_pack_f32_kernel): pre-normalizes K[3] & Q (FP32 exact) ONCE per key head
//        (H=8 vs HV=96 -> 12x fewer loads/L2-norms) and pre-computes (beta0, beta1, beta2, decay)
//        into contiguous [HK, T, 4, 64] and [HV, T] float4 arrays (~0.20 ms/layer at 4K).
// Step 2 (gdp_prefill_8w_packed_kernel): 96 blocks x 8 Wave32s = 768 waves (4.8 waves/SIMD32!),
//        each lane holds ONLY 8 FP32 state elements (h0..h7, 62 VGPRs, 0 spills, 9.6 KB LDS).
//        Prefetches BC=8 tokens in coalesced float4/uint4 bursts, cutting 4K GDP core ~3.2x!
__global__ void __launch_bounds__(256) gdp_prep_pack_f32_kernel(
    const hip_bfloat16* __restrict__ conv_out,
    const hip_bfloat16* __restrict__ in_proj_out,
    int in_proj_stride, int b_col_offset, int a_col_offset,
    const hip_bfloat16* __restrict__ A_log,
    const hip_bfloat16* __restrict__ dt_bias,
    float* __restrict__ kq_pack,   // [HK, T, 4, 64] FP32
    float4* __restrict__ ba_pack,  // [HV, T] float4(beta0, beta1, beta2, decay)
    int T, int HV, int HK, int M) {

    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int wid = tid >> 5;                      // 0..7 == kh
    const int lane = tid & 31;

    const int vdim = HV * 32;
    const int kdim = HK * 64;
    const int conv_dim = M * vdim + (M + 1) * kdim;
    const hip_bfloat16* co = conv_out + static_cast<size_t>(t) * conv_dim + M * vdim;

    if (wid < HK) {
        float* dst_base = kq_pack + (static_cast<size_t>(wid) * T + t) * (M + 1) * 64;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s <= M) {
                const hip_bfloat16* src = co + s * kdim + wid * 64;
                float x0 = bf16_to_f32(src[lane]);
                float x1 = bf16_to_f32(src[lane + 32]);
                float inv = rsqrtf(wave32_sum(x0 * x0 + x1 * x1) + 1e-6f);
                if (s == M) inv *= 0.125f;
                dst_base[s * 64 + lane]      = x0 * inv;
                dst_base[s * 64 + lane + 32] = x1 * inv;
            }
        }
    }

    if (tid < HV) {
        const hip_bfloat16* ip = in_proj_out + static_cast<size_t>(t) * in_proj_stride;
        float b0 = sigmoid_f32(bf16_to_f32(ip[b_col_offset + 0 * HV + tid]));
        float b1 = sigmoid_f32(bf16_to_f32(ip[b_col_offset + 1 * HV + tid]));
        float b2 = sigmoid_f32(bf16_to_f32(ip[b_col_offset + 2 * HV + tid]));
        float neg_A = -__expf(bf16_to_f32(A_log[tid]));
        float dec = __expf(neg_A * softplus_f32(bf16_to_f32(ip[a_col_offset + tid]) + bf16_to_f32(dt_bias[tid])));
        ba_pack[static_cast<size_t>(tid) * T + t] = make_float4(b0, b1, b2, dec);
    }
}

template <int BC>
__global__ void __launch_bounds__(256) gdp_prefill_8w_packed_kernel(
    const hip_bfloat16* __restrict__ conv_out,
    const float* __restrict__ kq_pack,   // [HK, T, 4, 64]
    const float4* __restrict__ ba_pack,  // [HV, T]
    float* __restrict__ ssm_state,
    hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ state_slots,
    const uint8_t* __restrict__ has_initial_state,
    int num_seqs, int T, int HV, int HK, int M) {

    const int hv = static_cast<int>(blockIdx.x);
    const int seq = static_cast<int>(blockIdx.y);
    if (hv >= HV || seq >= num_seqs) return;

    const int bos = seq_starts[seq];
    const int eos = seq_starts[seq + 1];
    if (bos >= eos) return;

    const int kh = hv / (HV / HK);
    const int slot = state_slots[seq];

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int wid = tid >> 5;                      // 0..7 == v_blk (V_PER_BLK=4, K_SPLITS=8, K_PER_LANE=8)
    const int lane = tid & 31;
    const int v_local = lane & 3;
    const int kq = lane >> 2;                      // 0..7
    const int v_idx = wid * 4 + v_local;
    const int k_base = kq * 8;

    const int vdim = HV * 32;
    const int kdim = HK * 64;
    const int conv_dim = M * vdim + (M + 1) * kdim;

    __shared__ __align__(16) float s_kq[BC][4][64];        // BC=16 -> 16 KB
    __shared__ __align__(16) hip_bfloat16 s_v[BC][3][32];  // BC=16 -> 3 KB
    __shared__ __align__(16) hip_bfloat16 s_out[BC][32];   // BC=16 -> 1 KB (coalesced uint4 store!)
    __shared__ float4 s_ba[BC];

    float* h_ptr = ssm_state + ((static_cast<size_t>(slot) * HV + hv) * 32 + v_idx) * 64 + k_base;
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
    float h4 = 0.0f, h5 = 0.0f, h6 = 0.0f, h7 = 0.0f;
    if (has_initial_state[seq]) {
        float4 p0 = *reinterpret_cast<const float4*>(h_ptr + 0);
        float4 p1 = *reinterpret_cast<const float4*>(h_ptr + 4);
        h0 = p0.x; h1 = p0.y; h2 = p0.z; h3 = p0.w;
        h4 = p1.x; h5 = p1.y; h6 = p1.z; h7 = p1.w;
    }

    const float* kq_base = kq_pack + static_cast<size_t>(kh) * T * 256;
    const float4* ba_base = ba_pack + static_cast<size_t>(hv) * T;

    for (int t0 = bos; t0 < eos; t0 += BC) {
        const int tc = min(BC, eos - t0);
        const int total_f4 = tc * 64;
        const float4* kq_src4 = reinterpret_cast<const float4*>(kq_base + static_cast<size_t>(t0) * 256);
        float4* kq_dst4 = reinterpret_cast<float4*>(&s_kq[0][0][0]);
        for (int idx = tid; idx < BC * 64; idx += 256) {
            if (idx < total_f4) kq_dst4[idx] = kq_src4[idx];
        }
        const int total_v4 = tc * 12;
        for (int idx = tid; idx < BC * 12; idx += 256) {
            if (idx < total_v4) {
                int c = idx / 12;
                int rem = idx % 12;
                int s = rem >> 2;
                int v8 = (rem & 3) << 3;
                *reinterpret_cast<uint4*>(&s_v[c][s][v8]) =
                    *reinterpret_cast<const uint4*>(conv_out + static_cast<size_t>(t0 + c) * conv_dim + s * vdim + hv * 32 + v8);
            }
        }
        if (tid < tc) s_ba[tid] = ba_base[t0 + tid];
        __syncthreads();

        for (int c = 0; c < tc; ++c) {
            float4 ba = s_ba[c];
            float dec = ba.w;
            h0 *= dec; h1 *= dec; h2 *= dec; h3 *= dec;
            h4 *= dec; h5 *= dec; h6 *= dec; h7 *= dec;

            float betas[3] = {ba.x, ba.y, ba.z};
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                float4 ka = *reinterpret_cast<const float4*>(&s_kq[c][s][k_base + 0]);
                float4 kb = *reinterpret_cast<const float4*>(&s_kq[c][s][k_base + 4]);

                float d0 = fmaf(h0, ka.x, h4 * kb.x);
                float d1 = fmaf(h1, ka.y, h5 * kb.y);
                float d2 = fmaf(h2, ka.z, h6 * kb.z);
                float d3 = fmaf(h3, ka.w, h7 * kb.w);
                float dot = (d0 + d1) + (d2 + d3);
                dot += __shfl_xor(dot, 4, 32);
                dot += __shfl_xor(dot, 8, 32);
                dot += __shfl_xor(dot, 16, 32);

                float delta = (bf16_to_f32(s_v[c][s][v_idx]) - dot) * betas[s];
                h0 = fmaf(delta, ka.x, h0); h1 = fmaf(delta, ka.y, h1);
                h2 = fmaf(delta, ka.z, h2); h3 = fmaf(delta, ka.w, h3);
                h4 = fmaf(delta, kb.x, h4); h5 = fmaf(delta, kb.y, h5);
                h6 = fmaf(delta, kb.z, h6); h7 = fmaf(delta, kb.w, h7);
            }

            float4 qa = *reinterpret_cast<const float4*>(&s_kq[c][3][k_base + 0]);
            float4 qb = *reinterpret_cast<const float4*>(&s_kq[c][3][k_base + 4]);
            float o0 = fmaf(h0, qa.x, h4 * qb.x);
            float o1 = fmaf(h1, qa.y, h5 * qb.y);
            float o2 = fmaf(h2, qa.z, h6 * qb.z);
            float o3 = fmaf(h3, qa.w, h7 * qb.w);
            float o_val = (o0 + o1) + (o2 + o3);
            o_val += __shfl_xor(o_val, 4, 32);
            o_val += __shfl_xor(o_val, 8, 32);
            o_val += __shfl_xor(o_val, 16, 32);
            if (kq == 0) {
                s_out[c][v_idx] = f32_to_bf16(o_val);
            }
        }
        __syncthreads();
        for (int idx = tid; idx < tc * 4; idx += 256) {
            int c = idx >> 2;
            int v8 = (idx & 3) << 3;
            *reinterpret_cast<uint4*>(out + static_cast<size_t>(t0 + c) * vdim + hv * 32 + v8) =
                *reinterpret_cast<const uint4*>(&s_out[c][v8]);
        }
        __syncthreads();
    }

    *reinterpret_cast<float4*>(h_ptr + 0) = make_float4(h0, h1, h2, h3);
    *reinterpret_cast<float4*>(h_ptr + 4) = make_float4(h4, h5, h6, h7);
}

// -----------------------------------------------------------------------------
// 6. Gated Group RMSNorm (norm_before_gate=False, group_size=384)
// -----------------------------------------------------------------------------

__global__ void gdp_gated_group_rmsnorm_kernel(const hip_bfloat16* __restrict__ x,
                                               const hip_bfloat16* __restrict__ z_base,
                                               int z_stride,
                                               const hip_bfloat16* __restrict__ weight,
                                               hip_bfloat16* __restrict__ out,
                                               int T, int value_dim, int group_size, float eps) {
    int t = static_cast<int>(blockIdx.x);
    int g = static_cast<int>(blockIdx.y);
    if (t >= T) return;

    int col0 = g * group_size;
    const hip_bfloat16* xr = x + static_cast<size_t>(t) * value_dim + col0;
    const hip_bfloat16* zr = z_base + static_cast<size_t>(t) * z_stride + col0;
    const hip_bfloat16* wr = weight + col0;
    hip_bfloat16* orow = out + static_cast<size_t>(t) * value_dim + col0;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (group_size == 384 && blockDim.x == 64) {
        // Single-pass vectorized: 48 threads x uint4 (8 BF16s) = 384!
        // Computes y = x * silu(z) ONCE and caches y[8] in registers!
        __shared__ float s_sum2[2];
        float yv[8];
        float local = 0.0f;
        if (tid < 48) {
            uint4 vx = reinterpret_cast<const uint4*>(xr)[tid];
            uint4 vz = reinterpret_cast<const uint4*>(zr)[tid];
            const hip_bfloat16* xb = reinterpret_cast<const hip_bfloat16*>(&vx);
            const hip_bfloat16* zb = reinterpret_cast<const hip_bfloat16*>(&vz);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float y = bf16_to_f32(xb[u]) * silu_f32(bf16_to_f32(zb[u]));
                yv[u] = y;
                local = fmaf(y, y, local);
            }
        }
        local = wave32_sum(local);
        if (lane == 0) s_sum2[wid] = local;
        __syncthreads();
        float rstd = rsqrtf((s_sum2[0] + s_sum2[1]) / 384.0f + eps);
        if (tid < 48) {
            uint4 vw = reinterpret_cast<const uint4*>(wr)[tid];
            const hip_bfloat16* wb = reinterpret_cast<const hip_bfloat16*>(&vw);
            uint4 vo;
            hip_bfloat16* ob = reinterpret_cast<hip_bfloat16*>(&vo);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                ob[u] = f32_to_bf16(yv[u] * rstd * bf16_to_f32(wb[u]));
            }
            reinterpret_cast<uint4*>(orow)[tid] = vo;
        }
        return;
    }

    __shared__ float s_sum[8];
    float local = 0.0f;
    for (int i = tid; i < group_size; i += static_cast<int>(blockDim.x)) {
        float y = bf16_to_f32(xr[i]) * silu_f32(bf16_to_f32(zr[i]));
        local = fmaf(y, y, local);
    }
    local = wave32_sum(local);
    if (lane == 0) s_sum[wid] = local;
    __syncthreads();

    if (wid == 0) {
        int nwaves = static_cast<int>(blockDim.x) >> 5;
        float total = (lane < nwaves) ? s_sum[lane] : 0.0f;
        total = wave32_sum(total);
        if (lane == 0) s_sum[0] = rsqrtf(total / static_cast<float>(group_size) + eps);
    }
    __syncthreads();
    float rstd = s_sum[0];

    for (int i = tid; i < group_size; i += static_cast<int>(blockDim.x)) {
        float y = bf16_to_f32(xr[i]) * silu_f32(bf16_to_f32(zr[i]));
        orow[i] = f32_to_bf16(y * rstd * bf16_to_f32(wr[i]));
    }
}

// -----------------------------------------------------------------------------
// 7. NoPE Full Attention (24Q / 8KV, head_dim=128) + last_loop Stash + Split-K
// -----------------------------------------------------------------------------

__global__ void kv_cache_write_bf16_kernel(const hip_bfloat16* __restrict__ qkv,
                                           int qkv_stride,
                                           int q_dim, int kv_dim,
                                           hip_bfloat16* __restrict__ k_cache,
                                           hip_bfloat16* __restrict__ v_cache,
                                           hip_bfloat16* __restrict__ stash,
                                           const int32_t* __restrict__ token_seq_ids,
                                           const int32_t* __restrict__ token_positions,
                                           const int32_t* __restrict__ state_slots,
                                           const int32_t* __restrict__ loop_counts,
                                           int T, int max_seq_len,
                                           int num_kv_heads, int head_dim,
                                           int loop) {
    int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;

    int seq = token_seq_ids[t];
    int pos = token_positions[t];
    int slot = state_slots[seq];
    const bool active = (stash == nullptr) || (loop_counts == nullptr) || (loop_counts[t] > loop);

    const hip_bfloat16* kv_in = qkv + static_cast<size_t>(t) * qkv_stride + q_dim;
    hip_bfloat16* stash_row = stash ? (stash + static_cast<size_t>(t) * (2 * kv_dim)) : nullptr;

    size_t cache_base = (static_cast<size_t>(slot) * max_seq_len + pos) * kv_dim;
    hip_bfloat16* k_dst = k_cache + cache_base;
    hip_bfloat16* v_dst = v_cache + cache_base;

    if ((kv_dim & 7) == 0 && (q_dim & 7) == 0 && (qkv_stride & 7) == 0) {
        const int kv8 = kv_dim >> 3;
        const uint4* k_in4 = reinterpret_cast<const uint4*>(kv_in);
        const uint4* v_in4 = reinterpret_cast<const uint4*>(kv_in + kv_dim);
        uint4* k_dst4 = reinterpret_cast<uint4*>(k_dst);
        uint4* v_dst4 = reinterpret_cast<uint4*>(v_dst);
        uint4* st_k4 = stash_row ? reinterpret_cast<uint4*>(stash_row) : nullptr;
        uint4* st_v4 = stash_row ? reinterpret_cast<uint4*>(stash_row + kv_dim) : nullptr;
        for (int i = static_cast<int>(threadIdx.x); i < kv8; i += static_cast<int>(blockDim.x)) {
            uint4 kk = active ? k_in4[i] : st_k4[i];
            uint4 vv = active ? v_in4[i] : st_v4[i];
            if (st_k4) { st_k4[i] = kk; st_v4[i] = vv; }
            k_dst4[i] = kk;
            v_dst4[i] = vv;
        }
        return;
    }

    for (int d = static_cast<int>(threadIdx.x); d < kv_dim; d += static_cast<int>(blockDim.x)) {
        hip_bfloat16 kv_k = active ? kv_in[d] : stash_row[d];
        hip_bfloat16 kv_v = active ? kv_in[kv_dim + d] : stash_row[kv_dim + d];
        if (stash_row) {
            stash_row[d] = kv_k;
            stash_row[kv_dim + d] = kv_v;
        }
        k_dst[d] = kv_k;
        v_dst[d] = kv_v;
    }
}

// 3:1 GQA NoPE Attention — 1 block (3 Wave32s = 96 threads) per (token, kv_head, split).
// Each Wave32 handles 1 of the 3 Q heads sharing the same KV head!
// Coalesced uint2 (4 contiguous BF16s = 8B/lane -> 256B/Wave32 = 2 exact 128B cache lines!) + 2x unroll!
__global__ void nope_gqa_splitk_kernel(const hip_bfloat16* __restrict__ qkv,
                                       int qkv_stride,
                                       const hip_bfloat16* __restrict__ k_cache,
                                       const hip_bfloat16* __restrict__ v_cache,
                                       hip_bfloat16* __restrict__ attn_out,
                                       float* __restrict__ splitk_ws,
                                       int num_splits,
                                       const int32_t* __restrict__ token_seq_ids,
                                       const int32_t* __restrict__ token_positions,
                                       const int32_t* __restrict__ state_slots,
                                       int T, int max_seq_len,
                                       int num_q_heads, int num_kv_heads, int head_dim) {
    // Grid: (T * num_kv_heads, num_splits)
    const int t_kvh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int t = t_kvh / num_kv_heads;
    const int kvh = t_kvh % num_kv_heads;
    if (t >= T) return;

    const int gqa_ratio = num_q_heads / num_kv_heads; // 3
    const int q_sub = static_cast<int>(threadIdx.x) >> 5; // 0..2
    const int lane = static_cast<int>(threadIdx.x) & 31;  // 0..31
    if (q_sub >= gqa_ratio) return;
    const int qh = kvh * gqa_ratio + q_sub;

    const int seq = token_seq_ids[t];
    const int pos = token_positions[t];
    const int kv_len = pos + 1;
    const int slot = state_slots[seq];

    const int chunk = (kv_len + num_splits - 1) / num_splits;
    const int s_begin = split * chunk;
    const int s_end = min(kv_len, s_begin + chunk);

    const float scale = rsqrtf(static_cast<float>(head_dim));
    const hip_bfloat16* q_ptr = qkv + static_cast<size_t>(t) * qkv_stride + qh * head_dim;

    uint2 qv = *reinterpret_cast<const uint2*>(q_ptr + lane * 4);
    float q0 = __uint_as_float((qv.x & 0xFFFFu) << 16) * scale;
    float q1 = __uint_as_float(qv.x & 0xFFFF0000u) * scale;
    float q2 = __uint_as_float((qv.y & 0xFFFFu) << 16) * scale;
    float q3 = __uint_as_float(qv.y & 0xFFFF0000u) * scale;

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const size_t kv_dim = static_cast<size_t>(num_kv_heads) * head_dim;
    const size_t slot_base = static_cast<size_t>(slot) * max_seq_len * kv_dim + kvh * head_dim + lane * 4;

    int p = s_begin;
    for (; p + 1 < s_end; p += 2) {
        const size_t off0 = slot_base + static_cast<size_t>(p) * kv_dim;
        const size_t off1 = off0 + kv_dim;
        uint2 k0u = *reinterpret_cast<const uint2*>(k_cache + off0);
        uint2 k1u = *reinterpret_cast<const uint2*>(k_cache + off1);
        uint2 v0u = *reinterpret_cast<const uint2*>(v_cache + off0);
        uint2 v1u = *reinterpret_cast<const uint2*>(v_cache + off1);

        float dot0 = fmaf(q0, __uint_as_float((k0u.x & 0xFFFFu) << 16),
                     fmaf(q1, __uint_as_float(k0u.x & 0xFFFF0000u),
                     fmaf(q2, __uint_as_float((k0u.y & 0xFFFFu) << 16),
                          q3 * __uint_as_float(k0u.y & 0xFFFF0000u))));
        float dot1 = fmaf(q0, __uint_as_float((k1u.x & 0xFFFFu) << 16),
                     fmaf(q1, __uint_as_float(k1u.x & 0xFFFF0000u),
                     fmaf(q2, __uint_as_float((k1u.y & 0xFFFFu) << 16),
                          q3 * __uint_as_float(k1u.y & 0xFFFF0000u))));
        float sc0 = wave32_sum(dot0);
        float sc1 = wave32_sum(dot1);

        float m_new = fmaxf(m_val, fmaxf(sc0, sc1));
        float alpha = (l_val > 0.0f) ? exp2f((m_val - m_new) * kLog2E) : 0.0f;
        float pr0 = exp2f((sc0 - m_new) * kLog2E);
        float pr1 = exp2f((sc1 - m_new) * kLog2E);

        o0 = fmaf(pr1, __uint_as_float((v1u.x & 0xFFFFu) << 16), fmaf(pr0, __uint_as_float((v0u.x & 0xFFFFu) << 16), o0 * alpha));
        o1 = fmaf(pr1, __uint_as_float(v1u.x & 0xFFFF0000u),     fmaf(pr0, __uint_as_float(v0u.x & 0xFFFF0000u),     o1 * alpha));
        o2 = fmaf(pr1, __uint_as_float((v1u.y & 0xFFFFu) << 16), fmaf(pr0, __uint_as_float((v0u.y & 0xFFFFu) << 16), o2 * alpha));
        o3 = fmaf(pr1, __uint_as_float(v1u.y & 0xFFFF0000u),     fmaf(pr0, __uint_as_float(v0u.y & 0xFFFF0000u),     o3 * alpha));
        l_val = l_val * alpha + pr0 + pr1;
        m_val = m_new;
    }
    if (p < s_end) {
        const size_t off0 = slot_base + static_cast<size_t>(p) * kv_dim;
        uint2 k0u = *reinterpret_cast<const uint2*>(k_cache + off0);
        uint2 v0u = *reinterpret_cast<const uint2*>(v_cache + off0);
        float dot0 = fmaf(q0, __uint_as_float((k0u.x & 0xFFFFu) << 16),
                     fmaf(q1, __uint_as_float(k0u.x & 0xFFFF0000u),
                     fmaf(q2, __uint_as_float((k0u.y & 0xFFFFu) << 16),
                          q3 * __uint_as_float(k0u.y & 0xFFFF0000u))));
        float sc0 = wave32_sum(dot0);
        float m_new = fmaxf(m_val, sc0);
        float alpha = (l_val > 0.0f) ? exp2f((m_val - m_new) * kLog2E) : 0.0f;
        float pr0 = exp2f((sc0 - m_new) * kLog2E);
        o0 = fmaf(pr0, __uint_as_float((v0u.x & 0xFFFFu) << 16), o0 * alpha);
        o1 = fmaf(pr0, __uint_as_float(v0u.x & 0xFFFF0000u),     o1 * alpha);
        o2 = fmaf(pr0, __uint_as_float((v0u.y & 0xFFFFu) << 16), o2 * alpha);
        o3 = fmaf(pr0, __uint_as_float(v0u.y & 0xFFFF0000u),     o3 * alpha);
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

// Ultra-fast 12-Wave32 (384t) BF16 FlashAttention-2 (3:1 GQA, head_dim=128, 0-spill):
// - BQ=64 x 3 GQA heads = 192 Q-rows amortizing every BC=64 BF16 K/V load!
// - Zero s_q LDS & zero q_frag VGPRs: Q read from L1D cache; reverse-qt causal scheduling!
// - 2-row paired uint4 V loads -> 32-bit ds_write_b32 XOR-swizzled transpose!
__global__ void __launch_bounds__(384, 1) nope_gqa_prefill_fa2_kernel(
    const hip_bfloat16* __restrict__ qkv,
    int qkv_stride,
    const hip_bfloat16* __restrict__ k_cache,
    const hip_bfloat16* __restrict__ v_cache,
    hip_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ token_positions,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ state_slots,
    int num_seqs, int max_seq_len,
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

    __shared__ __align__(16) union {
        hip_bfloat16 s_k[BC][HD];   // 16 KB (XOR-swizzled)
        hip_bfloat16 s_vT[HD][BC];  // 16 KB (XOR-swizzled)
    } smem_kv;
    __shared__ __align__(16) hip_bfloat16 s_p[3][BQ][BC]; // 24 KB -> 40 KB total
    __shared__ int s_qpos[BQ];

    if (tid < BQ) {
        s_qpos[tid] = (tid < q_count) ? token_positions[bos + q_local0 + tid] : -1;
    }
    __syncthreads();

    int min_pos = s_qpos[0];
    int max_pos = s_qpos[0];
    for (int i = 1; i < q_count; ++i) {
        min_pos = min(min_pos, s_qpos[i]);
        max_pos = max(max_pos, s_qpos[i]);
    }

    const int my_qr = qt_w * 16 + l16;
    const hip_bfloat16* my_q_ptr = (my_qr < q_count)
        ? (qkv + static_cast<size_t>(bos + q_local0 + my_qr) * qkv_stride + qh * HD)
        : nullptr;

    f32x8 o_acc[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) o_acc[dt] = {0, 0, 0, 0, 0, 0, 0, 0};

    float m_row[8], l_row[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_row[i] = -1e30f;
        l_row[i] = 0.0f;
    }

    const size_t kv_dim = static_cast<size_t>(num_kv_heads) * HD;
    const size_t slot_base = static_cast<size_t>(slot) * max_seq_len * kv_dim + kvh * HD;

    for (int kv0 = 0; kv0 <= max_pos; kv0 += BC) {
        const int tile_len = min(BC, max_pos + 1 - kv0);
        const bool full_causal = (kv0 + BC - 1 <= min_pos);

        for (int idx = tid; idx < 1024; idx += NTHR) {
            int row = idx >> 4;
            int c8 = idx & 15;
            int sw_c = (c8 ^ (row & 7)) << 3;
            if (row < tile_len) {
                size_t g_off = slot_base + static_cast<size_t>(kv0 + row) * kv_dim + (c8 << 3);
                *reinterpret_cast<uint4*>(&smem_kv.s_k[row][sw_c]) = *reinterpret_cast<const uint4*>(k_cache + g_off);
            } else {
                *reinterpret_cast<uint4*>(&smem_kv.s_k[row][sw_c]) = uint4{0, 0, 0, 0};
            }
        }
        __syncthreads();

        f32x8 s_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 s_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 s_acc2 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 s_acc3 = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll 2
        for (int kt = 0; kt < 8; ++kt) {
            bf16x16 af = my_q_ptr ? *reinterpret_cast<const bf16x16*>(my_q_ptr + kt * 16) : bf16x16{0};
            int sw_lo = ((kt * 2)     ^ (l16 & 7)) << 3;
            int sw_hi = ((kt * 2 + 1) ^ (l16 & 7)) << 3;
            auto load_k = [&](int kr) {
                uint4 b0 = *reinterpret_cast<const uint4*>(&smem_kv.s_k[kr][sw_lo]);
                uint4 b1 = *reinterpret_cast<const uint4*>(&smem_kv.s_k[kr][sw_hi]);
                uint32_t tmp[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
                return *reinterpret_cast<const bf16x16*>(tmp);
            };
            s_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, load_k(0  + l16), s_acc0);
            s_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, load_k(16 + l16), s_acc1);
            s_acc2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, load_k(32 + l16), s_acc2);
            s_acc3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, load_k(48 + l16), s_acc3);
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();

        for (int idx = tid; idx < 512; idx += NTHR) {
            int rpair = idx >> 4;
            int row0 = rpair << 1;
            int col8 = (idx & 15) << 3;
            int c8 = row0 >> 3;
            int in8 = row0 & 7;
            uint4 vu0 = (row0 < tile_len)
                ? *reinterpret_cast<const uint4*>(v_cache + slot_base + static_cast<size_t>(kv0 + row0) * kv_dim + col8)
                : uint4{0, 0, 0, 0};
            uint4 vu1 = (row0 + 1 < tile_len)
                ? *reinterpret_cast<const uint4*>(v_cache + slot_base + static_cast<size_t>(kv0 + row0 + 1) * kv_dim + col8)
                : uint4{0, 0, 0, 0};
            const uint16_t* b0 = reinterpret_cast<const uint16_t*>(&vu0);
            const uint16_t* b1 = reinterpret_cast<const uint16_t*>(&vu1);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int d = col8 + u;
                int sw_col = ((c8 ^ (d & 7)) << 3) | in8;
                *reinterpret_cast<uint32_t*>(&smem_kv.s_vT[d][sw_col]) =
                    static_cast<uint32_t>(b0[u]) | (static_cast<uint32_t>(b1[u]) << 16);
            }
        }

        #pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            int row = qt_w * 16 + i * 2 + hi;
            int qpos = s_qpos[row];
            float sc0 = s_acc0[i] * q_scale_log2;
            float sc1 = s_acc1[i] * q_scale_log2;
            float sc2 = s_acc2[i] * q_scale_log2;
            float sc3 = s_acc3[i] * q_scale_log2;
            bool v0 = true, v1 = true, v2 = true, v3 = true;
            if (!full_causal) {
                v0 = (l16 < tile_len) && (kv0 + l16 <= qpos);
                v1 = (16 + l16 < tile_len) && (kv0 + 16 + l16 <= qpos);
                v2 = (32 + l16 < tile_len) && (kv0 + 32 + l16 <= qpos);
                v3 = (48 + l16 < tile_len) && (kv0 + 48 + l16 <= qpos);
                if (!v0) sc0 = -1e30f;
                if (!v1) sc1 = -1e30f;
                if (!v2) sc2 = -1e30f;
                if (!v3) sc3 = -1e30f;
            }
            float rm = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
            rm = fmaxf(rm, __shfl_xor(rm, 8, 32));
            rm = fmaxf(rm, __shfl_xor(rm, 4, 32));
            rm = fmaxf(rm, __shfl_xor(rm, 2, 32));
            rm = fmaxf(rm, __shfl_xor(rm, 1, 32));

            float m_new = fmaxf(m_row[i], rm);
            float alpha = (l_row[i] > 0.0f) ? exp2f(m_row[i] - m_new) : 0.0f;
            float p0 = v0 ? exp2f(sc0 - m_new) : 0.0f;
            float p1 = v1 ? exp2f(sc1 - m_new) : 0.0f;
            float p2 = v2 ? exp2f(sc2 - m_new) : 0.0f;
            float p3 = v3 ? exp2f(sc3 - m_new) : 0.0f;
            float ls = (p0 + p1) + (p2 + p3);
            ls += __shfl_xor(ls, 8, 32);
            ls += __shfl_xor(ls, 4, 32);
            ls += __shfl_xor(ls, 2, 32);
            ls += __shfl_xor(ls, 1, 32);

            l_row[i] = l_row[i] * alpha + ls;
            m_row[i] = m_new;
            if (alpha != 1.0f) {
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) o_acc[dt][i] *= alpha;
            }
            int in8 = l16 & 7;
            int c0 = l16 >> 3;
            s_p[q_sub][row][((c0     ^ (row & 7)) << 3) | in8] = f32_to_bf16(p0);
            s_p[q_sub][row][(((c0+2) ^ (row & 7)) << 3) | in8] = f32_to_bf16(p1);
            s_p[q_sub][row][(((c0+4) ^ (row & 7)) << 3) | in8] = f32_to_bf16(p2);
            s_p[q_sub][row][(((c0+6) ^ (row & 7)) << 3) | in8] = f32_to_bf16(p3);
        }
        __syncthreads();

        #pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            int pr = qt_w * 16 + l16;
            int p_lo = ((kt * 2)     ^ (pr & 7)) << 3;
            int p_hi = ((kt * 2 + 1) ^ (pr & 7)) << 3;
            uint4 pv0 = *reinterpret_cast<const uint4*>(&s_p[q_sub][pr][p_lo]);
            uint4 pv1 = *reinterpret_cast<const uint4*>(&s_p[q_sub][pr][p_hi]);
            uint32_t ptmp[8] = {pv0.x, pv0.y, pv0.z, pv0.w, pv1.x, pv1.y, pv1.z, pv1.w};
            bf16x16 pf = *reinterpret_cast<const bf16x16*>(ptmp);

            int v_lo = ((kt * 2)     ^ (l16 & 7)) << 3;
            int v_hi = ((kt * 2 + 1) ^ (l16 & 7)) << 3;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d = dt * 16 + l16;
                uint4 vv0 = *reinterpret_cast<const uint4*>(&smem_kv.s_vT[d][v_lo]);
                uint4 vv1 = *reinterpret_cast<const uint4*>(&smem_kv.s_vT[d][v_hi]);
                uint32_t vtmp[8] = {vv0.x, vv0.y, vv0.z, vv0.w, vv1.x, vv1.y, vv1.z, vv1.w};
                bf16x16 vf = *reinterpret_cast<const bf16x16*>(vtmp);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf, vf, o_acc[dt]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
    }

    // Write normalized output O[64, 128]
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int row = qt_w * 16 + i * 2 + hi;
        if (row < q_count) {
            int tok = bos + q_local0 + row;
            float inv_l = (l_row[i] > 0.0f) ? (1.0f / l_row[i]) : 0.0f;
            hip_bfloat16* dst = attn_out + (static_cast<size_t>(tok) * num_q_heads + qh) * HD;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                dst[dt * 16 + l16] = f32_to_bf16(o_acc[dt][i] * inv_l);
            }
        }
    }
}

__global__ void nope_gqa_splitk_reduce_kernel(const float* __restrict__ splitk_ws,
                                              hip_bfloat16* __restrict__ attn_out,
                                              int T, int num_q_heads, int head_dim, int num_splits) {
    // 1 Wave32 per (t, qh); lane owns 4 contiguous elements [lane*4 .. lane*4+3]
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
        if (ls > 0.0f) {
            m_max = fmaxf(m_max, base[s * ws_stride + 0]);
        }
    }

    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float* ws = base + s * ws_stride;
        float ls = ws[1];
        if (ls > 0.0f) {
            float w = exp2f((ws[0] - m_max) * kLog2E);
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

} // namespace

// -----------------------------------------------------------------------------
// Host launchers
// -----------------------------------------------------------------------------

void launch_bf16_gemv_wave32(const hip_bfloat16* x,
                             const hip_bfloat16* w,
                             hip_bfloat16* y,
                             const hip_bfloat16* bias,
                             int M, int N, int K,
                             float alpha, float beta,
                             hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    dim3 block(128);
    dim3 grid((N + 3) / 4);
    if (M == 1) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_gemv_wave32_kernel<false, 1>),
                           grid, block, 0, stream,
                           x, w, static_cast<void*>(y), bias, M, N, K, alpha, beta);
    } else if (M <= 2) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_gemv_wave32_kernel<false, 2>),
                           grid, block, 0, stream,
                           x, w, static_cast<void*>(y), bias, M, N, K, alpha, beta);
    } else if (M <= 4) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_gemv_wave32_kernel<false, 4>),
                           grid, block, 0, stream,
                           x, w, static_cast<void*>(y), bias, M, N, K, alpha, beta);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_gemv_wave32_kernel<false, 8>),
                           grid, block, 0, stream,
                           x, w, static_cast<void*>(y), bias, M, N, K, alpha, beta);
    }
}

void launch_bf16_to_f32_gemv_wave32(const hip_bfloat16* x,
                                    const hip_bfloat16* w,
                                    float* y_f32,
                                    int M, int N, int K,
                                    hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    dim3 block(128);
    dim3 grid((N + 3) / 4);
    if (M == 1) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_gemv_wave32_kernel<true, 1>),
                           grid, block, 0, stream,
                           x, w, static_cast<void*>(y_f32), nullptr, M, N, K, 1.0f, 0.0f);
    } else if (M <= 4) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_gemv_wave32_kernel<true, 4>),
                           grid, block, 0, stream,
                           x, w, static_cast<void*>(y_f32), nullptr, M, N, K, 1.0f, 0.0f);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_gemv_wave32_kernel<true, 8>),
                           grid, block, 0, stream,
                           x, w, static_cast<void*>(y_f32), nullptr, M, N, K, 1.0f, 0.0f);
    }
}

void launch_bf16_wmma_wave32(const hip_bfloat16* x,
                             const hip_bfloat16* w,
                             hip_bfloat16* y,
                             const hip_bfloat16* bias,
                             int M, int N, int K,
                             float alpha, float beta,
                             hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    dim3 block(128);
    if (M <= 8 && K <= 4096) {
        // BN=16, BK=128 hits ~188-233 GB/s when X fits in L1/L2 (M <= 8, K <= 4096)
        dim3 grid((N + 15) / 16, 1);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_wmma_wave32_kernel<false, 16, 1>),
                           grid, block, 0, stream,
                           x, w, static_cast<void*>(y), bias, M, N, K, alpha, beta);
    } else if (M <= 16) {
        // Streaming BN=32, BK=128 halves X L2 traffic while keeping 256B coalesced W bursts
        dim3 grid((N + 31) / 32, (M + 15) / 16);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_wmma_wave32_kernel<false, 16, 2>),
                           grid, block, 0, stream,
                           x, w, static_cast<void*>(y), bias, M, N, K, alpha, beta);
    } else {
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_wmma_wave32_kernel<false, 32, 2>),
                           grid, block, 0, stream,
                           x, w, static_cast<void*>(y), bias, M, N, K, alpha, beta);
    }
}

void launch_bf16_to_f32_wmma_wave32(const hip_bfloat16* x,
                                    const hip_bfloat16* w,
                                    float* y_f32,
                                    int M, int N, int K,
                                    hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    dim3 block(128);
    if (M <= 8 && K <= 4096) {
        dim3 grid((N + 15) / 16, 1);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_wmma_wave32_kernel<true, 16, 1>),
                           grid, block, 0, stream,
                           x, w, static_cast<void*>(y_f32), nullptr, M, N, K, 1.0f, 0.0f);
    } else if (M <= 16) {
        dim3 grid((N + 31) / 32, (M + 15) / 16);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_wmma_wave32_kernel<true, 16, 2>),
                           grid, block, 0, stream,
                           x, w, static_cast<void*>(y_f32), nullptr, M, N, K, 1.0f, 0.0f);
    } else {
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_wmma_wave32_kernel<true, 32, 2>),
                           grid, block, 0, stream,
                           x, w, static_cast<void*>(y_f32), nullptr, M, N, K, 1.0f, 0.0f);
    }
}

void launch_argmax_f32(const float* logits, int32_t* out_ids,
                       int B, int V, hipStream_t stream,
                       int32_t* nan_flags) {
    if (B <= 0 || V <= 0) return;
    hipLaunchKernelGGL(argmax_f32_kernel, dim3(B), dim3(512), 0, stream,
                       logits, out_ids, nan_flags, B, V);
}

void launch_apply_repetition_penalty_f32(float* logits,
                                         const int32_t* recent_tokens,
                                         const int32_t* recent_offsets,
                                         const float* penalties,
                                         int B, int V,
                                         hipStream_t stream) {
    if (B <= 0 || V <= 0) return;
    hipLaunchKernelGGL(apply_repetition_penalty_f32_kernel, dim3(B), dim3(128), 0, stream,
                       logits, recent_tokens, recent_offsets, penalties, B, V);
}

void launch_sample_logits_f32(const float* logits,
                              int32_t* out_ids,
                              int32_t* nan_flags,
                              const float* temperatures,
                              const int32_t* top_ks,
                              const float* top_ps,
                              const uint64_t* seeds,
                              int B, int V,
                              hipStream_t stream) {
    if (B <= 0 || V <= 0) return;
    hipLaunchKernelGGL(sample_logits_f32_kernel, dim3(B), dim3(512), 0, stream,
                       logits, out_ids, nan_flags, temperatures, top_ks, top_ps, seeds, B, V);
}

void launch_add_bias_bf16(hip_bfloat16* y, const hip_bfloat16* bias,
                          int M, int N, hipStream_t stream) {
    size_t total = static_cast<size_t>(M) * N;
    if (total == 0) return;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    hipLaunchKernelGGL(add_bias_bf16_kernel, dim3(blocks), dim3(threads), 0, stream, y, bias, M, N);
}

void launch_embed_lookup_bf16(const hip_bfloat16* embed,
                              const int32_t* token_ids,
                              hip_bfloat16* out,
                              int T, int hidden_size,
                              hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(embed_lookup_bf16_kernel, dim3(T), dim3(256), 0, stream,
                       embed, token_ids, out, T, hidden_size);
}

void launch_rmsnorm_bf16(const hip_bfloat16* x,
                         const hip_bfloat16* weight,
                         hip_bfloat16* out,
                         int T, int hidden_size, float eps,
                         hipStream_t stream) {
    if (T <= 0) return;
    int threads = (hidden_size == 3072) ? 192 : 256;
    hipLaunchKernelGGL(rmsnorm_bf16_kernel, dim3(T), dim3(threads), 0, stream,
                       x, weight, out, T, hidden_size, eps);
}

void launch_rmsnorm_film_bf16(const hip_bfloat16* x,
                              const hip_bfloat16* weight,
                              const float* sublayer_table,
                              const int32_t* token_rows,
                              hip_bfloat16* out,
                              int T, int hidden_size, int table_stride, float eps,
                              hipStream_t stream) {
    if (T <= 0) return;
    int threads = (hidden_size == 3072) ? 192 : 256;
    hipLaunchKernelGGL(rmsnorm_film_bf16_kernel, dim3(T), dim3(threads), 0, stream,
                       x, weight, sublayer_table, token_rows, out, T, hidden_size, table_stride, eps);
}

void launch_adapter_gate_mul_bf16(hip_bfloat16* h_low,
                                  const float* sublayer_table,
                                  const int32_t* token_rows,
                                  int T, int hidden_size, int rank, int table_stride,
                                  hipStream_t stream) {
    size_t total = static_cast<size_t>(T) * rank;
    if (total == 0) return;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    hipLaunchKernelGGL(adapter_gate_mul_bf16_kernel, dim3(blocks), dim3(threads), 0, stream,
                       h_low, sublayer_table, token_rows, T, hidden_size, rank, table_stride);
}

void launch_residual_add_bf16(hip_bfloat16* x,
                              const hip_bfloat16* mixer_out,
                              const float* sublayer_table,
                              const int32_t* token_rows,
                              int T, int hidden_size, int table_stride,
                              hipStream_t stream) {
    size_t total = static_cast<size_t>(T) * hidden_size;
    if (total == 0) return;
    int threads = 256;
    if ((hidden_size & 7) == 0) {
        size_t total8 = total >> 3;
        int blocks = static_cast<int>((total8 + threads - 1) / threads);
        hipLaunchKernelGGL(residual_add_bf16_vec8_kernel, dim3(blocks), dim3(threads), 0, stream,
                           x, mixer_out, sublayer_table, token_rows, T, hidden_size, table_stride);
    } else {
        int blocks = static_cast<int>((total + threads - 1) / threads);
        hipLaunchKernelGGL(residual_add_bf16_kernel, dim3(blocks), dim3(threads), 0, stream,
                           x, mixer_out, sublayer_table, token_rows, T, hidden_size, table_stride);
    }
}

void launch_residual_add_rmsnorm_bf16(hip_bfloat16* x,
                                      const hip_bfloat16* mixer_out,
                                      const float* prev_table,
                                      const hip_bfloat16* next_norm_w,
                                      const float* next_table,
                                      const int32_t* token_rows,
                                      hip_bfloat16* normed_out,
                                      int T, int hidden_size, int table_stride, float eps,
                                      hipStream_t stream) {
    if (T <= 0) return;
    if (hidden_size == 3072) {
        hipLaunchKernelGGL(residual_add_rmsnorm_bf16_h3072_kernel, dim3(T), dim3(192), 0, stream,
                           x, mixer_out, prev_table, next_norm_w, next_table, token_rows,
                           normed_out, T, table_stride, eps);
        return;
    }
    launch_residual_add_bf16(x, mixer_out, prev_table, token_rows, T, hidden_size, table_stride, stream);
    if (next_table != nullptr) {
        launch_rmsnorm_film_bf16(x, next_norm_w, next_table, token_rows, normed_out,
                                 T, hidden_size, table_stride, eps, stream);
    } else {
        launch_rmsnorm_bf16(x, next_norm_w, normed_out, T, hidden_size, eps, stream);
    }
}

void launch_relu2_inplace_bf16(hip_bfloat16* x, size_t n, hipStream_t stream) {
    if (n == 0) return;
    int threads = 256;
    if ((n & 7) == 0) {
        size_t n8 = n >> 3;
        int blocks = static_cast<int>((n8 + threads - 1) / threads);
        hipLaunchKernelGGL(relu2_inplace_bf16_vec8_kernel, dim3(blocks), dim3(threads), 0, stream, x, n8);
    } else {
        int blocks = static_cast<int>((n + threads - 1) / threads);
        hipLaunchKernelGGL(relu2_inplace_bf16_kernel, dim3(blocks), dim3(threads), 0, stream, x, n);
    }
}

void launch_loop_entry_seam_bf16(const hip_bfloat16* state,
                                 const hip_bfloat16* input_h,
                                 const hip_bfloat16* entry_norm_w,
                                 const float* seam_table,
                                 const int32_t* token_rows,
                                 hip_bfloat16* loop_input_out,
                                 hip_bfloat16* x_out,
                                 int T, int hidden_size, float eps, int loop,
                                 hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(loop_entry_seam_bf16_kernel, dim3(T), dim3(256), 0, stream,
                       state, input_h, entry_norm_w, seam_table, token_rows,
                       loop_input_out, x_out, T, hidden_size, eps, loop);
}

void launch_state_update_exit_bf16(hip_bfloat16* state,
                                   const hip_bfloat16* x,
                                   const hip_bfloat16* proj_logits,
                                   const hip_bfloat16* base_alpha_raw,
                                   const float* seam_table,
                                   const int32_t* token_rows,
                                   const int32_t* loop_counts,
                                   int T, int hidden_size, int loop,
                                   hipStream_t stream) {
    size_t total = static_cast<size_t>(T) * hidden_size;
    if (total == 0) return;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    hipLaunchKernelGGL(state_update_exit_bf16_kernel, dim3(blocks), dim3(threads), 0, stream,
                       state, x, proj_logits, base_alpha_raw, seam_table,
                       token_rows, loop_counts, T, hidden_size, loop);
}

void launch_gdp_causal_conv1d_silu(const hip_bfloat16* in_proj_out,
                                   int in_proj_stride,
                                   int conv_col_offset,
                                   const hip_bfloat16* conv_weight,
                                   hip_bfloat16* conv_state,
                                   hip_bfloat16* conv_out,
                                   const int32_t* seq_starts,
                                   const int32_t* state_slots,
                                   const uint8_t* has_initial_state,
                                   int num_seqs, int conv_dim,
                                   hipStream_t stream,
                                   hip_bfloat16* step_conv_out,
                                   int max_q_len) {
    if (num_seqs <= 0 || conv_dim <= 0) return;
    if (step_conv_out == nullptr && max_q_len >= 64 && (conv_dim % 8) == 0 && (in_proj_stride % 8) == 0 && (conv_col_offset % 8) == 0) {
        dim3 block(128);
        dim3 grid(((conv_dim / 8) + 127) / 128, (max_q_len + 31) / 32, num_seqs);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(gdp_causal_conv1d_silu_prefill_u4_kernel<32>),
                           grid, block, 0, stream,
                           in_proj_out, in_proj_stride, conv_col_offset,
                           conv_weight, conv_state, conv_out,
                           seq_starts, state_slots, has_initial_state,
                           num_seqs, conv_dim);
        hipLaunchKernelGGL(gdp_causal_conv1d_save_state_kernel,
                           dim3((conv_dim + 255) / 256, num_seqs), dim3(256), 0, stream,
                           in_proj_out, in_proj_stride, conv_col_offset,
                           conv_state, seq_starts, state_slots, has_initial_state,
                           num_seqs, conv_dim);
        return;
    }
    dim3 block(256);
    dim3 grid((conv_dim + 255) / 256, num_seqs);
    hipLaunchKernelGGL(gdp_causal_conv1d_silu_kernel, grid, block, 0, stream,
                       in_proj_out, in_proj_stride, conv_col_offset,
                       conv_weight, conv_state, conv_out, step_conv_out,
                       seq_starts, state_slots, has_initial_state,
                       num_seqs, conv_dim);
}

void launch_gdp_wave32_fused(const hip_bfloat16* conv_out,
                             const hip_bfloat16* in_proj_out,
                             int in_proj_stride,
                             int b_col_offset,
                             int a_col_offset,
                             const hip_bfloat16* A_log,
                             const hip_bfloat16* dt_bias,
                             float* ssm_state,
                             hip_bfloat16* out,
                             const int32_t* seq_starts,
                             const int32_t* state_slots,
                             const uint8_t* has_initial_state,
                             int num_seqs, int max_q_len, int total_tokens,
                             int num_v_heads, int num_k_heads,
                             int head_v_dim, int head_k_dim,
                             int num_householder,
                             float* kq_pack_ws,
                             float* ba_pack_ws,
                             hipStream_t stream,
                             float* step_ssm_out) {
    if (num_seqs <= 0) return;

    // For multi-token prefill (not saving per-step verify checkpoints), use packed 8-Wave32 (~3.2x faster!)
    if (step_ssm_out == nullptr && max_q_len >= 8 && total_tokens > 0 &&
        kq_pack_ws != nullptr && ba_pack_ws != nullptr &&
        head_v_dim == 32 && head_k_dim == 64 && num_householder == 3 && num_k_heads <= 8) {
        hipLaunchKernelGGL(gdp_prep_pack_f32_kernel,
                           dim3(total_tokens), dim3(256), 0, stream,
                           conv_out, in_proj_out, in_proj_stride, b_col_offset, a_col_offset,
                           A_log, dt_bias, kq_pack_ws, reinterpret_cast<float4*>(ba_pack_ws),
                           total_tokens, num_v_heads, num_k_heads, num_householder);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(gdp_prefill_8w_packed_kernel<16>),
                           dim3(num_v_heads, num_seqs), dim3(256), 0, stream,
                           conv_out, kq_pack_ws, reinterpret_cast<const float4*>(ba_pack_ws),
                           ssm_state, out, seq_starts, state_slots, has_initial_state,
                           num_seqs, total_tokens, num_v_heads, num_k_heads, num_householder);
        return;
    }

    dim3 grid(num_seqs * num_v_heads);
    hipLaunchKernelGGL(gdp_wave32_fused_kernel, grid, dim3(kWaveSize), 0, stream,
                       conv_out, in_proj_out, in_proj_stride, b_col_offset, a_col_offset,
                       A_log, dt_bias, ssm_state, out, step_ssm_out,
                       seq_starts, state_slots, has_initial_state,
                       num_seqs, num_v_heads, num_k_heads, head_v_dim, head_k_dim, num_householder);
}

void launch_memcpy_batch_u4(void* const* dst_bases, size_t dst_byte_off,
                            const void* const* src_bases, size_t src_byte_off,
                            size_t nbytes, int num_layers, hipStream_t stream) {
    if (num_layers <= 0 || nbytes == 0) return;
    size_t count_u4 = nbytes >> 4;
    int threads = 256;
    int blocks_x = static_cast<int>(std::min<size_t>((count_u4 + threads - 1) / threads, 64));
    hipLaunchKernelGGL(memcpy_batch_u4_kernel, dim3(blocks_x, num_layers), dim3(threads), 0, stream,
                       dst_bases, dst_byte_off, src_bases, src_byte_off, count_u4, num_layers);
}

void launch_gdp_gated_group_rmsnorm(const hip_bfloat16* x,
                                    const hip_bfloat16* z_base,
                                    int z_stride,
                                    const hip_bfloat16* weight,
                                    hip_bfloat16* out,
                                    int T, int value_dim, int group_size, float eps,
                                    hipStream_t stream) {
    if (T <= 0) return;
    int num_groups = value_dim / group_size;
    dim3 grid(T, num_groups);
    dim3 block((group_size == 384) ? 64 : 256);
    hipLaunchKernelGGL(gdp_gated_group_rmsnorm_kernel, grid, block, 0, stream,
                       x, z_base, z_stride, weight, out, T, value_dim, group_size, eps);
}

void launch_kv_cache_write_bf16(const hip_bfloat16* qkv,
                                int qkv_stride,
                                int q_dim, int kv_dim,
                                hip_bfloat16* k_cache,
                                hip_bfloat16* v_cache,
                                hip_bfloat16* stash,
                                const int32_t* token_seq_ids,
                                const int32_t* token_positions,
                                const int32_t* state_slots,
                                const int32_t* loop_counts,
                                int T, int max_seq_len,
                                int num_kv_heads, int head_dim,
                                int loop,
                                hipStream_t stream) {
    if (T <= 0) return;
    int threads = ((kv_dim & 7) == 0 && kv_dim <= 2048) ? 128 : 256;
    hipLaunchKernelGGL(kv_cache_write_bf16_kernel, dim3(T), dim3(threads), 0, stream,
                       qkv, qkv_stride, q_dim, kv_dim, k_cache, v_cache, stash,
                       token_seq_ids, token_positions, state_slots, loop_counts,
                       T, max_seq_len, num_kv_heads, head_dim, loop);
}

void launch_nope_gqa_attention_bf16(const hip_bfloat16* qkv,
                                    int qkv_stride,
                                    const hip_bfloat16* k_cache,
                                    const hip_bfloat16* v_cache,
                                    hip_bfloat16* attn_out,
                                    float* splitk_workspace,
                                    int max_splits,
                                    const int32_t* token_seq_ids,
                                    const int32_t* token_positions,
                                    const int32_t* seq_starts,
                                    const int32_t* state_slots,
                                    int num_seqs, int max_q_len,
                                    int T, int max_seq_len,
                                    int num_q_heads, int num_kv_heads, int head_dim,
                                    hipStream_t stream) {
    if (T <= 0) return;

    // Ultra-fast 12-Wave32 (384t) BF16 FlashAttention-2 3:1 GQA Tiled Prefill (BQ=64, BC=64, 0 spills!)
    if (max_q_len >= 16 && head_dim == 128 && (num_q_heads / num_kv_heads) == 3 && seq_starts != nullptr) {
        dim3 block(384); // 12 Wave32s
        dim3 grid((max_q_len + 63) / 64, num_kv_heads, num_seqs);
        hipLaunchKernelGGL(nope_gqa_prefill_fa2_kernel, grid, block, 0, stream,
                           qkv, qkv_stride, k_cache, v_cache, attn_out,
                           token_positions, seq_starts, state_slots,
                           num_seqs, max_seq_len, num_q_heads, num_kv_heads);
        return;
    }

    // Dynamic Split-K FlashDecoding (scales up to 64 splits for 64K-256K long-context Decode on 40 CUs!)
    int num_splits = 1;
    if (splitk_workspace != nullptr) {
        if (T <= 4 && max_seq_len >= 65536 && max_splits >= 64) {
            num_splits = 64;
        } else if (T <= 4 && max_seq_len >= 16384 && max_splits >= 32) {
            num_splits = 32;
        } else if (T <= 8 && max_splits >= 16) {
            num_splits = 16;
        } else if (T <= 16 && max_splits >= 8) {
            num_splits = 8;
        }
    }

    int gqa_ratio = num_q_heads / num_kv_heads;
    dim3 block(gqa_ratio * kWaveSize); // 3 * 32 = 96 threads
    dim3 grid(T * num_kv_heads, num_splits);
    hipLaunchKernelGGL(nope_gqa_splitk_kernel, grid, block, 0, stream,
                       qkv, qkv_stride, k_cache, v_cache, attn_out,
                       splitk_workspace, num_splits,
                       token_seq_ids, token_positions, state_slots,
                       T, max_seq_len, num_q_heads, num_kv_heads, head_dim);

    if (num_splits > 1) {
        hipLaunchKernelGGL(nope_gqa_splitk_reduce_kernel,
                           dim3(T * num_q_heads), dim3(kWaveSize), 0, stream,
                           splitk_workspace, attn_out, T, num_q_heads, head_dim, num_splits);
    }
}

} // namespace d2s
