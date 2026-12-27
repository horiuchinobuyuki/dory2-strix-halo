#include "d2s/kernels_hip.hpp"

#include <cmath>
#include <cstdint>

namespace d2s {

namespace {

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

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

// Kernel 1: Pre-normalize K (3 sub-steps) and Q (scaled by 1/sqrt(64)=0.125) ONCE per key head (8x vs 96x).
__global__ void gdp_prep_kq_kernel(const hip_bfloat16* __restrict__ conv_out,
                                   hip_bfloat16* __restrict__ k_virt, // [3*T, HK, 64]
                                   hip_bfloat16* __restrict__ q_virt, // [T, HK, 64]
                                   int T, int vdim, int kdim, int HK, int M) {
    const int t = static_cast<int>(blockIdx.x);
    const int kh = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x); // 0..63
    if (t >= T || kh >= HK) return;

    const int conv_dim = M * vdim + (M + 1) * kdim;
    const hip_bfloat16* co = conv_out + static_cast<size_t>(t) * conv_dim;

    __shared__ float s_part[2];
    const int wid = d >> 5;
    const int lane = d & 31;

    auto norm64 = [&](float val) -> float {
        float ss = wave32_sum(val * val);
        if (lane == 0) s_part[wid] = ss;
        __syncthreads();
        float total = s_part[0] + s_part[1];
        __syncthreads();
        return val * rsqrtf(total + 1e-6f);
    };

    for (int s = 0; s < M; ++s) {
        float kv = bf16_to_f32(co[M * vdim + s * kdim + kh * 64 + d]);
        float kn = norm64(kv);
        size_t dst = ((static_cast<size_t>(t) * M + s) * HK + kh) * 64 + d;
        k_virt[dst] = f32_to_bf16(kn);
    }

    float qv = bf16_to_f32(co[M * vdim + M * kdim + kh * 64 + d]);
    float qn = norm64(qv) * 0.125f;
    q_virt[(static_cast<size_t>(t) * HK + kh) * 64 + d] = f32_to_bf16(qn);
}

// Kernel 2: ZERO-SPILL 4-Wave WMMA WY Representation (C = 64 virtual steps).
// Uses RDNA3.5 BF16 WMMA for M = K@K^T, U = A@(beta*V), W = A@(beta*exp(g)*K),
// and LDS-resident row-independent inversion A = (I + M)^{-1} with ZERO register spills!
// Grid: (num_chunks, HV=96), Block: 128 threads (4 Wave32s)
__global__ void __launch_bounds__(128) gdp_chunk_wy_wmma_kernel(
    const hip_bfloat16* __restrict__ conv_out,
    const hip_bfloat16* __restrict__ in_proj_out,
    int in_proj_stride, int b_col_offset, int a_col_offset,
    const hip_bfloat16* __restrict__ A_log,
    const hip_bfloat16* __restrict__ dt_bias,
    const hip_bfloat16* __restrict__ k_virt,
    hip_bfloat16* __restrict__ W_out, // [num_chunks, HV, 64, 64]
    hip_bfloat16* __restrict__ U_out, // [num_chunks, HV, 64, 32]
    float* __restrict__ g_cum_out,    // [num_chunks, HV, 64]
    int T, int HV, int HK, int M) {

    constexpr int C = 64;
    const int chunk = static_cast<int>(blockIdx.x);
    const int hv = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int wid = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int L = T * M;
    const int v_start = chunk * C;
    const int c_len = min(C, L - v_start);
    if (c_len <= 0) return;

    const int kh = hv / (HV / HK);
    const int vdim = HV * 32;
    const int kdim = HK * 64;
    const int conv_dim = M * vdim + (M + 1) * kdim;
    const size_t chunk_hv = static_cast<size_t>(chunk) * HV + hv;

    // Total LDS = 8 + 4 + 16 + 16 + 0.75 = 44.75 KB (<= 64 KB)
    __shared__ hip_bfloat16 s_k[C][64];    // 8 KB: K[64, 64] -> later K_scaled^T[64, 64]
    __shared__ hip_bfloat16 s_vT[32][C];   // 4 KB: V_scaled^T[32, 64]
    __shared__ float        s_M[C][C];     // 16 KB: M[64, 64] -> later s_A_bf16[64][64] (8 KB) + s_k_tmp[64][64] (8 KB)
    __shared__ float        s_A[C][C];     // 16 KB: A = (I + M)^{-1} in FP32
    __shared__ float        s_g[C];
    __shared__ float        s_gcum[C];
    __shared__ float        s_beta[C];

    // 1) Load g, beta, K[64, 64]
    if (tid < C) {
        if (tid < c_len) {
            int vidx = v_start + tid;
            int rt = vidx / M;
            int sub = vidx % M;
            const hip_bfloat16* ip = in_proj_out + static_cast<size_t>(rt) * in_proj_stride;
            float g_val = 0.0f;
            if (sub == 0) {
                float neg_A = -expf(bf16_to_f32(A_log[hv]));
                float dt_b = bf16_to_f32(dt_bias[hv]);
                float a_val = bf16_to_f32(ip[a_col_offset + hv]);
                g_val = neg_A * softplus_f32(a_val + dt_b);
            }
            s_g[tid] = g_val;
            s_beta[tid] = sigmoid_f32(bf16_to_f32(ip[b_col_offset + sub * HV + hv]));
        } else {
            s_g[tid] = 0.0f;
            s_beta[tid] = 0.0f;
        }
    }
    // Load K[64, 64] with all 128 threads (512 uint4s = 4 per thread)
    for (int idx = tid; idx < C * 8; idx += 128) {
        int row = idx >> 3;
        int col8 = (idx & 7) << 3;
        if (row < c_len) {
            const hip_bfloat16* ks = k_virt + (static_cast<size_t>(v_start + row) * HK + kh) * 64 + col8;
            *reinterpret_cast<uint4*>(&s_k[row][col8]) = *reinterpret_cast<const uint4*>(ks);
        } else {
            *reinterpret_cast<uint4*>(&s_k[row][col8]) = uint4{0, 0, 0, 0};
        }
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int r = 0; r < C; ++r) {
            acc += s_g[r];
            s_gcum[r] = acc;
        }
    }
    __syncthreads();

    if (tid < C) g_cum_out[chunk_hv * C + tid] = s_gcum[tid];

    // 2) M = strict_lower(beta * exp(dg) * K @ K^T) using 4-Wave BF16 WMMA!
    //    Wave wid computes M-tile wid (rows wid*16..wid*16+15) across all 4 N-tiles (cols 0..63)
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            bf16x16 af = *reinterpret_cast<const bf16x16*>(&s_k[wid * 16 + l16][kt * 16]);
            bf16x16 bf = *reinterpret_cast<const bf16x16*>(&s_k[nt * 16 + l16][kt * 16]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, acc);
        }
        int col = nt * 16 + l16;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int row = wid * 16 + r * 2 + hi;
            float val = (row < c_len && col < row)
                ? (s_beta[row] * expf(s_gcum[row] - s_gcum[col]) * acc[r])
                : 0.0f;
            s_M[row][col] = val;
        }
    }
    __syncthreads();

    // 3) Row-independent exact inversion A = (I + M)^{-1} in LDS (ZERO register spill!)
    //    Threads 0..63 each invert row i; threads 64..127 load & transpose V_scaled^T[32, 64] in parallel!
    if (tid < C) {
        int i = tid;
        for (int j = 0; j < C; ++j) s_A[i][j] = 0.0f;
        if (i < c_len) {
            s_A[i][i] = 1.0f;
            for (int j = i - 1; j >= 0; --j) {
                float acc = s_M[i][j];
                for (int r = j + 1; r < i; ++r) {
                    acc = fmaf(s_A[i][r], s_M[r][j], acc);
                }
                s_A[i][j] = -acc;
            }
        }
    } else {
        int t2 = tid - 64; // 0..63
        for (int row = t2; row < C; row += 64) {
            if (row < c_len) {
                int vidx = v_start + row;
                int rt = vidx / M;
                int sub = vidx % M;
                float bv = s_beta[row];
                const hip_bfloat16* vs = conv_out + static_cast<size_t>(rt) * conv_dim + sub * vdim + hv * 32;
                #pragma unroll
                for (int v = 0; v < 32; ++v) {
                    s_vT[v][row] = f32_to_bf16(bf16_to_f32(vs[v]) * bv);
                }
            } else {
                #pragma unroll
                for (int v = 0; v < 32; ++v) s_vT[v][row] = f32_to_bf16(0.0f);
            }
        }
    }
    __syncthreads();

    // 4) Pack s_A (FP32) -> s_A_bf16 (reusing first 8 KB of s_M) and transpose scaled K into second 8 KB of s_M!
    hip_bfloat16* s_A_bf16 = reinterpret_cast<hip_bfloat16*>(&s_M[0][0]);       // [64][64]
    hip_bfloat16* s_kT     = reinterpret_cast<hip_bfloat16*>(&s_M[32][0]);      // [64][64]
    for (int idx = tid; idx < C * C; idx += 128) {
        int r = idx >> 6;
        int col = idx & 63;
        s_A_bf16[idx] = f32_to_bf16(s_A[r][col]);
        // K_scaled^T[d, step] = beta[step] * exp(g_cum[step]) * K[step, d]
        float coeff = (col < c_len) ? (s_beta[col] * expf(s_gcum[col])) : 0.0f;
        s_kT[r * C + col] = f32_to_bf16(bf16_to_f32(s_k[col][r]) * coeff);
    }
    __syncthreads();

    // 5) U[64, 32] = A[64, 64] @ (V_scaled^T[32, 64])^T via 4-Wave WMMA!
    hip_bfloat16* u_dst = U_out + chunk_hv * 64 * 32;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            bf16x16 af = *reinterpret_cast<const bf16x16*>(s_A_bf16 + (wid * 16 + l16) * 64 + kt * 16);
            bf16x16 bf = *reinterpret_cast<const bf16x16*>(&s_vT[nt * 16 + l16][kt * 16]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, acc);
        }
        int v_col = nt * 16 + l16;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int row = wid * 16 + r * 2 + hi;
            u_dst[row * 32 + v_col] = f32_to_bf16(acc[r]);
        }
    }

    // 6) W[64, 64] = A[64, 64] @ (K_scaled^T[64, 64])^T via 4-Wave WMMA!
    hip_bfloat16* w_dst = W_out + chunk_hv * 64 * 64;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            bf16x16 af = *reinterpret_cast<const bf16x16*>(s_A_bf16 + (wid * 16 + l16) * 64 + kt * 16);
            bf16x16 bf = *reinterpret_cast<const bf16x16*>(s_kT + (nt * 16 + l16) * 64 + kt * 16);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, acc);
        }
        int k_col = nt * 16 + l16;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int row = wid * 16 + r * 2 + hi;
            w_dst[row * 64 + k_col] = f32_to_bf16(acc[r]);
        }
    }
}

// Kernel 3: WMMA-accelerated inter-chunk state recurrence (64x fewer steps than per-token!)
// Grid: (HV=96), Block: 64 threads (2 Wave32s)
__global__ void __launch_bounds__(64) gdp_chunk_recurrence_wmma_kernel(
    const hip_bfloat16* __restrict__ W_in,
    const hip_bfloat16* __restrict__ U_in,
    const hip_bfloat16* __restrict__ k_virt,
    const float* __restrict__ g_cum_in,
    float* __restrict__ ssm_state_slot,      // [HV, 32, 64]
    uint8_t has_initial_state,
    hip_bfloat16* __restrict__ H_chunks_out, // [num_chunks, HV, 32, 64]
    hip_bfloat16* __restrict__ V_new_out,    // [num_chunks, HV, 64, 32]
    int T, int HV, int HK, int M, int num_chunks) {

    constexpr int C = 64;
    const int hv = static_cast<int>(blockIdx.x);
    if (hv >= HV) return;
    const int kh = hv / (HV / HK);
    const int L = T * M;

    const int tid = static_cast<int>(threadIdx.x); // 0..63
    const int wid = tid >> 5;                      // 0..1
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    __shared__ float        s_S_f32[32][64];   // 8 KB
    __shared__ hip_bfloat16 s_S_bf16[32][64];  // 4 KB
    __shared__ hip_bfloat16 s_matA[64][64];    // 8 KB (W[64,64], then K_decay^T[64,64])
    __shared__ hip_bfloat16 s_VnewT[32][64];   // 4 KB
    __shared__ float        s_gcum[64];

    float* h_global = ssm_state_slot + static_cast<size_t>(hv) * 32 * 64;
    for (int idx = tid; idx < 32 * 64; idx += 64) {
        int r = idx >> 6;
        int col = idx & 63;
        float val = has_initial_state ? h_global[idx] : 0.0f;
        s_S_f32[r][col] = val;
        s_S_bf16[r][col] = f32_to_bf16(val);
    }
    __syncthreads();

    for (int c = 0; c < num_chunks; ++c) {
        const int v_start = c * C;
        const int c_len = min(C, L - v_start);
        const size_t chunk_hv = static_cast<size_t>(c) * HV + hv;

        hip_bfloat16* h_dst = H_chunks_out + chunk_hv * 32 * 64;
        const hip_bfloat16* w_src = W_in + chunk_hv * 64 * 64;
        const hip_bfloat16* u_src = U_in + chunk_hv * 64 * 32;
        hip_bfloat16* vnew_dst = V_new_out + chunk_hv * 64 * 32;

        s_gcum[tid] = g_cum_in[chunk_hv * C + tid];
        for (int idx = tid; idx < 32 * 8; idx += 64) {
            reinterpret_cast<uint4*>(h_dst)[idx] = reinterpret_cast<const uint4*>(&s_S_bf16[0][0])[idx];
        }
        for (int idx = tid; idx < 64 * 8; idx += 64) {
            reinterpret_cast<uint4*>(&s_matA[0][0])[idx] = reinterpret_cast<const uint4*>(w_src)[idx];
        }
        __syncthreads();

        // V_new[64, 32] = U[c] - W[c] @ S^T
        const int v_col = wid * 16 + l16;
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                bf16x16 af = *reinterpret_cast<const bf16x16*>(&s_matA[mt * 16 + l16][kt * 16]);
                bf16x16 bf = *reinterpret_cast<const bf16x16*>(&s_S_bf16[v_col][kt * 16]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, acc);
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int step = mt * 16 + r * 2 + hi;
                float val = (step < c_len)
                    ? (bf16_to_f32(u_src[step * 32 + v_col]) - acc[r])
                    : 0.0f;
                hip_bfloat16 vb = f32_to_bf16(val);
                vnew_dst[step * 32 + v_col] = vb;
                s_VnewT[v_col][step] = vb;
            }
        }
        __syncthreads();

        // K_decay^T[64, 64] in s_matA
        const float g_last = s_gcum[c_len - 1];
        const float chunk_decay = expf(g_last);
        for (int step = 0; step < C; ++step) {
            if (step < c_len) {
                float scale_k = expf(g_last - s_gcum[step]);
                float kv = bf16_to_f32(k_virt[(static_cast<size_t>(v_start + step) * HK + kh) * 64 + tid]);
                s_matA[tid][step] = f32_to_bf16(kv * scale_k);
            } else {
                s_matA[tid][step] = f32_to_bf16(0.0f);
            }
        }
        __syncthreads();

        // S[32, 64] = chunk_decay * S + V_new^T[32, 64] @ (K_decay^T[64, 64])^T
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            const int k_col = nt * 16 + l16;
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                bf16x16 af = *reinterpret_cast<const bf16x16*>(&s_VnewT[wid * 16 + l16][kt * 16]);
                bf16x16 bf = *reinterpret_cast<const bf16x16*>(&s_matA[k_col][kt * 16]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, acc);
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int v_row = wid * 16 + r * 2 + hi;
                float s_upd = fmaf(chunk_decay, s_S_f32[v_row][k_col], acc[r]);
                s_S_f32[v_row][k_col] = s_upd;
                s_S_bf16[v_row][k_col] = f32_to_bf16(s_upd);
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 32 * 64; idx += 64) {
        h_global[idx] = s_S_f32[idx >> 6][idx & 63];
    }
}

// Kernel 4: ZERO-SPILL 4-Wave WMMA Chunk Output Readout!
// Computes Inter = Q @ H^T, QK = causal_exp(Q @ K^T), Intra = QK @ V_new via Wave32 WMMA!
// Grid: (num_chunks, HV=96), Block: 128 threads (4 Wave32s)
__global__ void __launch_bounds__(128) gdp_chunk_output_wmma_kernel(
    const hip_bfloat16* __restrict__ H_chunks, // [num_chunks, HV, 32, 64]
    const hip_bfloat16* __restrict__ V_new,    // [num_chunks, HV, 64, 32]
    const hip_bfloat16* __restrict__ k_virt,   // [3*T, HK, 64]
    const hip_bfloat16* __restrict__ q_virt,   // [T, HK, 64]
    const float* __restrict__ g_cum_in,        // [num_chunks, HV, 64]
    hip_bfloat16* __restrict__ out,            // [T, HV * 32]
    int T, int HV, int HK, int M) {

    constexpr int C = 64;
    const int chunk = static_cast<int>(blockIdx.x);
    const int hv = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int wid = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int L = T * M;
    const int v_start = chunk * C;
    const int c_len = min(C, L - v_start);
    if (c_len <= 0) return;

    const int kh = hv / (HV / HK);
    const size_t chunk_hv = static_cast<size_t>(chunk) * HV + hv;

    // Total LDS = 4 + 4 + 8 + 8 + 8 + 0.25 = 32.25 KB
    __shared__ hip_bfloat16 s_H[32][64];     // 4 KB
    __shared__ hip_bfloat16 s_VnewT[32][64]; // 4 KB (transposed: [v, step])
    __shared__ hip_bfloat16 s_k[64][64];     // 8 KB
    __shared__ hip_bfloat16 s_q[64][64];     // 8 KB (only populated at vidx%3==2)
    __shared__ hip_bfloat16 s_QK[64][64];    // 8 KB
    __shared__ float        s_gcum[64];

    const hip_bfloat16* h_src = H_chunks + chunk_hv * 32 * 64;
    const hip_bfloat16* v_src = V_new + chunk_hv * 64 * 32;

    if (tid < C) s_gcum[tid] = g_cum_in[chunk_hv * C + tid];
    for (int idx = tid; idx < 32 * 8; idx += 128) {
        reinterpret_cast<uint4*>(&s_H[0][0])[idx] = reinterpret_cast<const uint4*>(h_src)[idx];
    }
    for (int idx = tid; idx < 64 * 32; idx += 128) {
        int step = idx >> 5;
        int v = idx & 31;
        s_VnewT[v][step] = (step < c_len) ? v_src[idx] : f32_to_bf16(0.0f);
    }
    for (int idx = tid; idx < 64 * 8; idx += 128) {
        int step = idx >> 3;
        int col8 = (idx & 7) << 3;
        if (step < c_len) {
            int vidx = v_start + step;
            const hip_bfloat16* ks = k_virt + (static_cast<size_t>(vidx) * HK + kh) * 64 + col8;
            *reinterpret_cast<uint4*>(&s_k[step][col8]) = *reinterpret_cast<const uint4*>(ks);
            if ((vidx % M) == (M - 1)) {
                int rt = vidx / M;
                const hip_bfloat16* qs = q_virt + (static_cast<size_t>(rt) * HK + kh) * 64 + col8;
                *reinterpret_cast<uint4*>(&s_q[step][col8]) = *reinterpret_cast<const uint4*>(qs);
            } else {
                *reinterpret_cast<uint4*>(&s_q[step][col8]) = uint4{0, 0, 0, 0};
            }
        } else {
            *reinterpret_cast<uint4*>(&s_k[step][col8]) = uint4{0, 0, 0, 0};
            *reinterpret_cast<uint4*>(&s_q[step][col8]) = uint4{0, 0, 0, 0};
        }
    }
    __syncthreads();

    // 1) QK[64, 64] = causal_exp(Q[64, 64] @ K[64, 64]^T) via 4-Wave WMMA
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            bf16x16 af = *reinterpret_cast<const bf16x16*>(&s_q[wid * 16 + l16][kt * 16]);
            bf16x16 bf = *reinterpret_cast<const bf16x16*>(&s_k[nt * 16 + l16][kt * 16]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, acc);
        }
        int col = nt * 16 + l16;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int row = wid * 16 + r * 2 + hi;
            float val = (row < c_len && col <= row)
                ? (expf(s_gcum[row] - s_gcum[col]) * acc[r])
                : 0.0f;
            s_QK[row][col] = f32_to_bf16(val);
        }
    }
    __syncthreads();

    // 2) Inter[64, 32] = Q @ H^T, Intra[64, 32] = s_QK @ (V_new^T)^T via 4-Wave WMMA!
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        f32x8 inter = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 intra = {0, 0, 0, 0, 0, 0, 0, 0};
        const int v_col = nt * 16 + l16;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            bf16x16 qf  = *reinterpret_cast<const bf16x16*>(&s_q[wid * 16 + l16][kt * 16]);
            bf16x16 hf  = *reinterpret_cast<const bf16x16*>(&s_H[v_col][kt * 16]);
            bf16x16 qkf = *reinterpret_cast<const bf16x16*>(&s_QK[wid * 16 + l16][kt * 16]);
            bf16x16 vnf = *reinterpret_cast<const bf16x16*>(&s_VnewT[v_col][kt * 16]);
            inter = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf, hf, inter);
            intra = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qkf, vnf, intra);
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int row = wid * 16 + r * 2 + hi;
            int vidx = v_start + row;
            if (row < c_len && (vidx % M) == (M - 1)) {
                int rt = vidx / M;
                float val = fmaf(expf(s_gcum[row]), inter[r], intra[r]);
                out[static_cast<size_t>(rt) * (HV * 32) + hv * 32 + v_col] = f32_to_bf16(val);
            }
        }
    }
}

} // namespace

void launch_gdp_chunked_prefill_single_seq(const hip_bfloat16* conv_out,
                                           const hip_bfloat16* in_proj_out,
                                           int in_proj_stride,
                                           int b_col_offset,
                                           int a_col_offset,
                                           const hip_bfloat16* A_log,
                                           const hip_bfloat16* dt_bias,
                                           float* ssm_state_slot,
                                           uint8_t has_initial_state,
                                           hip_bfloat16* out,
                                           GdpChunkWorkspace& ws,
                                           int T,
                                           int num_v_heads, int num_k_heads,
                                           int head_v_dim, int head_k_dim,
                                           int num_householder,
                                           hipStream_t stream) {
    if (T <= 0) return;
    const int vdim = num_v_heads * head_v_dim;
    const int kdim = num_k_heads * head_k_dim;
    const int L = T * num_householder;
    const int num_chunks = (L + 63) / 64;

    hipLaunchKernelGGL(gdp_prep_kq_kernel, dim3(T, num_k_heads), dim3(64), 0, stream,
                       conv_out, ws.k_virt, ws.q_virt, T, vdim, kdim, num_k_heads, num_householder);

    hipLaunchKernelGGL(gdp_chunk_wy_wmma_kernel, dim3(num_chunks, num_v_heads), dim3(128), 0, stream,
                       conv_out, in_proj_out, in_proj_stride, b_col_offset, a_col_offset,
                       A_log, dt_bias, ws.k_virt, ws.W, ws.U, ws.g_cum,
                       T, num_v_heads, num_k_heads, num_householder);

    hipLaunchKernelGGL(gdp_chunk_recurrence_wmma_kernel, dim3(num_v_heads), dim3(64), 0, stream,
                       ws.W, ws.U, ws.k_virt, ws.g_cum,
                       ssm_state_slot, has_initial_state,
                       ws.H_chunks, ws.V_new,
                       T, num_v_heads, num_k_heads, num_householder, num_chunks);

    hipLaunchKernelGGL(gdp_chunk_output_wmma_kernel, dim3(num_chunks, num_v_heads), dim3(128), 0, stream,
                       ws.H_chunks, ws.V_new, ws.k_virt, ws.q_virt, ws.g_cum, out,
                       T, num_v_heads, num_k_heads, num_householder);
}

} // namespace d2s
