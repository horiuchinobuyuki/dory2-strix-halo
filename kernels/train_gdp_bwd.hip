#include "d2s/train_kernels.hpp"

#if D2S_USE_HIP

#include "d2s/hip_runtime.hpp"
#include <cmath>
#include <cstdint>

namespace d2s {

namespace {

static constexpr float kL2Eps = 1e-6f;
static constexpr float kQScale = 0.125f; // 1 / sqrt(64)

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

// =============================================================================
// 1. GDP Training Forward Kernel (Householder m=3, HV=96, DV=32, HK=8, DK=64)
//    Grid: (HV, B), Block: 32 threads (1 Wave32: lane v = 0..31)
//    Saves FP32 checkpoints in [v][d] layout (coalesced for tid=d backward load!).
// =============================================================================
__global__ void __launch_bounds__(32) k_train_gdp_core_fwd_bf16(
    const hip_bfloat16* __restrict__ conv_out,
    const hip_bfloat16* __restrict__ in_proj,
    int in_proj_stride, int b_col_off, int a_col_off,
    const hip_bfloat16* __restrict__ A_log,
    const hip_bfloat16* __restrict__ dt_bias,
    hip_bfloat16* __restrict__ core_out,
    float* __restrict__ s_ckpt_out,
    const int32_t* __restrict__ doc_ids,
    int S, int HV, int HK, int M_hh) {

    const int hv = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int v = static_cast<int>(threadIdx.x); // 0..31
    if (hv >= HV) return;

    const int kh = hv / (HV / HK);
    const int vdim = HV * 32;
    const int kdim = HK * 64;
    const int conv_dim = M_hh * vdim + (M_hh + 1) * kdim;
    const int num_chunks = (S + kGdpBwdChunk - 1) / kGdpBwdChunk;
    const size_t seq_base = static_cast<size_t>(b) * S;

    const float neg_A = -expf(bf16_to_f32(A_log[hv]));
    const float dt_b = bf16_to_f32(dt_bias[hv]);

    float S_row[64];
    #pragma unroll
    for (int d = 0; d < 64; ++d) S_row[d] = 0.0f;

    __shared__ float s_kq[64];
    int32_t prev_doc = -999999;

    for (int t = 0; t < S; ++t) {
        const size_t tok = seq_base + t;
        if (doc_ids) {
            int32_t cur_doc = doc_ids[tok];
            if (t > 0 && cur_doc != prev_doc) {
                #pragma unroll
                for (int d = 0; d < 64; ++d) S_row[d] = 0.0f;
            }
            prev_doc = cur_doc;
        }

        if (s_ckpt_out && (t % kGdpBwdChunk) == 0) {
            int c = t / kGdpBwdChunk;
            float* dst = s_ckpt_out + ((static_cast<size_t>(b) * num_chunks + c) * HV + hv) * 32 * 64
                         + static_cast<size_t>(v) * 64;
            #pragma unroll
            for (int d = 0; d < 64; ++d) dst[d] = S_row[d];
        }

        const hip_bfloat16* co = conv_out + tok * conv_dim;
        const hip_bfloat16* ip = in_proj + tok * in_proj_stride;

        float a_val = bf16_to_f32(ip[a_col_off + hv]);
        float decay = expf(neg_A * softplus_f32(a_val + dt_b));
        #pragma unroll
        for (int d = 0; d < 64; ++d) S_row[d] *= decay;

        for (int s = 0; s < M_hh; ++s) {
            const hip_bfloat16* k_ptr = co + M_hh * vdim + s * kdim + kh * 64;
            float k0 = bf16_to_f32(k_ptr[v]);
            float k1 = bf16_to_f32(k_ptr[v + 32]);
            float r = rsqrtf(wave32_sum(k0 * k0 + k1 * k1) + kL2Eps);
            s_kq[v] = k0 * r;
            s_kq[v + 32] = k1 * r;

            float pred = 0.0f;
            #pragma unroll
            for (int d = 0; d < 64; ++d) pred = fmaf(S_row[d], s_kq[d], pred);

            float v_val = bf16_to_f32(co[s * vdim + hv * 32 + v]);
            float beta = sigmoid_f32(bf16_to_f32(ip[b_col_off + s * HV + hv]));
            float delta = beta * (v_val - pred);

            #pragma unroll
            for (int d = 0; d < 64; ++d) S_row[d] = fmaf(delta, s_kq[d], S_row[d]);
        }

        const hip_bfloat16* q_ptr = co + M_hh * vdim + M_hh * kdim + kh * 64;
        float q0 = bf16_to_f32(q_ptr[v]);
        float q1 = bf16_to_f32(q_ptr[v + 32]);
        float qr = rsqrtf(wave32_sum(q0 * q0 + q1 * q1) + kL2Eps) * kQScale;
        s_kq[v] = q0 * qr;
        s_kq[v + 32] = q1 * qr;

        float out_v = 0.0f;
        #pragma unroll
        for (int d = 0; d < 64; ++d) out_v = fmaf(S_row[d], s_kq[d], out_v);
        core_out[tok * vdim + hv * 32 + v] = f32_to_bf16(out_v);
    }
}

// =============================================================================
// 2. Column-Resident (tid = d = 0..63) Exact Reverse-Time GDP Backward Kernel!
//    - Each thread d holds S[0..31, d] AND dS[0..31, d] in 64 FP32 registers!
//    - d_q[d] and d_k[0..2][d] need ZERO wave32_sum shuffles and ZERO atomics!
//    - s_chunk_ws[lt][v][d] has d=0..63 innermost -> 100% coalesced 256B loads/stores!
//    - ~100 VGPRs -> 2-3x occupancy, ZERO spills, ZERO scratch!
// =============================================================================
__global__ void __launch_bounds__(64) k_train_gdp_core_bwd_bf16(
    const hip_bfloat16* __restrict__ d_core_out,
    const hip_bfloat16* __restrict__ conv_out,
    const hip_bfloat16* __restrict__ in_proj,
    int in_proj_stride, int b_col_off, int a_col_off,
    const hip_bfloat16* __restrict__ A_log,
    const hip_bfloat16* __restrict__ dt_bias,
    const float* __restrict__ s_ckpt,
    float* __restrict__ s_chunk_ws,
    hip_bfloat16* __restrict__ dkq_per_hv_ws, // [B*S, M_hh + 1, HV, 64] BF16 (ZERO atomics!)
    hip_bfloat16* __restrict__ d_conv_out,
    hip_bfloat16* __restrict__ d_in_proj,
    const int32_t* __restrict__ doc_ids,
    int S, int HV, int HK, int M_hh) {

    const int hv = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x); // 0..63 (column index!)
    const int wid = d >> 5;                      // 0 or 1
    const int lane = d & 31;                     // 0..31
    if (hv >= HV) return;

    const int kh = hv / (HV / HK);
    const int vdim = HV * 32;
    const int kdim = HK * 64;
    const int conv_dim = M_hh * vdim + (M_hh + 1) * kdim;
    const int num_chunks = (S + kGdpBwdChunk - 1) / kGdpBwdChunk;
    const size_t seq_base = static_cast<size_t>(b) * S;

    const float neg_A = -expf(bf16_to_f32(A_log[hv]));
    const float dt_b = bf16_to_f32(dt_bias[hv]);

    float* my_chunk_s = s_chunk_ws + (static_cast<size_t>(b) * HV + hv) * kGdpBwdChunk * 32 * 64;

    __shared__ float s_half[2][32];
    __shared__ float s_vec[32];  // d_o[32] or d_pred[32]
    __shared__ float s_diff[kGdpBwdChunk][3][32];
    __shared__ float s_delta[kGdpBwdChunk][3][32];
    __shared__ float s_beta[kGdpBwdChunk][3];
    __shared__ float s_decay[kGdpBwdChunk];
    __shared__ float s_a_raw[kGdpBwdChunk];

    float S_col[32];
    float dS_col[32];
    #pragma unroll
    for (int v = 0; v < 32; ++v) dS_col[v] = 0.0f;

    for (int c = num_chunks - 1; c >= 0; --c) {
        const int t0 = c * kGdpBwdChunk;
        const int c_len = min(kGdpBwdChunk, S - t0);

        // 1) Coalesced load S_ckpt[c][v][d] into S_col[32]
        const float* ckpt_ptr = s_ckpt + ((static_cast<size_t>(b) * num_chunks + c) * HV + hv) * 32 * 64;
        #pragma unroll
        for (int v = 0; v < 32; ++v) S_col[v] = ckpt_ptr[v * 64 + d];

        // 2) Micro-forward over [0 .. c_len)
        int32_t prev_doc = (doc_ids && t0 > 0) ? doc_ids[seq_base + t0 - 1] : -999999;
        for (int lt = 0; lt < c_len; ++lt) {
            const int t = t0 + lt;
            const size_t tok = seq_base + t;

            // Coalesced 256-byte store of S_{t-1}[v][d] BEFORE doc-boundary reset so the
            // reverse pass restores the exact end-of-doc state S_{t-1} for token t-1!
            float* s_dst = my_chunk_s + static_cast<size_t>(lt) * 32 * 64;
            #pragma unroll
            for (int v = 0; v < 32; ++v) s_dst[v * 64 + d] = S_col[v];

            if (doc_ids) {
                int32_t cur_doc = doc_ids[tok];
                if (t > 0 && cur_doc != prev_doc) {
                    #pragma unroll
                    for (int v = 0; v < 32; ++v) S_col[v] = 0.0f;
                }
                prev_doc = cur_doc;
            }

            const hip_bfloat16* co = conv_out + tok * conv_dim;
            const hip_bfloat16* ip = in_proj + tok * in_proj_stride;

            float a_val = bf16_to_f32(ip[a_col_off + hv]);
            float dec = expf(neg_A * softplus_f32(a_val + dt_b));
            if (d == 0) {
                s_a_raw[lt] = a_val;
                s_decay[lt] = dec;
            }
            #pragma unroll
            for (int v = 0; v < 32; ++v) S_col[v] *= dec;

            for (int s = 0; s < M_hh; ++s) {
                const hip_bfloat16* k_ptr = co + M_hh * vdim + s * kdim + kh * 64;
                float kv = bf16_to_f32(k_ptr[d]);
                float n2_w = wave32_sum(kv * kv);
                if (lane == 0) s_half[wid][0] = n2_w;
                __syncthreads();
                float kd = kv * rsqrtf(s_half[0][0] + s_half[1][0] + kL2Eps);
                __syncthreads();

                // pred[v] = sum_d S_col[v] * kd (32 wave32_sums + 1 sync!)
                #pragma unroll
                for (int v = 0; v < 32; ++v) {
                    float pw = wave32_sum(S_col[v] * kd);
                    if (lane == 0) s_half[wid][v] = pw;
                }
                __syncthreads();

                if (d < 32) {
                    float pred = s_half[0][d] + s_half[1][d];
                    float v_val = bf16_to_f32(co[s * vdim + hv * 32 + d]);
                    float beta = sigmoid_f32(bf16_to_f32(ip[b_col_off + s * HV + hv]));
                    float diff = v_val - pred;
                    s_diff[lt][s][d] = diff;
                    s_delta[lt][s][d] = beta * diff;
                    if (d == 0) s_beta[lt][s] = beta;
                }
                __syncthreads();

                #pragma unroll
                for (int v = 0; v < 32; ++v) S_col[v] = fmaf(s_delta[lt][s][v], kd, S_col[v]);
            }
        }

        // 3) Reverse-time backward over lt = c_len - 1 down to 0
        for (int lt = c_len - 1; lt >= 0; --lt) {
            const int t = t0 + lt;
            const size_t tok = seq_base + t;

            if (doc_ids && t + 1 < S && doc_ids[tok + 1] != doc_ids[tok]) {
                #pragma unroll
                for (int v = 0; v < 32; ++v) dS_col[v] = 0.0f;
            }

            const hip_bfloat16* co = conv_out + tok * conv_dim;
            if (d < 32) s_vec[d] = bf16_to_f32(d_core_out[tok * vdim + hv * 32 + d]);

            // (a) Output o = S_t @ q_norm backward: ZERO SHUFFLES for d_q[d]!!
            {
                const hip_bfloat16* q_ptr = co + M_hh * vdim + M_hh * kdim + kh * 64;
                float qv = bf16_to_f32(q_ptr[d]);
                float qn2_w = wave32_sum(qv * qv);
                if (lane == 0) s_half[wid][0] = qn2_w;
                __syncthreads();
                float qd = qv * rsqrtf(s_half[0][0] + s_half[1][0] + kL2Eps) * kQScale;
                __syncthreads(); // Prevent WAR hazard on s_half before Householder loop writes s_half[wid][0]!

                float dq_d = 0.0f;
                #pragma unroll
                for (int v = 0; v < 32; ++v) {
                    float dov = s_vec[v];
                    dq_d = fmaf(S_col[v], dov, dq_d);
                    dS_col[v] = fmaf(dov, qd, dS_col[v]);
                }
                dkq_per_hv_ws[((tok * (M_hh + 1) + M_hh) * HV + hv) * 64 + d] = f32_to_bf16(dq_d);
            }

            // (b) Householder m=3 updates backward in reverse: s = M_hh-1 .. 0
            for (int s = M_hh - 1; s >= 0; --s) {
                const hip_bfloat16* k_ptr = co + M_hh * vdim + s * kdim + kh * 64;
                float kv = bf16_to_f32(k_ptr[d]);
                float n2_w = wave32_sum(kv * kv);
                if (lane == 0) s_half[wid][0] = n2_w;
                __syncthreads();
                float kd = kv * rsqrtf(s_half[0][0] + s_half[1][0] + kL2Eps);
                __syncthreads();

                // Invert S^{(s)} = S^{(s+1)} - delta * k^T AND reduce d_delta[v] = sum_d dS[v, d] * kd
                #pragma unroll
                for (int v = 0; v < 32; ++v) {
                    S_col[v] = fmaf(-s_delta[lt][s][v], kd, S_col[v]);
                    float dd_w = wave32_sum(dS_col[v] * kd);
                    if (lane == 0) s_half[wid][v] = dd_w;
                }
                __syncthreads();

                if (d < 32) {
                    float d_delta = s_half[0][d] + s_half[1][d];
                    float beta = s_beta[lt][s];
                    s_vec[d] = -beta * d_delta; // d_pred[d]
                    d_conv_out[tok * conv_dim + s * vdim + hv * 32 + d] = f32_to_bf16(beta * d_delta);
                    float d_beta = wave32_sum(d_delta * s_diff[lt][s][d]);
                    if (d == 0) {
                        d_in_proj[tok * in_proj_stride + b_col_off + s * HV + hv] =
                            f32_to_bf16(d_beta * beta * (1.0f - beta));
                    }
                }
                __syncthreads();

                // d_k[d] = sum_v (dS[v, d] * delta[v] + d_pred[v] * S[v, d]): ZERO SHUFFLES!!
                float dk_d = 0.0f;
                #pragma unroll
                for (int v = 0; v < 32; ++v) {
                    float dpv = s_vec[v];
                    dk_d = fmaf(dS_col[v], s_delta[lt][s][v], fmaf(dpv, S_col[v], dk_d));
                    dS_col[v] = fmaf(dpv, kd, dS_col[v]);
                }
                dkq_per_hv_ws[((tok * (M_hh + 1) + s) * HV + hv) * 64 + d] = f32_to_bf16(dk_d);
            }

            // (c) Decay S^{(0)} = decay * S_{in,t} backward: coalesced 256B load!
            //     At a doc boundary (t > 0 && doc_ids[tok] != doc_ids[tok - 1]), S_{in,t} was 0
            //     (so d_dec = 0 and dS_col = 0 across the boundary), while S_col for t-1 is restored
            //     from the pre-reset state stored in s_prev_ptr!
            const float* s_prev_ptr = my_chunk_s + static_cast<size_t>(lt) * 32 * 64;
            const bool is_doc_start = (doc_ids != nullptr && t > 0 && doc_ids[tok] != doc_ids[tok - 1]);
            const float dec = s_decay[lt];
            float d_dec_d = 0.0f;
            #pragma unroll
            for (int v = 0; v < 32; ++v) {
                float sp_restore = s_prev_ptr[v * 64 + d];
                float sp_decay = is_doc_start ? 0.0f : sp_restore;
                d_dec_d = fmaf(dS_col[v], sp_decay, d_dec_d);
                dS_col[v] = is_doc_start ? 0.0f : (dS_col[v] * dec);
                S_col[v] = sp_restore;
            }
            float d_dec_w = wave32_sum(d_dec_d);
            if (lane == 0) s_half[wid][0] = d_dec_w;
            __syncthreads();
            if (d == 0) {
                float d_dec = s_half[0][0] + s_half[1][0];
                float d_g = d_dec * dec;
                float d_a = d_g * neg_A * sigmoid_f32(s_a_raw[lt] + dt_b);
                d_in_proj[tok * in_proj_stride + a_col_off + hv] = f32_to_bf16(d_a);
            }
            __syncthreads();
        }
    }
}

// =============================================================================
// 3. Deterministic HV->HK Reduction + L2-Norm Backward for K[0..M_hh-1] and Q
//    Grid: (B*S, HK), Block: 64 threads (d = 0..63) — ZERO atomics!
// =============================================================================
__global__ void __launch_bounds__(64) k_train_gdp_kq_l2norm_bwd_bf16(
    const hip_bfloat16* __restrict__ conv_out,
    const hip_bfloat16* __restrict__ dkq_per_hv_ws,
    hip_bfloat16* __restrict__ d_conv_out,
    int M_tok, int HV, int HK, int M_hh) {

    const int tok = static_cast<int>(blockIdx.x);
    const int kh = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (tok >= M_tok || kh >= HK) return;

    const int group = HV / HK;
    const int vdim = HV * 32;
    const int kdim = HK * 64;
    const int conv_dim = M_hh * vdim + (M_hh + 1) * kdim;
    const int wid = d >> 5;
    const int lane = d & 31;
    __shared__ float s_p0[2];
    __shared__ float s_p1[2];

    for (int s = 0; s <= M_hh; ++s) {
        const size_t col = static_cast<size_t>(M_hh) * vdim + static_cast<size_t>(s) * kdim + kh * 64 + d;
        float x = bf16_to_f32(conv_out[static_cast<size_t>(tok) * conv_dim + col]);

        float dy = 0.0f;
        const size_t base_hv = (static_cast<size_t>(tok) * (M_hh + 1) + s) * HV + kh * group;
        #pragma unroll
        for (int g = 0; g < 12; ++g) {
            if (g < group) {
                dy += bf16_to_f32(dkq_per_hv_ws[(base_hv + g) * 64 + d]);
            }
        }
        if (s == M_hh) dy *= kQScale;

        float x2 = wave32_sum(x * x);
        if (lane == 0) s_p0[wid] = x2;
        __syncthreads();
        float r = rsqrtf(s_p0[0] + s_p0[1] + kL2Eps);
        float y = x * r;

        float dot = wave32_sum(dy * y);
        if (lane == 0) s_p1[wid] = dot;
        __syncthreads();
        float total_dot = s_p1[0] + s_p1[1];
        float dx = r * (dy - total_dot * y);
        d_conv_out[static_cast<size_t>(tok) * conv_dim + col] = f32_to_bf16(dx);
        __syncthreads();
    }
}

} // namespace

void launch_train_gdp_core_fwd_bf16(
    const hip_bfloat16* conv_out, const hip_bfloat16* in_proj,
    int in_proj_stride, int b_col_off, int a_col_off,
    const hip_bfloat16* A_log, const hip_bfloat16* dt_bias,
    hip_bfloat16* core_out, float* s_ckpt_out, const int32_t* doc_ids,
    int B, int S, int HV, int HK, int M_hh, hipStream_t stream) {
    if (B <= 0 || S <= 0) return;
    hipLaunchKernelGGL(k_train_gdp_core_fwd_bf16, dim3(HV, B), dim3(32), 0, stream,
                       conv_out, in_proj, in_proj_stride, b_col_off, a_col_off,
                       A_log, dt_bias, core_out, s_ckpt_out, doc_ids, S, HV, HK, M_hh);
}

void launch_train_gdp_core_bwd_bf16(
    const hip_bfloat16* d_core_out, const hip_bfloat16* conv_out,
    const hip_bfloat16* in_proj, int in_proj_stride, int b_col_off, int a_col_off,
    const hip_bfloat16* A_log, const hip_bfloat16* dt_bias,
    const float* s_ckpt, float* s_chunk_ws, hip_bfloat16* dkq_per_hv_ws,
    hip_bfloat16* d_conv_out, hip_bfloat16* d_in_proj,
    const int32_t* doc_ids, int B, int S, int HV, int HK, int M_hh, hipStream_t stream) {
    if (B <= 0 || S <= 0) return;
    hipLaunchKernelGGL(k_train_gdp_core_bwd_bf16, dim3(HV, B), dim3(64), 0, stream,
                       d_core_out, conv_out, in_proj, in_proj_stride, b_col_off, a_col_off,
                       A_log, dt_bias, s_ckpt, s_chunk_ws, dkq_per_hv_ws,
                       d_conv_out, d_in_proj, doc_ids, S, HV, HK, M_hh);

    hipLaunchKernelGGL(k_train_gdp_kq_l2norm_bwd_bf16, dim3(B * S, HK), dim3(64), 0, stream,
                       conv_out, dkq_per_hv_ws, d_conv_out, B * S, HV, HK, M_hh);
}

} // namespace d2s

#endif // D2S_USE_HIP
