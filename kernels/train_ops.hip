#include "d2s/train_kernels.hpp"

#if D2S_USE_HIP

#include <cmath>
#include <cstdint>

namespace d2s {

namespace {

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

__device__ __forceinline__ float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

__device__ __forceinline__ float silu_grad_f32(float x) {
    float s = sigmoid_f32(x);
    return s * (1.0f + x * (1.0f - s));
}

// -----------------------------------------------------------------------------
// 1. RMSNorm (+ optional Loop FiLM) Backward (FP32 variance & dot!)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_train_rmsnorm_film_bwd_bf16(
    const hip_bfloat16* __restrict__ dy,
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ w,
    const float* __restrict__ cond_scale, // nullptr if no FiLM
    hip_bfloat16* __restrict__ dx,
    int T, int H, float eps, bool accum_dx) {

    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const size_t off = static_cast<size_t>(t) * H;
    const hip_bfloat16* dyr = dy + off;
    const hip_bfloat16* xr = x + off;
    hip_bfloat16* dxr = dx + off;

    __shared__ float s_x2[8];
    __shared__ float s_dot[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float l_x2 = 0.0f;
    float l_dot = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float xv = bf16_to_f32(xr[d]);
        float eff_w = bf16_to_f32(w[d]) * (cond_scale ? cond_scale[d] : 1.0f);
        float gw = bf16_to_f32(dyr[d]) * eff_w;
        l_x2 = fmaf(xv, xv, l_x2);
        l_dot = fmaf(gw, xv, l_dot);
    }
    l_x2 = wave32_sum(l_x2);
    l_dot = wave32_sum(l_dot);
    if (lane == 0) {
        s_x2[wid] = l_x2;
        s_dot[wid] = l_dot;
    }
    __syncthreads();

    if (wid == 0) {
        float tx2 = (lane < 8) ? s_x2[lane] : 0.0f;
        float tdot = (lane < 8) ? s_dot[lane] : 0.0f;
        tx2 = wave32_sum(tx2);
        tdot = wave32_sum(tdot);
        if (lane == 0) {
            float rstd = rsqrtf(tx2 / static_cast<float>(H) + eps);
            s_x2[0] = rstd;
            s_dot[0] = (tdot / static_cast<float>(H)) * rstd * rstd;
        }
    }
    __syncthreads();

    const float rstd = s_x2[0];
    const float c_mean = s_dot[0];
    for (int d = tid; d < H; d += 256) {
        float xv = bf16_to_f32(xr[d]);
        float eff_w = bf16_to_f32(w[d]) * (cond_scale ? cond_scale[d] : 1.0f);
        float gw = bf16_to_f32(dyr[d]) * eff_w;
        float val = rstd * (gw - xv * c_mean);
        if (accum_dx) val += bf16_to_f32(dxr[d]);
        dxr[d] = f32_to_bf16(val);
    }
}

// -----------------------------------------------------------------------------
// 2. Branch Gate / Adapter Gate / ReLU^2 Backward
// -----------------------------------------------------------------------------
__global__ void k_train_branch_gate_bwd_bf16(
    const hip_bfloat16* __restrict__ dy,
    const float* __restrict__ gate, // nullptr if no gate
    hip_bfloat16* __restrict__ d_mixer_out,
    int T, int H) {

    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * H;
    if (idx >= total) return;
    if (gate) {
        int d = static_cast<int>(idx % static_cast<size_t>(H));
        d_mixer_out[idx] = f32_to_bf16(bf16_to_f32(dy[idx]) * gate[d]);
    } else {
        d_mixer_out[idx] = dy[idx];
    }
}

__global__ void k_train_adapter_gate_mul_uniform_bf16(
    hip_bfloat16* __restrict__ h_low,
    const float* __restrict__ adapter_gate,
    int T, int R) {

    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * R;
    if (idx >= total) return;
    int r = static_cast<int>(idx % static_cast<size_t>(R));
    h_low[idx] = f32_to_bf16(bf16_to_f32(h_low[idx]) * adapter_gate[r]);
}

__global__ void k_train_relu2_bwd_bf16(
    const hip_bfloat16* __restrict__ d_a,
    const hip_bfloat16* __restrict__ z_pre,
    hip_bfloat16* __restrict__ d_z,
    size_t n) {

    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float z = bf16_to_f32(z_pre[idx]);
    float g = (z > 0.0f) ? (2.0f * z * bf16_to_f32(d_a[idx])) : 0.0f;
    d_z[idx] = f32_to_bf16(g);
}

// -----------------------------------------------------------------------------
// 3. Loop Entry Seam Fwd & Bwd
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_train_loop_entry_seam_fwd_bf16(
    const hip_bfloat16* __restrict__ state,
    const hip_bfloat16* __restrict__ input_h,
    const hip_bfloat16* __restrict__ entry_norm_w,
    const float* __restrict__ srow, // [4*H]: entry_scale, entry_shift, exit_gate, input_mix
    hip_bfloat16* __restrict__ loop_input_out,
    hip_bfloat16* __restrict__ x_out,
    int T, int H, float eps, int loop) {

    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const size_t off = static_cast<size_t>(t) * H;
    const hip_bfloat16* st = state + off;
    const hip_bfloat16* ih = input_h + off;
    hip_bfloat16* li = loop_input_out + off;
    hip_bfloat16* xo = x_out + off;
    const int tid = static_cast<int>(threadIdx.x);

    if (loop == 0) {
        for (int d = tid; d < H; d += 256) {
            hip_bfloat16 sum = f32_to_bf16(bf16_to_f32(st[d]) + bf16_to_f32(ih[d]));
            li[d] = sum;
            xo[d] = sum;
        }
        return;
    }

    __shared__ float s_sum[8];
    float local = 0.0f;
    for (int d = tid; d < H; d += 256) {
        hip_bfloat16 sum = f32_to_bf16(bf16_to_f32(st[d]) + bf16_to_f32(ih[d]));
        li[d] = sum;
        float v = bf16_to_f32(sum);
        local = fmaf(v, v, local);
    }
    local = wave32_sum(local);
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) s_sum[wid] = local;
    __syncthreads();
    if (wid == 0) {
        float total = (lane < 8) ? s_sum[lane] : 0.0f;
        total = wave32_sum(total);
        if (lane == 0) s_sum[0] = rsqrtf(total / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float rstd = s_sum[0];

    const float* entry_scale = srow;
    const float* entry_shift = srow + H;
    const float* input_mix = srow + 3 * H;
    for (int d = tid; d < H; d += 256) {
        float normed = bf16_to_f32(li[d]) * rstd * bf16_to_f32(entry_norm_w[d]);
        float val = fmaf(entry_scale[d], normed, entry_shift[d]);
        val = fmaf(input_mix[d], bf16_to_f32(ih[d]), val);
        xo[d] = f32_to_bf16(val);
    }
}

__global__ void __launch_bounds__(256) k_train_loop_entry_seam_bwd_bf16(
    const hip_bfloat16* __restrict__ d_x_in,
    const hip_bfloat16* __restrict__ d_loop_input_proj,
    const hip_bfloat16* __restrict__ loop_input,
    const hip_bfloat16* __restrict__ entry_norm_w,
    const float* __restrict__ srow,
    hip_bfloat16* __restrict__ d_state_accum,
    hip_bfloat16* __restrict__ d_input_h_accum,
    int T, int H, float eps, int loop) {

    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const size_t off = static_cast<size_t>(t) * H;
    const hip_bfloat16* dx = d_x_in + off;
    const hip_bfloat16* dlp = d_loop_input_proj + off;
    hip_bfloat16* dst = d_state_accum + off;
    hip_bfloat16* dih = d_input_h_accum + off;
    const int tid = static_cast<int>(threadIdx.x);

    if (loop == 0) {
        for (int d = tid; d < H; d += 256) {
            float dsum = bf16_to_f32(dx[d]) + bf16_to_f32(dlp[d]);
            dst[d] = f32_to_bf16(bf16_to_f32(dst[d]) + dsum);
            dih[d] = f32_to_bf16(bf16_to_f32(dih[d]) + dsum);
        }
        return;
    }

    const hip_bfloat16* li = loop_input + off;
    const float* entry_scale = srow;
    const float* input_mix = srow + 3 * H;

    __shared__ float s_x2[8];
    __shared__ float s_dot[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float l_x2 = 0.0f;
    float l_dot = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float lv = bf16_to_f32(li[d]);
        float eff_w = bf16_to_f32(entry_norm_w[d]) * entry_scale[d];
        float gw = bf16_to_f32(dx[d]) * eff_w;
        l_x2 = fmaf(lv, lv, l_x2);
        l_dot = fmaf(gw, lv, l_dot);
    }
    l_x2 = wave32_sum(l_x2);
    l_dot = wave32_sum(l_dot);
    if (lane == 0) {
        s_x2[wid] = l_x2;
        s_dot[wid] = l_dot;
    }
    __syncthreads();
    if (wid == 0) {
        float tx2 = (lane < 8) ? s_x2[lane] : 0.0f;
        float tdot = (lane < 8) ? s_dot[lane] : 0.0f;
        tx2 = wave32_sum(tx2);
        tdot = wave32_sum(tdot);
        if (lane == 0) {
            float rstd = rsqrtf(tx2 / static_cast<float>(H) + eps);
            s_x2[0] = rstd;
            s_dot[0] = (tdot / static_cast<float>(H)) * rstd * rstd;
        }
    }
    __syncthreads();

    const float rstd = s_x2[0];
    const float c_mean = s_dot[0];
    for (int d = tid; d < H; d += 256) {
        float lv = bf16_to_f32(li[d]);
        float dxv = bf16_to_f32(dx[d]);
        float eff_w = bf16_to_f32(entry_norm_w[d]) * entry_scale[d];
        float d_li_norm = rstd * (dxv * eff_w - lv * c_mean);
        float dsum = d_li_norm + bf16_to_f32(dlp[d]);
        dst[d] = f32_to_bf16(bf16_to_f32(dst[d]) + dsum);
        dih[d] = f32_to_bf16(bf16_to_f32(dih[d]) + dsum + dxv * input_mix[d]);
    }
}

// -----------------------------------------------------------------------------
// 4. State Update + Exit Seam Fwd & Bwd (FP32 sigmoid * softplus!)
// -----------------------------------------------------------------------------
__global__ void k_train_state_update_exit_fwd_bf16(
    const hip_bfloat16* __restrict__ state_in,
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ proj_logits,
    const hip_bfloat16* __restrict__ base_alpha_raw,
    const float* __restrict__ exit_gate,
    hip_bfloat16* __restrict__ state_out,
    int T, int H) {

    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * H;
    if (idx >= total) return;
    int d = static_cast<int>(idx % static_cast<size_t>(H));
    float st = bf16_to_f32(state_in[idx]);
    float xt = bf16_to_f32(x[idx]);
    float lg = bf16_to_f32(proj_logits[idx]);
    float alpha = bf16_to_f32(base_alpha_raw[d]);
    float beta = sigmoid_f32(lg) * softplus_f32(alpha);
    float eff = exit_gate[d] * beta;
    state_out[idx] = f32_to_bf16(st + eff * (xt - st));
}

__global__ void k_train_state_update_exit_bwd_bf16(
    const hip_bfloat16* __restrict__ d_state_out,
    const hip_bfloat16* __restrict__ state_in,
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ proj_logits,
    const hip_bfloat16* __restrict__ base_alpha_raw,
    const float* __restrict__ exit_gate,
    hip_bfloat16* __restrict__ d_x_out,
    hip_bfloat16* __restrict__ d_state_in_out,
    hip_bfloat16* __restrict__ d_proj_logits_out,
    int T, int H) {

    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * H;
    if (idx >= total) return;
    int d = static_cast<int>(idx % static_cast<size_t>(H));
    float dso = bf16_to_f32(d_state_out[idx]);
    float st = bf16_to_f32(state_in[idx]);
    float xt = bf16_to_f32(x[idx]);
    float lg = bf16_to_f32(proj_logits[idx]);
    float sp = softplus_f32(bf16_to_f32(base_alpha_raw[d]));
    float sig = sigmoid_f32(lg);
    float eg = exit_gate[d];
    float eff = eg * sig * sp;

    d_x_out[idx] = f32_to_bf16(dso * eff);
    d_state_in_out[idx] = f32_to_bf16(dso * (1.0f - eff));
    float d_lg = dso * (xt - st) * eg * sp * sig * (1.0f - sig);
    d_proj_logits_out[idx] = f32_to_bf16(d_lg);
}

// -----------------------------------------------------------------------------
// 5. GDP Causal Conv1d (k=4, no bias) + SiLU Fwd & Bwd (with doc_ids support!)
// -----------------------------------------------------------------------------
__global__ void k_train_gdp_conv1d_silu_fwd_bf16(
    const hip_bfloat16* __restrict__ in_proj,
    int in_proj_stride, int conv_col_off,
    const hip_bfloat16* __restrict__ conv_w,
    hip_bfloat16* __restrict__ conv_out,
    const int32_t* __restrict__ doc_ids,
    int B, int S, int conv_dim) {

    const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (c >= conv_dim || b >= B) return;

    const float w0 = bf16_to_f32(conv_w[static_cast<size_t>(c) * 4 + 0]);
    const float w1 = bf16_to_f32(conv_w[static_cast<size_t>(c) * 4 + 1]);
    const float w2 = bf16_to_f32(conv_w[static_cast<size_t>(c) * 4 + 2]);
    const float w3 = bf16_to_f32(conv_w[static_cast<size_t>(c) * 4 + 3]);

    const size_t seq_off = static_cast<size_t>(b) * S;
    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f;
    int32_t prev_doc = -999999;

    for (int t = 0; t < S; ++t) {
        size_t tok = seq_off + t;
        if (doc_ids) {
            int32_t cur_doc = doc_ids[tok];
            if (t > 0 && cur_doc != prev_doc) {
                x0 = 0.0f; x1 = 0.0f; x2 = 0.0f;
            }
            prev_doc = cur_doc;
        }
        float x3 = bf16_to_f32(in_proj[tok * in_proj_stride + conv_col_off + c]);
        float u = fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, w3 * x3)));
        conv_out[tok * conv_dim + c] = f32_to_bf16(silu_f32(u));
        x0 = x1; x1 = x2; x2 = x3;
    }
}

__global__ void k_train_gdp_conv1d_silu_bwd_bf16(
    const hip_bfloat16* __restrict__ d_conv_out,
    const hip_bfloat16* __restrict__ in_proj,
    int in_proj_stride, int conv_col_off,
    const hip_bfloat16* __restrict__ conv_w,
    hip_bfloat16* __restrict__ d_in_proj,
    const int32_t* __restrict__ doc_ids,
    int B, int S, int conv_dim) {

    const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (c >= conv_dim || b >= B) return;

    const float w0 = bf16_to_f32(conv_w[static_cast<size_t>(c) * 4 + 0]);
    const float w1 = bf16_to_f32(conv_w[static_cast<size_t>(c) * 4 + 1]);
    const float w2 = bf16_to_f32(conv_w[static_cast<size_t>(c) * 4 + 2]);
    const float w3 = bf16_to_f32(conv_w[static_cast<size_t>(c) * 4 + 3]);

    const size_t seq_off = static_cast<size_t>(b) * S;

    // Reverse scan: compute d_u[t] = d_conv_out[t] * silu'(u[t]) on the fly using a 4-tap window,
    // and accumulate reverse correlation into d_in_proj[t]!
    // Note: u[t] depends on x[t-3..t] within same doc; d_x[t] depends on d_u[t..t+3] within same doc.
    float du_p1 = 0.0f, du_p2 = 0.0f, du_p3 = 0.0f;
    int32_t next_doc = -999999;

    for (int t = S - 1; t >= 0; --t) {
        size_t tok = seq_off + t;
        int32_t cur_doc = doc_ids ? doc_ids[tok] : 0;
        if (doc_ids && t < S - 1 && cur_doc != next_doc) {
            du_p1 = 0.0f; du_p2 = 0.0f; du_p3 = 0.0f;
        }
        next_doc = cur_doc;

        // Recompute u[t] exactly from in_proj[t-3..t] respecting doc boundary
        float x3 = bf16_to_f32(in_proj[tok * in_proj_stride + conv_col_off + c]);
        float x2 = 0.0f, x1 = 0.0f, x0 = 0.0f;
        if (t >= 1 && (!doc_ids || doc_ids[tok - 1] == cur_doc)) {
            x2 = bf16_to_f32(in_proj[(tok - 1) * in_proj_stride + conv_col_off + c]);
            if (t >= 2 && (!doc_ids || doc_ids[tok - 2] == cur_doc)) {
                x1 = bf16_to_f32(in_proj[(tok - 2) * in_proj_stride + conv_col_off + c]);
                if (t >= 3 && (!doc_ids || doc_ids[tok - 3] == cur_doc)) {
                    x0 = bf16_to_f32(in_proj[(tok - 3) * in_proj_stride + conv_col_off + c]);
                }
            }
        }
        float u = fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, w3 * x3)));
        float du = bf16_to_f32(d_conv_out[tok * conv_dim + c]) * silu_grad_f32(u);

        // d_x[t] = w3 * du[t] + w2 * du[t+1] + w1 * du[t+2] + w0 * du[t+3]
        float dx = fmaf(w3, du, fmaf(w2, du_p1, fmaf(w1, du_p2, w0 * du_p3)));
        d_in_proj[tok * in_proj_stride + conv_col_off + c] = f32_to_bf16(dx);

        du_p3 = du_p2;
        du_p2 = du_p1;
        du_p1 = du;
    }
}

// -----------------------------------------------------------------------------
// 6. GDP Gated Group RMSNorm (group_size=384, norm_before_gate=False) Backward
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_train_gdp_gated_group_rmsnorm_bwd_bf16(
    const hip_bfloat16* __restrict__ d_out,
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ in_proj,
    int in_proj_stride,
    const hip_bfloat16* __restrict__ w,
    hip_bfloat16* __restrict__ d_x,
    hip_bfloat16* __restrict__ d_in_proj,
    int T, int value_dim, int group_size, float eps) {

    const int t = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    if (t >= T) return;

    const int col0 = g * group_size;
    const hip_bfloat16* dor = d_out + static_cast<size_t>(t) * value_dim + col0;
    const hip_bfloat16* xr = x + static_cast<size_t>(t) * value_dim + col0;
    const hip_bfloat16* zr = in_proj + static_cast<size_t>(t) * in_proj_stride + col0;
    const hip_bfloat16* wr = w + col0;
    hip_bfloat16* dxr = d_x + static_cast<size_t>(t) * value_dim + col0;
    hip_bfloat16* dzr = d_in_proj + static_cast<size_t>(t) * in_proj_stride + col0;

    __shared__ float s_y2[4];
    __shared__ float s_dot[4];
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float l_y2 = 0.0f;
    float l_dot = 0.0f;
    for (int i = tid; i < group_size; i += 128) {
        float xv = bf16_to_f32(xr[i]);
        float zv = bf16_to_f32(zr[i]);
        float y = xv * silu_f32(zv);
        float gw = bf16_to_f32(dor[i]) * bf16_to_f32(wr[i]);
        l_y2 = fmaf(y, y, l_y2);
        l_dot = fmaf(gw, y, l_dot);
    }
    l_y2 = wave32_sum(l_y2);
    l_dot = wave32_sum(l_dot);
    if (lane == 0) {
        s_y2[wid] = l_y2;
        s_dot[wid] = l_dot;
    }
    __syncthreads();

    if (wid == 0) {
        float ty2 = (lane < 4) ? s_y2[lane] : 0.0f;
        float tdot = (lane < 4) ? s_dot[lane] : 0.0f;
        ty2 = wave32_sum(ty2);
        tdot = wave32_sum(tdot);
        if (lane == 0) {
            float rstd = rsqrtf(ty2 / static_cast<float>(group_size) + eps);
            s_y2[0] = rstd;
            s_dot[0] = (tdot / static_cast<float>(group_size)) * rstd * rstd;
        }
    }
    __syncthreads();

    const float rstd = s_y2[0];
    const float c_mean = s_dot[0];
    for (int i = tid; i < group_size; i += 128) {
        float xv = bf16_to_f32(xr[i]);
        float zv = bf16_to_f32(zr[i]);
        float s = sigmoid_f32(zv);
        float sz = zv * s;
        float dsz = s * (1.0f + zv * (1.0f - s));
        float y = xv * sz;
        float gw = bf16_to_f32(dor[i]) * bf16_to_f32(wr[i]);
        float dy = rstd * (gw - y * c_mean);
        dxr[i] = f32_to_bf16(dy * sz);
        dzr[i] = f32_to_bf16(dy * xv * dsz);
    }
}

} // namespace

void launch_train_rmsnorm_film_bwd_bf16(
    const hip_bfloat16* dy, const hip_bfloat16* x, const hip_bfloat16* w,
    const float* cond_table, int row_idx, int table_stride,
    hip_bfloat16* dx, int T, int H, float eps, bool accum_dx, hipStream_t stream) {
    if (T <= 0) return;
    const float* scale = cond_table ? (cond_table + static_cast<size_t>(row_idx) * table_stride) : nullptr;
    hipLaunchKernelGGL(k_train_rmsnorm_film_bwd_bf16, dim3(T), dim3(256), 0, stream,
                       dy, x, w, scale, dx, T, H, eps, accum_dx);
}

void launch_train_branch_gate_bwd_bf16(
    const hip_bfloat16* dy, const float* cond_table, int row_idx, int table_stride,
    hip_bfloat16* d_mixer_out, int T, int H, hipStream_t stream) {
    if (T <= 0) return;
    const float* gate = cond_table ? (cond_table + static_cast<size_t>(row_idx) * table_stride + 2 * H) : nullptr;
    size_t total = static_cast<size_t>(T) * H;
    hipLaunchKernelGGL(k_train_branch_gate_bwd_bf16, dim3((total + 255) / 256), dim3(256), 0, stream,
                       dy, gate, d_mixer_out, T, H);
}

void launch_train_adapter_gate_mul_uniform_bf16(
    hip_bfloat16* h_low, const float* cond_table, int row_idx, int table_stride, int H,
    int T, int R, hipStream_t stream) {
    if (T <= 0 || R <= 0) return;
    const float* ag = cond_table + static_cast<size_t>(row_idx) * table_stride + 3 * H;
    size_t total = static_cast<size_t>(T) * R;
    hipLaunchKernelGGL(k_train_adapter_gate_mul_uniform_bf16, dim3((total + 255) / 256), dim3(256), 0, stream,
                       h_low, ag, T, R);
}

void launch_train_relu2_bwd_bf16(
    const hip_bfloat16* d_a, const hip_bfloat16* z_pre, hip_bfloat16* d_z,
    size_t n, hipStream_t stream) {
    if (n == 0) return;
    hipLaunchKernelGGL(k_train_relu2_bwd_bf16, dim3((n + 255) / 256), dim3(256), 0, stream,
                       d_a, z_pre, d_z, n);
}

void launch_train_loop_entry_seam_fwd_bf16(
    const hip_bfloat16* state, const hip_bfloat16* input_h,
    const hip_bfloat16* entry_norm_w, const float* seam_table, int row_idx,
    hip_bfloat16* loop_input_out, hip_bfloat16* x_out,
    int T, int H, float eps, int loop, hipStream_t stream) {
    if (T <= 0) return;
    const float* srow = seam_table + static_cast<size_t>(row_idx) * (4 * H);
    hipLaunchKernelGGL(k_train_loop_entry_seam_fwd_bf16, dim3(T), dim3(256), 0, stream,
                       state, input_h, entry_norm_w, srow, loop_input_out, x_out,
                       T, H, eps, loop);
}

void launch_train_loop_entry_seam_bwd_bf16(
    const hip_bfloat16* d_x_in, const hip_bfloat16* d_loop_input_proj,
    const hip_bfloat16* loop_input, const hip_bfloat16* entry_norm_w,
    const float* seam_table, int row_idx,
    hip_bfloat16* d_state_accum, hip_bfloat16* d_input_h_accum,
    int T, int H, float eps, int loop, hipStream_t stream) {
    if (T <= 0) return;
    const float* srow = seam_table + static_cast<size_t>(row_idx) * (4 * H);
    hipLaunchKernelGGL(k_train_loop_entry_seam_bwd_bf16, dim3(T), dim3(256), 0, stream,
                       d_x_in, d_loop_input_proj, loop_input, entry_norm_w, srow,
                       d_state_accum, d_input_h_accum, T, H, eps, loop);
}

void launch_train_state_update_exit_fwd_bf16(
    const hip_bfloat16* state_in, const hip_bfloat16* x,
    const hip_bfloat16* proj_logits, const hip_bfloat16* base_alpha_raw,
    const float* seam_table, int row_idx, hip_bfloat16* state_out,
    int T, int H, hipStream_t stream) {
    if (T <= 0) return;
    const float* exit_gate = seam_table + static_cast<size_t>(row_idx) * (4 * H) + 2 * H;
    size_t total = static_cast<size_t>(T) * H;
    hipLaunchKernelGGL(k_train_state_update_exit_fwd_bf16, dim3((total + 255) / 256), dim3(256), 0, stream,
                       state_in, x, proj_logits, base_alpha_raw, exit_gate, state_out, T, H);
}

void launch_train_state_update_exit_bwd_bf16(
    const hip_bfloat16* d_state_out, const hip_bfloat16* state_in,
    const hip_bfloat16* x, const hip_bfloat16* proj_logits,
    const hip_bfloat16* base_alpha_raw, const float* seam_table, int row_idx,
    hip_bfloat16* d_x_out, hip_bfloat16* d_state_in_out, hip_bfloat16* d_proj_logits_out,
    int T, int H, hipStream_t stream) {
    if (T <= 0) return;
    const float* exit_gate = seam_table + static_cast<size_t>(row_idx) * (4 * H) + 2 * H;
    size_t total = static_cast<size_t>(T) * H;
    hipLaunchKernelGGL(k_train_state_update_exit_bwd_bf16, dim3((total + 255) / 256), dim3(256), 0, stream,
                       d_state_out, state_in, x, proj_logits, base_alpha_raw, exit_gate,
                       d_x_out, d_state_in_out, d_proj_logits_out, T, H);
}

void launch_train_gdp_conv1d_silu_fwd_bf16(
    const hip_bfloat16* in_proj, int in_proj_stride, int conv_col_off,
    const hip_bfloat16* conv_w, hip_bfloat16* conv_out, const int32_t* doc_ids,
    int B, int S, int conv_dim, hipStream_t stream) {
    if (B <= 0 || S <= 0) return;
    dim3 grid((conv_dim + 255) / 256, B);
    hipLaunchKernelGGL(k_train_gdp_conv1d_silu_fwd_bf16, grid, dim3(256), 0, stream,
                       in_proj, in_proj_stride, conv_col_off, conv_w, conv_out,
                       doc_ids, B, S, conv_dim);
}

void launch_train_gdp_conv1d_silu_bwd_bf16(
    const hip_bfloat16* d_conv_out, const hip_bfloat16* in_proj,
    int in_proj_stride, int conv_col_off, const hip_bfloat16* conv_w,
    hip_bfloat16* d_in_proj, const int32_t* doc_ids,
    int B, int S, int conv_dim, hipStream_t stream) {
    if (B <= 0 || S <= 0) return;
    dim3 grid((conv_dim + 255) / 256, B);
    hipLaunchKernelGGL(k_train_gdp_conv1d_silu_bwd_bf16, grid, dim3(256), 0, stream,
                       d_conv_out, in_proj, in_proj_stride, conv_col_off, conv_w,
                       d_in_proj, doc_ids, B, S, conv_dim);
}

void launch_train_gdp_gated_group_rmsnorm_bwd_bf16(
    const hip_bfloat16* d_out, const hip_bfloat16* x,
    const hip_bfloat16* in_proj, int in_proj_stride,
    const hip_bfloat16* w, hip_bfloat16* d_x, hip_bfloat16* d_in_proj,
    int T, int value_dim, int group_size, float eps, hipStream_t stream) {
    if (T <= 0) return;
    int num_groups = value_dim / group_size;
    hipLaunchKernelGGL(k_train_gdp_gated_group_rmsnorm_bwd_bf16,
                       dim3(T, num_groups), dim3(128), 0, stream,
                       d_out, x, in_proj, in_proj_stride, w, d_x, d_in_proj,
                       T, value_dim, group_size, eps);
}

} // namespace d2s

#endif // D2S_USE_HIP
