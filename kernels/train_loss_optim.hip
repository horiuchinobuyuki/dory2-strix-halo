#include "d2s/train_kernels.hpp"

#if D2S_USE_HIP

#include "d2s/hip_runtime.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace d2s {

namespace {

static constexpr float kLog2E = 1.4426950408889634074f;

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

__device__ __forceinline__ float warp_max32(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
}

__device__ __forceinline__ float warp_sum32(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

__device__ __forceinline__ float block_max256(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_max32(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = -1e30f;
    if (wid == 0) {
        out = (lane < 8) ? smem[lane] : -1e30f;
        out = warp_max32(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads(); // Prevent WAR hazard before caller reuses smem in next block reduction!
    return res;
}

__device__ __forceinline__ float block_sum256(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_sum32(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        out = (lane < 8) ? smem[lane] : 0.0f;
        out = warp_sum32(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads(); // Prevent WAR hazard before caller reuses smem in next block reduction!
    return res;
}

// Fast 2-pass uint4 (128-bit) Online Softmax + CE/DPO Backward on BF16 logits [C, V]
__global__ void __launch_bounds__(256) k_train_ce_bwd_vec8_bf16(
    hip_bfloat16* __restrict__ logits,
    const int32_t* __restrict__ targets,
    const float* __restrict__ tok_weights,
    float* __restrict__ out_logp,
    int V, bool write_grad) {

    __shared__ float smem[8];
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    hip_bfloat16* row = logits + static_cast<size_t>(t) * V;
    const int32_t tgt = targets[t];
    const float w = tok_weights ? tok_weights[t] : 0.0f;
    const int n_vec = V >> 3;

    if (tgt < 0) {
        if (tid == 0 && out_logp) out_logp[t] = 0.0f;
        if (write_grad) {
            uint4 zero{0, 0, 0, 0};
            uint4* r4 = reinterpret_cast<uint4*>(row);
            for (int i = tid; i < n_vec; i += 256) r4[i] = zero;
        }
        return;
    }

    // Pass 1: Single-pass FP32 Online Softmax
    float lmax = -1e30f;
    float lsum = 0.0f;
    const uint4* r4 = reinterpret_cast<const uint4*>(row);
    for (int i = tid; i < n_vec; i += 256) {
        uint4 u = r4[i];
        const hip_bfloat16* b = reinterpret_cast<const hip_bfloat16*>(&u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float z = bf16_to_f32(b[j]);
            if (z > lmax) {
                lsum = lsum * exp2f((lmax - z) * kLog2E) + 1.0f;
                lmax = z;
            } else {
                lsum += exp2f((z - lmax) * kLog2E);
            }
        }
    }
    const float gmax = block_max256(lmax, smem);
    lsum *= exp2f((lmax - gmax) * kLog2E);
    const float gsum = block_sum256(lsum, smem);
    const float lse = gmax + logf(fmaxf(gsum, 1e-20f));

    if (tid == 0 && out_logp) {
        if (tgt < V) {
            out_logp[t] = bf16_to_f32(row[tgt]) - lse;
        } else {
            out_logp[t] = 0.0f;
        }
    }
    if (!write_grad) return;

    // Pass 2: Vectorized uint4 write of dL/dz = w * (p - one_hot(tgt))
    uint4* w4 = reinterpret_cast<uint4*>(row);
    for (int i = tid; i < n_vec; i += 256) {
        uint4 u = w4[i];
        hip_bfloat16* b = reinterpret_cast<hip_bfloat16*>(&u);
        const int base_v = i << 3;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float z = bf16_to_f32(b[j]);
            float p = exp2f((z - lse) * kLog2E);
            float dz = w * (p - ((base_v + j == tgt) ? 1.0f : 0.0f));
            b[j] = f32_to_bf16(dz);
        }
        w4[i] = u;
    }
}

// General CE + optional Forward-KL Backward (KL(p_ref || p_student))
__global__ void __launch_bounds__(256) k_train_ce_kl_bwd_bf16(
    hip_bfloat16* __restrict__ logits,
    const hip_bfloat16* __restrict__ ref_logits,
    const int32_t* __restrict__ targets,
    const float* __restrict__ tok_weights,
    float* __restrict__ out_logp,
    float* __restrict__ out_kl,
    int V, float kl_weight, bool write_grad) {

    __shared__ float smem[8];
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    hip_bfloat16* row = logits + static_cast<size_t>(t) * V;
    const hip_bfloat16* rrow = ref_logits ? (ref_logits + static_cast<size_t>(t) * V) : nullptr;
    const int32_t tgt = targets[t];
    const float w = tok_weights ? tok_weights[t] : 0.0f;
    const bool do_kl = (rrow != nullptr && kl_weight > 0.0f);

    if (tgt < 0) {
        if (tid == 0) {
            if (out_logp) out_logp[t] = 0.0f;
            if (out_kl) out_kl[t] = 0.0f;
        }
        if (write_grad) {
            for (int v = tid; v < V; v += 256) row[v] = f32_to_bf16(0.0f);
        }
        return;
    }

    float lmax = -1e30f, lsum = 0.0f;
    float rmax = -1e30f, rsum = 0.0f;
    for (int v = tid; v < V; v += 256) {
        float z = bf16_to_f32(row[v]);
        if (z > lmax) {
            lsum = lsum * exp2f((lmax - z) * kLog2E) + 1.0f;
            lmax = z;
        } else {
            lsum += exp2f((z - lmax) * kLog2E);
        }
        if (do_kl) {
            float rz = bf16_to_f32(rrow[v]);
            if (rz > rmax) {
                rsum = rsum * exp2f((rmax - rz) * kLog2E) + 1.0f;
                rmax = rz;
            } else {
                rsum += exp2f((rz - rmax) * kLog2E);
            }
        }
    }
    const float gmax = block_max256(lmax, smem);
    lsum *= exp2f((lmax - gmax) * kLog2E);
    const float lse = gmax + logf(fmaxf(block_sum256(lsum, smem), 1e-20f));

    float rlse = 0.0f;
    if (do_kl) {
        const float grmax = block_max256(rmax, smem);
        rsum *= exp2f((rmax - grmax) * kLog2E);
        rlse = grmax + logf(fmaxf(block_sum256(rsum, smem), 1e-20f));
    }

    if (tid == 0 && out_logp) {
        out_logp[t] = (tgt < V) ? (bf16_to_f32(row[tgt]) - lse) : 0.0f;
    }

    float local_kl = 0.0f;
    for (int v = tid; v < V; v += 256) {
        float z = bf16_to_f32(row[v]);
        float p = exp2f((z - lse) * kLog2E);
        float dz = w * (p - ((v == tgt) ? 1.0f : 0.0f));
        if (do_kl) {
            float rz = bf16_to_f32(rrow[v]);
            float log_pr = rz - rlse;
            float pr = exp2f(log_pr * kLog2E);
            local_kl += pr * (log_pr - (z - lse));
            dz += kl_weight * (p - pr);
        }
        if (write_grad) row[v] = f32_to_bf16(dz);
    }
    if (out_kl) {
        float gkl = do_kl ? block_sum256(local_kl, smem) : 0.0f;
        if (tid == 0) out_kl[t] = gkl;
    }
}

__global__ void k_train_gather_rows_bf16(const hip_bfloat16* __restrict__ src,
                                         hip_bfloat16* __restrict__ dst,
                                         const int32_t* __restrict__ idx,
                                         int N_valid, int D) {
    int i = static_cast<int>(blockIdx.x);
    if (i >= N_valid) return;
    int src_row = idx[i];
    if ((D & 7) == 0) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src + static_cast<size_t>(src_row) * D);
        uint4* d4 = reinterpret_cast<uint4*>(dst + static_cast<size_t>(i) * D);
        int n4 = D >> 3;
        for (int j = threadIdx.x; j < n4; j += blockDim.x) d4[j] = s4[j];
    } else {
        const hip_bfloat16* s = src + static_cast<size_t>(src_row) * D;
        hip_bfloat16* d = dst + static_cast<size_t>(i) * D;
        for (int j = threadIdx.x; j < D; j += blockDim.x) d[j] = s[j];
    }
}

__global__ void k_train_scatter_rows_bf16(const hip_bfloat16* __restrict__ src,
                                          hip_bfloat16* __restrict__ dst,
                                          const int32_t* __restrict__ idx,
                                          int N_valid, int D) {
    int i = static_cast<int>(blockIdx.x);
    if (i >= N_valid) return;
    int dst_row = idx[i];
    if ((D & 7) == 0) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src + static_cast<size_t>(i) * D);
        uint4* d4 = reinterpret_cast<uint4*>(dst + static_cast<size_t>(dst_row) * D);
        int n4 = D >> 3;
        for (int j = threadIdx.x; j < n4; j += blockDim.x) d4[j] = s4[j];
    } else {
        const hip_bfloat16* s = src + static_cast<size_t>(i) * D;
        hip_bfloat16* d = dst + static_cast<size_t>(dst_row) * D;
        for (int j = threadIdx.x; j < D; j += blockDim.x) d[j] = s[j];
    }
}

__global__ void k_train_scale_rows_bf16(hip_bfloat16* __restrict__ x,
                                        const float* __restrict__ row_scales,
                                        int M, int D) {
    int t = static_cast<int>(blockIdx.x);
    if (t >= M) return;
    float s = row_scales[t];
    hip_bfloat16* row = x + static_cast<size_t>(t) * D;
    if ((D & 7) == 0) {
        uint4* r4 = reinterpret_cast<uint4*>(row);
        int n4 = D >> 3;
        for (int j = threadIdx.x; j < n4; j += blockDim.x) {
            uint4 u = r4[j];
            hip_bfloat16* b = reinterpret_cast<hip_bfloat16*>(&u);
            #pragma unroll
            for (int k = 0; k < 8; ++k) b[k] = f32_to_bf16(bf16_to_f32(b[k]) * s);
            r4[j] = u;
        }
    } else {
        for (int j = threadIdx.x; j < D; j += blockDim.x) {
            row[j] = f32_to_bf16(bf16_to_f32(row[j]) * s);
        }
    }
}

__global__ void k_train_add_bf16_to_f32(float* __restrict__ dst,
                                        const hip_bfloat16* __restrict__ src,
                                        size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += bf16_to_f32(src[i]);
}

__global__ void k_train_f32_to_bf16(const float* __restrict__ src,
                                    hip_bfloat16* __restrict__ dst,
                                    size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(src[i]);
}

__global__ void k_train_add_bf16(hip_bfloat16* __restrict__ dst,
                                 const hip_bfloat16* __restrict__ src,
                                 size_t n, float alpha) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = f32_to_bf16(fmaf(alpha, bf16_to_f32(src[i]), bf16_to_f32(dst[i])));
    }
}

__global__ void k_train_adamw_step(
    float* __restrict__ w_f32,
    hip_bfloat16* __restrict__ w_bf16,
    float* __restrict__ grad_f32,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    size_t n, float lr, float beta1, float beta2, float eps, float wd,
    float bc1_inv, float bc2_inv, float grad_scale) {

    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = grad_f32[i] * grad_scale;
    float m = beta1 * m_buf[i] + (1.0f - beta1) * g;
    float v = beta2 * v_buf[i] + (1.0f - beta2) * g * g;
    m_buf[i] = m;
    v_buf[i] = v;

    float m_hat = m * bc1_inv;
    float v_hat = v * bc2_inv;
    float w = w_f32[i];
    w = w * (1.0f - lr * wd) - lr * m_hat / (sqrtf(v_hat) + eps);
    w_f32[i] = w;
    w_bf16[i] = f32_to_bf16(w);
    grad_f32[i] = 0.0f;
}

__global__ void __launch_bounds__(256) k_train_grad_norm_sq(
    const float* __restrict__ g, float* __restrict__ out_sq, size_t n) {
    __shared__ float smem[8];
    float acc = 0.0f;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n; i += stride) {
        float v = g[i];
        acc = fmaf(v, v, acc);
    }
    acc = warp_sum32(acc);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x < 8) {
        float v = smem[threadIdx.x];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (threadIdx.x == 0) atomicAdd(out_sq, v);
    }
}

} // namespace

void launch_train_ce_kl_bwd_bf16(
    hip_bfloat16* logits_bf16, const hip_bfloat16* ref_logits_bf16,
    const int32_t* targets, const float* tok_weights,
    float* out_logp, float* out_kl,
    int C, int V, float kl_weight, bool write_grad, hipStream_t stream) {
    if (C <= 0) return;
    if ((ref_logits_bf16 == nullptr || kl_weight <= 0.0f) && (V & 7) == 0) {
        if (out_kl) {
            D2S_HIP_CHECK(hipMemsetAsync(out_kl, 0, static_cast<size_t>(C) * sizeof(float), stream));
        }
        hipLaunchKernelGGL(k_train_ce_bwd_vec8_bf16, dim3(C), dim3(256), 0, stream,
                           logits_bf16, targets, tok_weights, out_logp, V, write_grad);
    } else {
        hipLaunchKernelGGL(k_train_ce_kl_bwd_bf16, dim3(C), dim3(256), 0, stream,
                           logits_bf16, ref_logits_bf16, targets, tok_weights,
                           out_logp, out_kl, V, kl_weight, write_grad);
    }
}

void launch_train_gather_rows_bf16(const hip_bfloat16* src, hip_bfloat16* dst,
                                   const int32_t* idx, int N_valid, int D, hipStream_t stream) {
    if (N_valid <= 0) return;
    hipLaunchKernelGGL(k_train_gather_rows_bf16, dim3(N_valid), dim3(256), 0, stream,
                       src, dst, idx, N_valid, D);
}

void launch_train_scatter_rows_bf16(const hip_bfloat16* src, hip_bfloat16* dst,
                                    const int32_t* idx, int N_valid, int D, hipStream_t stream) {
    if (N_valid <= 0) return;
    hipLaunchKernelGGL(k_train_scatter_rows_bf16, dim3(N_valid), dim3(256), 0, stream,
                       src, dst, idx, N_valid, D);
}

void launch_train_scale_rows_bf16(hip_bfloat16* x, const float* row_scales,
                                  int M, int D, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(k_train_scale_rows_bf16, dim3(M), dim3(256), 0, stream,
                       x, row_scales, M, D);
}

void launch_train_add_bf16_to_f32(float* dst_f32, const hip_bfloat16* src_bf16,
                                  size_t n, hipStream_t stream) {
    if (n == 0) return;
    hipLaunchKernelGGL(k_train_add_bf16_to_f32, dim3((n + 255) / 256), dim3(256), 0, stream,
                       dst_f32, src_bf16, n);
}

void launch_train_f32_to_bf16(const float* src_f32, hip_bfloat16* dst_bf16,
                              size_t n, hipStream_t stream) {
    if (n == 0) return;
    hipLaunchKernelGGL(k_train_f32_to_bf16, dim3((n + 255) / 256), dim3(256), 0, stream,
                       src_f32, dst_bf16, n);
}

void launch_train_add_bf16(hip_bfloat16* dst, const hip_bfloat16* src,
                           size_t n, float alpha, hipStream_t stream) {
    if (n == 0) return;
    hipLaunchKernelGGL(k_train_add_bf16, dim3((n + 255) / 256), dim3(256), 0, stream,
                       dst, src, n, alpha);
}

void launch_train_adamw_step(
    float* w_f32, hip_bfloat16* w_bf16, float* grad_f32,
    float* m_buf, float* v_buf,
    size_t n, float lr, float beta1, float beta2, float eps, float wd,
    int step, float grad_scale, hipStream_t stream) {
    if (n == 0) return;
    float bc1_inv = 1.0f / (1.0f - powf(beta1, static_cast<float>(step)));
    float bc2_inv = 1.0f / (1.0f - powf(beta2, static_cast<float>(step)));
    hipLaunchKernelGGL(k_train_adamw_step, dim3((n + 255) / 256), dim3(256), 0, stream,
                       w_f32, w_bf16, grad_f32, m_buf, v_buf, n,
                       lr, beta1, beta2, eps, wd, bc1_inv, bc2_inv, grad_scale);
}

void launch_train_grad_norm_sq(const float* grad_f32, float* d_out_sq,
                               size_t n, hipStream_t stream) {
    if (n == 0) return;
    D2S_HIP_CHECK(hipMemsetAsync(d_out_sq, 0, sizeof(float), stream));
    int blocks = static_cast<int>(std::min<size_t>((n + 255) / 256, 512));
    hipLaunchKernelGGL(k_train_grad_norm_sq, dim3(blocks), dim3(256), 0, stream,
                       grad_f32, d_out_sq, n);
}

} // namespace d2s

#endif // D2S_USE_HIP
