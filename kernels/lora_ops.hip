#include "d2s/kernels_hip.hpp"

#if D2S_USE_HIP

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>

namespace d2s {

namespace {

constexpr int kWaveSize = 32;

__device__ __forceinline__ float bf16_to_f32(hip_bfloat16 v) {
    return static_cast<float>(v);
}

__device__ __forceinline__ hip_bfloat16 f32_to_bf16(float v) {
    return hip_bfloat16(v);
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// Stage 1: Multi-LoRA Shrink (BGMV/SGMV)
//   mid[t, r] = scale[aid] * sum_{k=0}^{K-1} x[t, k] * A_aid[r, k]   (FP32 output)
// Grid:  ( (max_rank + 3) / 4, T )
// Block: 128 threads (4 Wave32s, 1 Wave32 per output rank row r)
// Tokens with aid == 0 or A_ptrs[aid] == nullptr exit immediately (zero memory traffic!).
__global__ void lora_shrink_bgmv_bf16_kernel(const hip_bfloat16* __restrict__ x,
                                             const hip_bfloat16* const* __restrict__ a_ptrs,
                                             const int32_t* __restrict__ adapter_ranks,
                                             const float* __restrict__ adapter_scales,
                                             const int32_t* __restrict__ token_adapter_ids,
                                             float* __restrict__ mid_f32,
                                             int T, int K, int max_rank, int num_adapters) {
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T) return;
    const int aid = token_adapter_ids[t];
    if (aid <= 0 || aid >= num_adapters) return;

    const hip_bfloat16* A = a_ptrs[aid];
    if (A == nullptr) return;
    const int rank = adapter_ranks[aid];

    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.x) * 4 + wid;
    if (r >= rank || r >= max_rank) return;

    const hip_bfloat16* xr = x + static_cast<size_t>(t) * K;
    const hip_bfloat16* ar = A + static_cast<size_t>(r) * K;

    float acc = 0.0f;
    if ((K & 7) == 0) {
        const int k8 = K >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        const uint4* a4 = reinterpret_cast<const uint4*>(ar);
        for (int i = lane; i < k8; i += kWaveSize) {
            uint4 vx = x4[i];
            uint4 va = a4[i];
            const hip_bfloat16* xb = reinterpret_cast<const hip_bfloat16*>(&vx);
            const hip_bfloat16* ab = reinterpret_cast<const hip_bfloat16*>(&va);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                acc = fmaf(bf16_to_f32(xb[u]), bf16_to_f32(ab[u]), acc);
            }
        }
    } else {
        for (int k = lane; k < K; k += kWaveSize) {
            acc = fmaf(bf16_to_f32(xr[k]), bf16_to_f32(ar[k]), acc);
        }
    }

    acc = wave32_sum(acc);
    if (lane == 0) {
        mid_f32[static_cast<size_t>(t) * max_rank + r] = acc * adapter_scales[aid];
    }
}

// Stage 2: Multi-LoRA Expand (BGMV/SGMV, coalesced B_T[rank, N] layout, 128-bit uint4 vectorized!)
//   y[t, n] += sum_{r=0}^{rank-1} mid[t, r] * B_T_aid[r, n]
// Grid:  ( ((N/8) + 255) / 256, T )   when (N & 7) == 0
// Block: 256 threads
__global__ void lora_expand_bgmv_bf16_vec8_kernel(const float* __restrict__ mid_f32,
                                                  const hip_bfloat16* const* __restrict__ bt_ptrs,
                                                  const int32_t* __restrict__ adapter_ranks,
                                                  const int32_t* __restrict__ token_adapter_ids,
                                                  hip_bfloat16* __restrict__ y,
                                                  int T, int N, int max_rank, int num_adapters) {
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T) return;
    const int aid = token_adapter_ids[t];
    if (aid <= 0 || aid >= num_adapters) return;

    const hip_bfloat16* BT = bt_ptrs[aid];
    if (BT == nullptr) return;
    const int rank = adapter_ranks[aid];
    if (rank <= 0) return;

    __shared__ float s_mid[64];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < rank && tid < 64) {
        s_mid[tid] = mid_f32[static_cast<size_t>(t) * max_rank + tid];
    }
    __syncthreads();

    const int n8 = N >> 3;
    const int col8 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
    if (col8 >= n8) return;

    const uint4* bt4 = reinterpret_cast<const uint4*>(BT);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int lim = (rank < 64) ? rank : 64;

    for (int r = 0; r < lim; ++r) {
        float m = s_mid[r];
        uint4 vb = bt4[static_cast<size_t>(r) * n8 + col8];
        const hip_bfloat16* bb = reinterpret_cast<const hip_bfloat16*>(&vb);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            acc[u] = fmaf(m, bf16_to_f32(bb[u]), acc[u]);
        }
    }
    // Support ranks > 64 gracefully if ever used
    for (int r = 64; r < rank; ++r) {
        float m = mid_f32[static_cast<size_t>(t) * max_rank + r];
        uint4 vb = bt4[static_cast<size_t>(r) * n8 + col8];
        const hip_bfloat16* bb = reinterpret_cast<const hip_bfloat16*>(&vb);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            acc[u] = fmaf(m, bf16_to_f32(bb[u]), acc[u]);
        }
    }

    uint4* y4 = reinterpret_cast<uint4*>(y + static_cast<size_t>(t) * N);
    uint4 vy = y4[col8];
    hip_bfloat16* yb = reinterpret_cast<hip_bfloat16*>(&vy);
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        yb[u] = f32_to_bf16(bf16_to_f32(yb[u]) + acc[u]);
    }
    y4[col8] = vy;
}

__global__ void lora_expand_bgmv_bf16_scalar_kernel(const float* __restrict__ mid_f32,
                                                    const hip_bfloat16* const* __restrict__ bt_ptrs,
                                                    const int32_t* __restrict__ adapter_ranks,
                                                    const int32_t* __restrict__ token_adapter_ids,
                                                    hip_bfloat16* __restrict__ y,
                                                    int T, int N, int max_rank, int num_adapters) {
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T) return;
    const int aid = token_adapter_ids[t];
    if (aid <= 0 || aid >= num_adapters) return;

    const hip_bfloat16* BT = bt_ptrs[aid];
    if (BT == nullptr) return;
    const int rank = adapter_ranks[aid];
    if (rank <= 0) return;

    const int n = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (n >= N) return;

    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        acc = fmaf(mid_f32[static_cast<size_t>(t) * max_rank + r],
                   bf16_to_f32(BT[static_cast<size_t>(r) * N + n]), acc);
    }
    size_t idx = static_cast<size_t>(t) * N + n;
    y[idx] = f32_to_bf16(bf16_to_f32(y[idx]) + acc);
}

} // namespace

void launch_multi_lora_bgmv_bf16(const hip_bfloat16* x,
                                 const hip_bfloat16* const* a_ptrs,
                                 const hip_bfloat16* const* bt_ptrs,
                                 const int32_t* adapter_ranks,
                                 const float* adapter_scales,
                                 const int32_t* token_adapter_ids,
                                 float* mid_f32,
                                 hip_bfloat16* y,
                                 int T, int N, int K, int max_rank, int num_adapters,
                                 hipStream_t stream) {
    if (T <= 0 || N <= 0 || K <= 0 || max_rank <= 0 || num_adapters <= 1) return;

    // 1. Shrink: X[T, K] -> mid[T, max_rank] (FP32)
    dim3 shrink_grid((max_rank + 3) / 4, T);
    hipLaunchKernelGGL(lora_shrink_bgmv_bf16_kernel, shrink_grid, dim3(128), 0, stream,
                       x, a_ptrs, adapter_ranks, adapter_scales, token_adapter_ids,
                       mid_f32, T, K, max_rank, num_adapters);

    // 2. Expand: y[T, N] += mid[T, max_rank] @ B_T[rank, N]
    if ((N & 7) == 0) {
        int n8 = N >> 3;
        dim3 exp_grid((n8 + 255) / 256, T);
        hipLaunchKernelGGL(lora_expand_bgmv_bf16_vec8_kernel, exp_grid, dim3(256), 0, stream,
                           mid_f32, bt_ptrs, adapter_ranks, token_adapter_ids,
                           y, T, N, max_rank, num_adapters);
    } else {
        dim3 exp_grid((N + 255) / 256, T);
        hipLaunchKernelGGL(lora_expand_bgmv_bf16_scalar_kernel, exp_grid, dim3(256), 0, stream,
                           mid_f32, bt_ptrs, adapter_ranks, token_adapter_ids,
                           y, T, N, max_rank, num_adapters);
    }
}

} // namespace d2s

#endif // D2S_USE_HIP
