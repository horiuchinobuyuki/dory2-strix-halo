#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>

#if D2S_USE_HIP
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hipblaslt/hipblaslt.h>
#include "d2s/hip_runtime.hpp"

namespace d2s {

// Pure hipBLASLt BF16 (HIP_R_16BF, COMPUTE_32F) GEMM dispatcher for Dory 2.0-4B Training.
// Strictly avoids rocblas_gemm_ex f16->f32 slow paths on gfx1151!
class TrainBlas {
public:
    TrainBlas() = default;
    ~TrainBlas() { destroy(); }

    TrainBlas(const TrainBlas&) = delete;
    TrainBlas& operator=(const TrainBlas&) = delete;

    void init(hipStream_t stream);
    void destroy();

    // Row-major: Y[M, N] = alpha * X[M, K] @ W[N, K]^T + beta * Y[M, N]
    void forward_tn(const hip_bfloat16* x, const hip_bfloat16* w, hip_bfloat16* y,
                    int M, int N, int K, float alpha, float beta, hipStream_t stream);

    // Row-major: dX[M, K] = alpha * dY[M, N] @ W[N, K] + beta * dX[M, K]
    void backward_dx(const hip_bfloat16* dy, const hip_bfloat16* w, hip_bfloat16* dx,
                     int M, int N, int K, float alpha, float beta, hipStream_t stream);

    // Row-major FP32 output (e.g. LoRA dA[R, K], dB[N, R]):
    //   dW[N, K] = alpha * dY[M, N]^T @ X[M, K] + beta * dW[N, K]
    // Uses hipBLASLt BF16->F32 (COMPUTE_32F) or BF16->BF16 + exact FP32 accumulation.
    void backward_dw_f32(const hip_bfloat16* dy, const hip_bfloat16* x, float* dw,
                         int M, int N, int K, float alpha, float beta, hipStream_t stream);

private:
    struct PlanKey {
        int tag;
        int m_cm, n_cm, k_cm;
        int opA, opB;
        int out_f32;
        bool operator==(const PlanKey& o) const {
            return tag == o.tag && m_cm == o.m_cm && n_cm == o.n_cm && k_cm == o.k_cm &&
                   opA == o.opA && opB == o.opB && out_f32 == o.out_f32;
        }
    };
    struct PlanHash {
        size_t operator()(const PlanKey& k) const {
            size_t h = static_cast<size_t>(k.m_cm) * 2654435761ULL;
            h ^= static_cast<size_t>(k.n_cm) * 2246822519ULL + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.k_cm) * 3266489917ULL + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>((k.tag << 4) | (k.opA << 2) | (k.opB << 1) | k.out_f32);
            return h;
        }
    };
    struct Plan {
        hipblasLtMatmulDesc_t desc = nullptr;
        hipblasLtMatrixLayout_t layA = nullptr;
        hipblasLtMatrixLayout_t layB = nullptr;
        hipblasLtMatrixLayout_t layC = nullptr;
        hipblasLtMatmulAlgo_t algo{};
        bool valid = false;
    };

    const Plan& get_plan(int tag, int m_cm, int n_cm, int k_cm,
                         hipblasOperation_t opA, hipblasOperation_t opB,
                         int lda, int ldb, int ldc, bool out_f32);

    hipblasLtHandle_t handle_ = nullptr;
    hipblasLtMatmulPreference_t pref_ = nullptr;
    DeviceBuffer ws_;
    DeviceBuffer dw_tmp_bf16_;
    size_t ws_bytes_ = 32ULL * 1024 * 1024;
    std::unordered_map<PlanKey, Plan, PlanHash> cache_;
};

} // namespace d2s

#endif // D2S_USE_HIP
