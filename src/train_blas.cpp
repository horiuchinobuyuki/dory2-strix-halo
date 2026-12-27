#include "d2s/train_blas.hpp"

#if D2S_USE_HIP

#include "d2s/train_kernels.hpp"
#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace d2s {

void TrainBlas::init(hipStream_t /*stream*/) {
    if (handle_) return;
    D2S_HIPBLAS_CHECK(hipblasLtCreate(&handle_));
    D2S_HIPBLAS_CHECK(hipblasLtMatmulPreferenceCreate(&pref_));
    ws_.allocate(ws_bytes_);
    D2S_HIPBLAS_CHECK(hipblasLtMatmulPreferenceSetAttribute(
        pref_, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes_, sizeof(ws_bytes_)));
}

void TrainBlas::destroy() {
    for (auto& kv : cache_) {
        if (kv.second.desc) hipblasLtMatmulDescDestroy(kv.second.desc);
        if (kv.second.layA) hipblasLtMatrixLayoutDestroy(kv.second.layA);
        if (kv.second.layB) hipblasLtMatrixLayoutDestroy(kv.second.layB);
        if (kv.second.layC) hipblasLtMatrixLayoutDestroy(kv.second.layC);
    }
    cache_.clear();
    if (pref_) {
        hipblasLtMatmulPreferenceDestroy(pref_);
        pref_ = nullptr;
    }
    if (handle_) {
        hipblasLtDestroy(handle_);
        handle_ = nullptr;
    }
    ws_.free();
    dw_tmp_bf16_.free();
}

const TrainBlas::Plan& TrainBlas::get_plan(int tag, int m_cm, int n_cm, int k_cm,
                                           hipblasOperation_t opA, hipblasOperation_t opB,
                                           int lda, int ldb, int ldc, bool out_f32) {
    PlanKey key{tag, m_cm, n_cm, k_cm, static_cast<int>(opA), static_cast<int>(opB), out_f32 ? 1 : 0};
    if (auto it = cache_.find(key); it != cache_.end()) return it->second;

    Plan p;
    D2S_HIPBLAS_CHECK(hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    D2S_HIPBLAS_CHECK(hipblasLtMatmulDescSetAttribute(
        p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
    D2S_HIPBLAS_CHECK(hipblasLtMatmulDescSetAttribute(
        p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));

    int rowsA = (opA == HIPBLAS_OP_N) ? m_cm : k_cm;
    int colsA = (opA == HIPBLAS_OP_N) ? k_cm : m_cm;
    int rowsB = (opB == HIPBLAS_OP_N) ? k_cm : n_cm;
    int colsB = (opB == HIPBLAS_OP_N) ? n_cm : k_cm;

    hipDataType c_type = out_f32 ? HIP_R_32F : HIP_R_16BF;
    D2S_HIPBLAS_CHECK(hipblasLtMatrixLayoutCreate(&p.layA, HIP_R_16BF, rowsA, colsA, lda));
    D2S_HIPBLAS_CHECK(hipblasLtMatrixLayoutCreate(&p.layB, HIP_R_16BF, rowsB, colsB, ldb));
    D2S_HIPBLAS_CHECK(hipblasLtMatrixLayoutCreate(&p.layC, c_type, m_cm, n_cm, ldc));

    hipblasLtMatmulHeuristicResult_t res[4];
    int ret = 0;
    hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(
        handle_, p.desc, p.layA, p.layB, p.layC, p.layC, pref_, 4, res, &ret);
    if (st == HIPBLAS_STATUS_SUCCESS && ret > 0) {
        p.algo = res[0].algo;
        p.valid = true;
    } else {
        p.valid = false;
    }
    return cache_.emplace(key, p).first->second;
}

// Row-major: Y[M, N] = alpha * X[M, K] @ W[N, K]^T + beta * Y[M, N]
// Col-major: Y_cm[N, M] = W_cm[K, N]^T @ X_cm[K, M] -> m_cm=N, n_cm=M, k_cm=K, opA=T, opB=N
void TrainBlas::forward_tn(const hip_bfloat16* x, const hip_bfloat16* w, hip_bfloat16* y,
                           int M, int N, int K, float alpha, float beta, hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const auto& p = get_plan(0, N, M, K, HIPBLAS_OP_T, HIPBLAS_OP_N, K, K, N, /*out_f32=*/false);
    if (!p.valid) {
        throw std::runtime_error("TrainBlas::forward_tn: hipBLASLt heuristic failed for M=" +
                                 std::to_string(M) + " N=" + std::to_string(N) + " K=" + std::to_string(K));
    }
    D2S_HIPBLAS_CHECK(hipblasLtMatmul(
        handle_, p.desc, &alpha, w, p.layA, x, p.layB, &beta,
        y, p.layC, y, p.layC, &p.algo, ws_.ptr, ws_bytes_, stream));
}

// Row-major: dX[M, K] = alpha * dY[M, N] @ W[N, K] + beta * dX[M, K]
// Col-major: dX_cm[K, M] = W_cm[K, N] @ dY_cm[N, M] -> m_cm=K, n_cm=M, k_cm=N, opA=N, opB=N
void TrainBlas::backward_dx(const hip_bfloat16* dy, const hip_bfloat16* w, hip_bfloat16* dx,
                            int M, int N, int K, float alpha, float beta, hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const auto& p = get_plan(1, K, M, N, HIPBLAS_OP_N, HIPBLAS_OP_N, K, N, K, /*out_f32=*/false);
    if (!p.valid) {
        throw std::runtime_error("TrainBlas::backward_dx: hipBLASLt heuristic failed for M=" +
                                 std::to_string(M) + " N=" + std::to_string(N) + " K=" + std::to_string(K));
    }
    D2S_HIPBLAS_CHECK(hipblasLtMatmul(
        handle_, p.desc, &alpha, w, p.layA, dy, p.layB, &beta,
        dx, p.layC, dx, p.layC, &p.algo, ws_.ptr, ws_bytes_, stream));
}

// Row-major: dW[N, K] = alpha * dY[M, N]^T @ X[M, K] + beta * dW[N, K]
// Col-major: dW_cm[K, N] = X_cm[K, M] @ dY_cm[N, M]^T -> m_cm=K, n_cm=N, k_cm=M, opA=N, opB=T
void TrainBlas::backward_dw_f32(const hip_bfloat16* dy, const hip_bfloat16* x, float* dw,
                                int M, int N, int K, float alpha, float beta, hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    // Try direct hipBLASLt BF16 -> FP32 (exact FP32 accumulation, zero BF16 rounding on small LoRA grads!)
    const auto& p32 = get_plan(2, K, N, M, HIPBLAS_OP_N, HIPBLAS_OP_T, K, N, K, /*out_f32=*/true);
    if (p32.valid) {
        hipblasStatus_t st = hipblasLtMatmul(
            handle_, p32.desc, &alpha, x, p32.layA, dy, p32.layB, &beta,
            dw, p32.layC, dw, p32.layC, &p32.algo, ws_.ptr, ws_bytes_, stream);
        if (st == HIPBLAS_STATUS_SUCCESS) return;
    }
    // Fallback: hipBLASLt BF16 -> BF16 temp + FP32 accumulation
    const size_t elems = static_cast<size_t>(N) * K;
    dw_tmp_bf16_.ensure(elems * sizeof(hip_bfloat16));
    const auto& p16 = get_plan(3, K, N, M, HIPBLAS_OP_N, HIPBLAS_OP_T, K, N, K, /*out_f32=*/false);
    if (!p16.valid) {
        throw std::runtime_error("TrainBlas::backward_dw_f32: hipBLASLt heuristic failed");
    }
    float zero = 0.0f;
    D2S_HIPBLAS_CHECK(hipblasLtMatmul(
        handle_, p16.desc, &alpha, x, p16.layA, dy, p16.layB, &zero,
        dw_tmp_bf16_.as<hip_bfloat16>(), p16.layC, dw_tmp_bf16_.as<hip_bfloat16>(), p16.layC,
        &p16.algo, ws_.ptr, ws_bytes_, stream));
    if (beta == 0.0f) {
        D2S_HIP_CHECK(hipMemsetAsync(dw, 0, elems * sizeof(float), stream));
    }
    launch_train_add_bf16_to_f32(dw, dw_tmp_bf16_.as<hip_bfloat16>(), elems, stream);
}

} // namespace d2s

#endif // D2S_USE_HIP
