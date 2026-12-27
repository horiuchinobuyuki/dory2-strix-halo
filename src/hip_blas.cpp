#include "d2s/hip_runtime.hpp"

#if D2S_USE_HIP

#include "d2s/kernels_hip.hpp"
#include <stdexcept>

namespace d2s {

void HipBlasDispatch::init(hipStream_t /*stream*/) {
    destroy();
    D2S_HIPBLAS_CHECK(hipblasLtCreate(&handle_));
    D2S_HIPBLAS_CHECK(hipblasLtMatmulPreferenceCreate(&pref_));
    workspace_.allocate(workspace_bytes_);
    x_rot_scratch_.allocate(64ULL * 12288 * sizeof(hip_bfloat16)); // Pre-size for decode/verify HIP Graph capture
    D2S_HIPBLAS_CHECK(hipblasLtMatmulPreferenceSetAttribute(
        pref_, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &workspace_bytes_, sizeof(workspace_bytes_)));
}

void HipBlasDispatch::destroy() {
    for (auto& [k, p] : cache_) {
        if (p.layA) hipblasLtMatrixLayoutDestroy(p.layA);
        if (p.layB) hipblasLtMatrixLayoutDestroy(p.layB);
        if (p.layC) hipblasLtMatrixLayoutDestroy(p.layC);
        if (p.desc) hipblasLtMatmulDescDestroy(p.desc);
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
    workspace_.free();
    dequant_w_scratch_.free();
    x_rot_scratch_.free();
    x_i8_scratch_.free();
    x_sc_scratch_.free();
    w_i8_scratch_.free();
    w_sc_scratch_.free();
    c_i32_scratch_.free();
}

void HipBlasDispatch::reserve_x_rot(size_t num_bf16_elems) {
    x_rot_scratch_.ensure(num_bf16_elems * sizeof(hip_bfloat16));
}

const HipBlasDispatch::LtPlan& HipBlasDispatch::get_or_create_plan(
    int M, int N, int K, int mode,
    const void* x, const void* w, void* y, float beta, hipStream_t stream) {
    ShapeKey key{M, N, K, mode};
    auto it = cache_.find(key);
    if (it != cache_.end()) return it->second;

    LtPlan p;
    const bool is_i8 = (mode == 2);
    const hipblasComputeType_t ct = is_i8 ? HIPBLAS_COMPUTE_32I : HIPBLAS_COMPUTE_32F;
    const hipDataType scale_dt = is_i8 ? HIP_R_32I : HIP_R_32F;
    const hipDataType in_dt = is_i8 ? HIP_R_8I : HIP_R_16BF;
    const hipDataType out_dt = is_i8 ? HIP_R_32I : ((mode == 1) ? HIP_R_32F : HIP_R_16BF);

    D2S_HIPBLAS_CHECK(hipblasLtMatmulDescCreate(&p.desc, ct, scale_dt));
    hipblasOperation_t opT = HIPBLAS_OP_T;
    hipblasOperation_t opN = HIPBLAS_OP_N;
    D2S_HIPBLAS_CHECK(hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    D2S_HIPBLAS_CHECK(hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

    // Column-major view of row-major Y[M, N] = X[M, K] @ W[N, K]^T:
    // Y^T[N, M] = W^T^T[N, K] @ X^T[K, M] => A = W (K x N col-maj, opT -> N x K), B = X (K x M col-maj, opN)
    D2S_HIPBLAS_CHECK(hipblasLtMatrixLayoutCreate(&p.layA, in_dt, K, N, K));
    D2S_HIPBLAS_CHECK(hipblasLtMatrixLayoutCreate(&p.layB, in_dt, K, M, K));
    D2S_HIPBLAS_CHECK(hipblasLtMatrixLayoutCreate(&p.layC, out_dt, N, M, N));

    hipblasLtMatmulHeuristicResult_t heur[16];
    int ret = 0;
    hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(
        handle_, p.desc, p.layA, p.layB, p.layC, p.layC, pref_, 16, heur, &ret);
    if (st == HIPBLAS_STATUS_SUCCESS && ret > 0) {
        int best_idx = 0;
        hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
        bool is_capturing = (stream != nullptr &&
                             hipStreamIsCapturing(stream, &cap_st) == hipSuccess &&
                             cap_st != hipStreamCaptureStatusNone);
        bool do_tune = !is_capturing && ret > 1 && M >= 256 && beta == 0.0f &&
                       x != nullptr && w != nullptr && y != nullptr &&
                       (is_i8 || K > N);
        if (do_tune) {
            float fa = 1.0f, fb = 0.0f;
            int32_t ia = 1, ib = 0;
            const void* pa = is_i8 ? static_cast<const void*>(&ia) : static_cast<const void*>(&fa);
            const void* pb = is_i8 ? static_cast<const void*>(&ib) : static_cast<const void*>(&fb);
            float best_ms = 1e30f;
            hipEvent_t e0 = nullptr, e1 = nullptr;
            D2S_HIP_CHECK(hipEventCreate(&e0));
            D2S_HIP_CHECK(hipEventCreate(&e1));
            int lim = std::min(ret, is_i8 ? 6 : 8);
            for (int hi = 0; hi < lim; ++hi) {
                hipblasStatus_t wst = hipblasLtMatmul(
                    handle_, p.desc, pa, w, p.layA, x, p.layB, pb,
                    y, p.layC, y, p.layC, &heur[hi].algo,
                    workspace_.ptr, workspace_bytes_, stream);
                if (wst != HIPBLAS_STATUS_SUCCESS) continue;
                D2S_HIP_CHECK(hipEventRecord(e0, stream));
                D2S_HIPBLAS_CHECK(hipblasLtMatmul(
                    handle_, p.desc, pa, w, p.layA, x, p.layB, pb,
                    y, p.layC, y, p.layC, &heur[hi].algo,
                    workspace_.ptr, workspace_bytes_, stream));
                D2S_HIP_CHECK(hipEventRecord(e1, stream));
                D2S_HIP_CHECK(hipEventSynchronize(e1));
                float ms = 0.0f;
                D2S_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
                if (ms < best_ms) {
                    best_ms = ms;
                    best_idx = hi;
                }
            }
            (void)hipEventDestroy(e0);
            (void)hipEventDestroy(e1);
        }
        p.algo = heur[best_idx].algo;
        p.valid = true;
    }
    return cache_.emplace(key, p).first->second;
}

void HipBlasDispatch::gemm_i8_prefill_chunked(const int8_t* w_i8, const float* w_sc,
                                              const hip_bfloat16* x, bool rotate_x_h128,
                                              hip_bfloat16* y, int M, int N, int K,
                                              float alpha, float beta,
                                              const hip_bfloat16* bias, hipStream_t stream) {
    // Use our fused 90%-silicon-peak INT8 WMMA kernel (BM=128, BN=128, BK=128, zero C_i32 DRAM round-trip!):
    // Single launch for any M — saves 115 MiB c_i32_scratch_ and beats hipBLASLt+epilogue by 25-37%!
    x_i8_scratch_.ensure(static_cast<size_t>(M) * K * sizeof(int8_t));
    x_sc_scratch_.ensure(static_cast<size_t>(M) * sizeof(float));

    int8_t* x_i8 = x_i8_scratch_.as<int8_t>();
    float* x_sc = x_sc_scratch_.as<float>();
    if (rotate_x_h128) {
        launch_hadamard_rotate_128_to_i8_row(x, x_i8, x_sc, M, K, stream);
    } else {
        launch_quantize_bf16_to_i8_row(x, x_i8, x_sc, M, K, stream);
    }
    launch_fused_i8_wmma_prefill(x_i8, w_i8, x_sc, w_sc, y, bias, M, N, K, alpha, beta, stream);
}

void HipBlasDispatch::gemm_bf16(const hip_bfloat16* x,
                                const hip_bfloat16* w,
                                hip_bfloat16* y,
                                int M, int N, int K,
                                float alpha, float beta,
                                const hip_bfloat16* bias,
                                hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    // M == 1: Wave32 vectorized BF16 GEMV (~200 GB/s)
    if (M == 1) {
        launch_bf16_gemv_wave32(x, w, y, bias, M, N, K, alpha, beta, stream);
        return;
    }
    // 2 <= M <= 64: Coalesced Wave32 BF16 WMMA (256B W bursts, ~185-220 GB/s!)
    if (M <= 64 && (K % 128) == 0) {
        launch_bf16_wmma_wave32(x, w, y, bias, M, N, K, alpha, beta, stream);
        return;
    }

    const auto& plan = get_or_create_plan(M, N, K, /*mode=*/0, x, w, y, beta, stream);
    if (!plan.valid) {
        throw std::runtime_error("HipBlasDispatch: no hipBLASLt BF16 heuristic for M=" +
                                 std::to_string(M) + " N=" + std::to_string(N) + " K=" + std::to_string(K));
    }
    D2S_HIPBLAS_CHECK(hipblasLtMatmul(
        handle_, plan.desc,
        &alpha,
        w, plan.layA,
        x, plan.layB,
        &beta,
        y, plan.layC,
        y, plan.layC,
        &plan.algo,
        workspace_.ptr, workspace_bytes_,
        stream));

    if (bias != nullptr) {
        launch_add_bias_bf16(y, bias, M, N, stream);
    }
}

void HipBlasDispatch::gemm_bf16_to_f32(const hip_bfloat16* x,
                                       const hip_bfloat16* w,
                                       float* y_f32,
                                       int M, int N, int K,
                                       hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    if (M == 1) {
        launch_bf16_to_f32_gemv_wave32(x, w, y_f32, M, N, K, stream);
        return;
    }
    if (M <= 64 && (K % 128) == 0) {
        launch_bf16_to_f32_wmma_wave32(x, w, y_f32, M, N, K, stream);
        return;
    }

    const auto& plan = get_or_create_plan(M, N, K, /*mode=*/1, x, w, y_f32, 0.0f, stream);
    if (plan.valid) {
        float alpha = 1.0f, beta = 0.0f;
        D2S_HIPBLAS_CHECK(hipblasLtMatmul(
            handle_, plan.desc,
            &alpha,
            w, plan.layA,
            x, plan.layB,
            &beta,
            y_f32, plan.layC,
            y_f32, plan.layC,
            &plan.algo,
            workspace_.ptr, workspace_bytes_,
            stream));
        return;
    }
    // Fallback: Wave32 GEMV in chunks of 4 rows if hipBLASLt lacks BF16->F32 heuristic for a shape
    for (int m0 = 0; m0 < M; m0 += 4) {
        int mb = std::min(4, M - m0);
        launch_bf16_to_f32_gemv_wave32(
            x + static_cast<size_t>(m0) * K, w,
            y_f32 + static_cast<size_t>(m0) * N,
            mb, N, K, stream);
    }
}

void HipBlasDispatch::gemm_q8(const hip_bfloat16* x,
                              const int8_t* w_q,
                              const float* w_scales,
                              hip_bfloat16* y,
                              int M, int N, int K,
                              float alpha, float beta,
                              const hip_bfloat16* bias,
                              hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) {
        launch_q8_gemv_wave32(x, w_q, w_scales, y, bias, N, K, alpha, beta, stream);
        return;
    }
    if (M <= 64 && (K % 128) == 0) {
        launch_q8_wmma_wave32(x, w_q, w_scales, y, bias, M, N, K, alpha, beta, stream);
        return;
    }
    // Prefill (M > 64): dequantize Q8_0 -> shared BF16 scratch (~0.9ms max) -> auto-tuned hipBLASLt (35-38 TFLOPS)
    // (Keep Q8 on BF16 hipBLASLt because Q8 activations are not Hadamard-rotated; Q5H uses INT8 WMMA Prefill!)
    dequant_w_scratch_.ensure(static_cast<size_t>(N) * K * sizeof(hip_bfloat16));
    launch_dequant_q8_64_to_bf16(w_q, w_scales, dequant_w_scratch_.as<hip_bfloat16>(), N, K, stream);
    gemm_bf16(x, dequant_w_scratch_.as<hip_bfloat16>(), y, M, N, K, alpha, beta, bias, stream);
}

void HipBlasDispatch::gemm_q8_to_f32(const hip_bfloat16* x,
                                     const int8_t* w_q,
                                     const float* w_scales,
                                     float* y_f32,
                                     int M, int N, int K,
                                     hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) {
        launch_q8_to_f32_gemv_wave32(x, w_q, w_scales, y_f32, N, K, stream);
        return;
    }
    if (M <= 64 && (K % 128) == 0) {
        launch_q8_to_f32_wmma_wave32(x, w_q, w_scales, y_f32, M, N, K, stream);
        return;
    }
    dequant_w_scratch_.ensure(static_cast<size_t>(N) * K * sizeof(hip_bfloat16));
    launch_dequant_q8_64_to_bf16(w_q, w_scales, dequant_w_scratch_.as<hip_bfloat16>(), N, K, stream);
    gemm_bf16_to_f32(x, dequant_w_scratch_.as<hip_bfloat16>(), y_f32, M, N, K, stream);
}

void HipBlasDispatch::gemm_q5h(const hip_bfloat16* x,
                               const uint8_t* w_lo,
                               const uint32_t* w_hi,
                               const uint16_t* w_scales_f16,
                               hip_bfloat16* y,
                               int M, int N, int K,
                               float alpha, float beta,
                               const hip_bfloat16* bias,
                               hipStream_t stream,
                               bool allow_w4a4,
                               const uint8_t* w4_cached,
                               const float* w4_sc_cached,
                               const int8_t* w8_cached,
                               const float* w8_sc_cached,
                               bool matryoshka_4b) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (allow_w4a4 && w4a4_min_m_ > 0 && M >= w4a4_min_m_ && K >= 3072 && (K % 256) == 0 && K <= 16384) {
        const size_t num_g = static_cast<size_t>(K >> 8);
        x_i8_scratch_.ensure(static_cast<size_t>(M) * (K >> 1));
        x_sc_scratch_.ensure(num_g * static_cast<size_t>(M) * sizeof(float));
        const uint8_t* w4_ptr = w4_cached;
        const float* w4_sc_ptr = w4_sc_cached;
        if (!w4_ptr || !w4_sc_ptr) {
            w_i8_scratch_.ensure(static_cast<size_t>(N) * (K >> 1));
            w_sc_scratch_.ensure(num_g * static_cast<size_t>(N) * sizeof(float));
            launch_dequant_q5h_to_i4_row(w_lo, w_hi, w_scales_f16,
                                         w_i8_scratch_.as<uint8_t>(), w_sc_scratch_.as<float>(),
                                         N, K, w4a4_clip_, stream);
            w4_ptr = w_i8_scratch_.as<uint8_t>();
            w4_sc_ptr = w_sc_scratch_.as<float>();
        }
        launch_hadamard_rotate_128_to_i4_row(x, x_i8_scratch_.as<uint8_t>(), x_sc_scratch_.as<float>(),
                                             M, K, w4a4_clip_, stream);
        launch_fused_i4_wmma_prefill(x_i8_scratch_.as<uint8_t>(), w4_ptr,
                                     x_sc_scratch_.as<float>(), w4_sc_ptr,
                                     y, bias, M, N, K, alpha, beta, stream);
        return;
    }
    if (enable_int8_prefill_ && M >= 256 && K >= 3072 && (K % 128) == 0 && K <= 16384) {
        const int8_t* w8_ptr = w8_cached;
        const float* w8_sc_ptr = w8_sc_cached;
        if (!w8_ptr || !w8_sc_ptr) {
            w_i8_scratch_.ensure(static_cast<size_t>(N) * K * sizeof(int8_t));
            w_sc_scratch_.ensure(static_cast<size_t>(N) * sizeof(float));
            launch_dequant_q5h_to_i8_row(w_lo, w_hi, w_scales_f16, w_i8_scratch_.as<int8_t>(), w_sc_scratch_.as<float>(), N, K, stream);
            w8_ptr = w_i8_scratch_.as<int8_t>();
            w8_sc_ptr = w_sc_scratch_.as<float>();
        }
        gemm_i8_prefill_chunked(w8_ptr, w8_sc_ptr,
                                x, /*rotate_x_h128=*/true, y, M, N, K, alpha, beta, bias, stream);
        return;
    }
    x_rot_scratch_.ensure(static_cast<size_t>(M) * K * sizeof(hip_bfloat16));
    hip_bfloat16* x_rot = x_rot_scratch_.as<hip_bfloat16>();
    launch_hadamard_rotate_128_bf16(x, x_rot, M, K, stream);

    if (M == 1) {
        launch_q5h_gemv_wave32(x_rot, w_lo, w_hi, w_scales_f16, y, bias, N, K, alpha, beta, stream, matryoshka_4b);
        return;
    }
    if (M <= 64 && (K % 128) == 0) {
        launch_q5h_wmma_wave32(x_rot, w_lo, w_hi, w_scales_f16, y, bias, M, N, K, alpha, beta, stream);
        return;
    }
    dequant_w_scratch_.ensure(static_cast<size_t>(N) * K * sizeof(hip_bfloat16));
    launch_dequant_q5h_to_bf16(w_lo, w_hi, w_scales_f16, dequant_w_scratch_.as<hip_bfloat16>(), N, K, stream);
    gemm_bf16(x_rot, dequant_w_scratch_.as<hip_bfloat16>(), y, M, N, K, alpha, beta, bias, stream);
}

void HipBlasDispatch::gemm_q5h_to_f32(const hip_bfloat16* x,
                                      const uint8_t* w_lo,
                                      const uint32_t* w_hi,
                                      const uint16_t* w_scales_f16,
                                      float* y_f32,
                                      int M, int N, int K,
                                      hipStream_t stream,
                                      bool matryoshka_4b) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    x_rot_scratch_.ensure(static_cast<size_t>(M) * K * sizeof(hip_bfloat16));
    hip_bfloat16* x_rot = x_rot_scratch_.as<hip_bfloat16>();
    launch_hadamard_rotate_128_bf16(x, x_rot, M, K, stream);

    if (M == 1) {
        launch_q5h_to_f32_gemv_wave32(x_rot, w_lo, w_hi, w_scales_f16, y_f32, N, K, stream, matryoshka_4b);
        return;
    }
    if (M <= 64 && (K % 128) == 0) {
        launch_q5h_to_f32_wmma_wave32(x_rot, w_lo, w_hi, w_scales_f16, y_f32, M, N, K, stream);
        return;
    }
    dequant_w_scratch_.ensure(static_cast<size_t>(N) * K * sizeof(hip_bfloat16));
    launch_dequant_q5h_to_bf16(w_lo, w_hi, w_scales_f16, dequant_w_scratch_.as<hip_bfloat16>(), N, K, stream);
    gemm_bf16_to_f32(x_rot, dequant_w_scratch_.as<hip_bfloat16>(), y_f32, M, N, K, stream);
}

} // namespace d2s

#endif // D2S_USE_HIP
