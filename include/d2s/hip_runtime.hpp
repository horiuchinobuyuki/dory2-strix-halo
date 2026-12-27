#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>

#if D2S_USE_HIP

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hipblaslt/hipblaslt.h>

namespace d2s {

#define D2S_HIP_CHECK(expr) do {                                               \
    hipError_t _err = (expr);                                                  \
    if (_err != hipSuccess) {                                                  \
        throw std::runtime_error(std::string("HIP error at ") + __FILE__ +     \
                                 ":" + std::to_string(__LINE__) + ": " +       \
                                 hipGetErrorString(_err));                     \
    }                                                                          \
} while (0)

#define D2S_HIPBLAS_CHECK(expr) do {                                           \
    hipblasStatus_t _st = (expr);                                              \
    if (_st != HIPBLAS_STATUS_SUCCESS) {                                       \
        throw std::runtime_error(std::string("hipBLASLt error at ") +          \
                                 __FILE__ + ":" + std::to_string(__LINE__) +   \
                                 ": status=" + std::to_string(int(_st)));      \
    }                                                                          \
} while (0)

struct DeviceBuffer {
    void* ptr = nullptr;
    size_t bytes = 0;

    DeviceBuffer() = default;
    ~DeviceBuffer() { free(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
        o.ptr = nullptr;
        o.bytes = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) {
            free();
            ptr = o.ptr;
            bytes = o.bytes;
            o.ptr = nullptr;
            o.bytes = 0;
        }
        return *this;
    }

    void allocate(size_t nbytes) {
        if (nbytes == bytes && ptr != nullptr) return;
        free();
        if (nbytes == 0) return;
        D2S_HIP_CHECK(hipMalloc(&ptr, nbytes));
        bytes = nbytes;
    }

    void ensure(size_t nbytes) {
        if (nbytes > bytes) allocate(nbytes);
    }

    void zero(hipStream_t stream = nullptr) {
        if (ptr && bytes > 0) {
            D2S_HIP_CHECK(hipMemsetAsync(ptr, 0, bytes, stream));
        }
    }

    void upload(const void* host_src, size_t nbytes, hipStream_t stream = nullptr) {
        ensure(nbytes);
        if (nbytes > 0) {
            D2S_HIP_CHECK(hipMemcpyAsync(ptr, host_src, nbytes, hipMemcpyHostToDevice, stream));
        }
    }

    void download(void* host_dst, size_t nbytes, hipStream_t stream = nullptr) const {
        if (nbytes > 0) {
            D2S_HIP_CHECK(hipMemcpyAsync(host_dst, ptr, nbytes, hipMemcpyDeviceToHost, stream));
        }
    }

    void free() {
        if (ptr) {
            (void)hipFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }

    template <typename T>
    T* as() { return static_cast<T*>(ptr); }

    template <typename T>
    const T* as() const { return static_cast<const T*>(ptr); }
};

// hipBLASLt BF16 (HIP_R_16BF, COMPUTE_32F) dispatcher with heuristic cache + Wave32 BF16 GEMV for low-M.
// Strictly avoids rocblas_gemm_ex f16->f32 slow path on gfx1151.
class HipBlasDispatch {
public:
    HipBlasDispatch() = default;
    ~HipBlasDispatch() { destroy(); }

    HipBlasDispatch(const HipBlasDispatch&) = delete;
    HipBlasDispatch& operator=(const HipBlasDispatch&) = delete;

    void init(hipStream_t stream);
    void destroy();
    void reserve_x_rot(size_t num_bf16_elems);
    void set_int8_prefill(bool enable) { enable_int8_prefill_ = enable; }
    bool int8_prefill_enabled() const { return enable_int8_prefill_; }
    void set_w4a4_prefill(int min_m, float clip_param) {
        w4a4_min_m_ = min_m;
        w4a4_clip_ = clip_param;
    }

    // Row-major: Y[M, N] = alpha * X[M, K] @ W[N, K]^T + beta * Y[M, N] (+ bias[N] if non-null)
    void gemm_bf16(const hip_bfloat16* x,
                   const hip_bfloat16* w,
                   hip_bfloat16* y,
                   int M, int N, int K,
                   float alpha = 1.0f,
                   float beta = 0.0f,
                   const hip_bfloat16* bias = nullptr,
                   hipStream_t stream = nullptr);

    // Row-major FP32 output (e.g. lm_head logits for exact greedy/sampling):
    // Y_f32[M, N] = X_bf16[M, K] @ W_bf16[N, K]^T
    void gemm_bf16_to_f32(const hip_bfloat16* x,
                          const hip_bfloat16* w,
                          float* y_f32,
                          int M, int N, int K,
                          hipStream_t stream = nullptr);

    // Q8_0 (block=64, planar int8 + FP32 scale) linear layers:
    // M==1 -> Wave32 Q8 GEMV (~200 GB/s), 2<=M<=64 -> On-the-Fly Q8->BF16 WMMA, M>64 -> dequant scratch + hipBLASLt
    void gemm_q8(const hip_bfloat16* x,
                 const int8_t* w_q,
                 const float* w_scales,
                 hip_bfloat16* y,
                 int M, int N, int K,
                 float alpha = 1.0f,
                 float beta = 0.0f,
                 const hip_bfloat16* bias = nullptr,
                 hipStream_t stream = nullptr);

    void gemm_q8_to_f32(const hip_bfloat16* x,
                        const int8_t* w_q,
                        const float* w_scales,
                        float* y_f32,
                        int M, int N, int K,
                        hipStream_t stream = nullptr);

    // Hadamard-128 Rotated Q5_0 (4-bit + 1-bit high-plane + FP16 scale = 5.25 bpp) linear layers:
    // Applies online D*H_128 to X -> x_rot_scratch_, then dispatches Q5H GEMV (M=1), WMMA (2..64), or dequant+hipBLASLt (>64).
    void gemm_q5h(const hip_bfloat16* x,
                  const uint8_t* w_lo,
                  const uint32_t* w_hi,
                  const uint16_t* w_scales_f16,
                  hip_bfloat16* y,
                  int M, int N, int K,
                  float alpha = 1.0f,
                  float beta = 0.0f,
                  const hip_bfloat16* bias = nullptr,
                  hipStream_t stream = nullptr,
                  bool allow_w4a4 = false,
                  const uint8_t* w4_cached = nullptr,
                  const float* w4_sc_cached = nullptr,
                  const int8_t* w8_cached = nullptr,
                  const float* w8_sc_cached = nullptr,
                  bool matryoshka_4b = false);

    void gemm_q5h_to_f32(const hip_bfloat16* x,
                         const uint8_t* w_lo,
                         const uint32_t* w_hi,
                         const uint16_t* w_scales_f16,
                         float* y_f32,
                         int M, int N, int K,
                         hipStream_t stream = nullptr,
                         bool matryoshka_4b = false);

private:
    struct ShapeKey {
        int M, N, K;
        int mode; // 0 = BF16->BF16, 1 = BF16->F32, 2 = I8->I32
        bool operator==(const ShapeKey& o) const {
            return M == o.M && N == o.N && K == o.K && mode == o.mode;
        }
    };
    struct ShapeHash {
        size_t operator()(const ShapeKey& k) const {
            size_t h = static_cast<size_t>(k.M) * 2654435761ULL;
            h ^= static_cast<size_t>(k.N) * 2246822519ULL + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.K) * 3266489917ULL + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.mode);
            return h;
        }
    };
    struct LtPlan {
        hipblasLtMatmulDesc_t desc = nullptr;
        hipblasLtMatrixLayout_t layA = nullptr;
        hipblasLtMatrixLayout_t layB = nullptr;
        hipblasLtMatrixLayout_t layC = nullptr;
        hipblasLtMatmulAlgo_t algo{};
        bool valid = false;
    };

    const LtPlan& get_or_create_plan(int M, int N, int K, int mode,
                                     const void* x = nullptr, const void* w = nullptr,
                                     void* y = nullptr, float beta = 1.0f,
                                     hipStream_t stream = nullptr);

    void gemm_i8_prefill_chunked(const int8_t* w_i8, const float* w_sc,
                                 const hip_bfloat16* x, bool rotate_x_h128,
                                 hip_bfloat16* y, int M, int N, int K,
                                 float alpha, float beta,
                                 const hip_bfloat16* bias, hipStream_t stream);

    hipblasLtHandle_t handle_ = nullptr;
    hipblasLtMatmulPreference_t pref_ = nullptr;
    DeviceBuffer workspace_;
    DeviceBuffer dequant_w_scratch_; // Shared BF16 dequant buffer for Q8/Q5H Prefill (M > 64)
    DeviceBuffer x_rot_scratch_;     // Shared BF16 buffer for online D*H_128 activation rotation
    DeviceBuffer x_i8_scratch_;      // Chunked INT8 X buffer for INT8 WMMA Prefill
    DeviceBuffer x_sc_scratch_;      // Per-row FP32 scale for X_i8
    DeviceBuffer w_i8_scratch_;      // Per-row INT8 W buffer for INT8 WMMA Prefill
    DeviceBuffer w_sc_scratch_;      // Per-row FP32 scale for W_i8
    DeviceBuffer c_i32_scratch_;     // Chunked INT32 C buffer (<= 115 MiB) for INT8 WMMA Prefill
    bool enable_int8_prefill_ = true;
    int w4a4_min_m_ = 0;       // 0 = disabled; >0 = use fused iu4 WMMA when allow_w4a4 && M >= w4a4_min_m_
    float w4a4_clip_ = 0.0f;   // 0: exact amax (preserves ReLU^2 spikes!); >0: sigma*rms; <0: amax*(-clip)
    size_t workspace_bytes_ = 32ULL * 1024 * 1024;
    std::unordered_map<ShapeKey, LtPlan, ShapeHash> cache_;
};

} // namespace d2s

#endif // D2S_USE_HIP
