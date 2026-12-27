#pragma once

#include "d2s/config.hpp"

#if D2S_USE_HIP
#include "d2s/hip_runtime.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace d2s {

struct TrainLoraConfig {
    int rank = 16;
    float alpha = 32.0f;
    uint64_t seed = 42;
    // "all", "attn", "mlp", "gdp", or comma-separated: "in_proj,out_proj,qkv_proj,o_proj,up_proj,down_proj"
    std::string targets = "all";
    // "all", "14-37", "0-13,38-51", etc.
    std::string layers = "all";
};

struct TrainLoraPair {
    int in_dim = 0;   // K
    int out_dim = 0;  // N
    int rank = 0;     // r
    float scale = 1.0f;
    std::string peft_stem; // e.g. "model.layers.0.mixer.in_proj"

    float* A_f32 = nullptr;       // [r, K]
    float* B_f32 = nullptr;       // [N, r]
    hip_bfloat16* A_bf16 = nullptr; // [r, K]
    hip_bfloat16* B_bf16 = nullptr; // [N, r]
    float* dA_f32 = nullptr;      // [r, K]
    float* dB_f32 = nullptr;      // [N, r]

    bool valid() const { return rank > 0 && A_bf16 != nullptr; }
};

struct TrainLayerLora {
    TrainLoraPair in_proj, out_proj; // LinearAttention (GDP)
    TrainLoraPair qkv_proj, o_proj;  // FullAttention
    TrainLoraPair up_proj, down_proj;// MLP

    bool has_any() const {
        return in_proj.valid() || out_proj.valid() ||
               qkv_proj.valid() || o_proj.valid() ||
               up_proj.valid() || down_proj.valid();
    }
};

// Manages all trainable LoRA adapters for Dory 2.0-4B in contiguous GPU buffers
// (FP32 master + BF16 shadow + FP32 grads + FP32 AdamW moments).
// Exports PEFT-compatible adapter_model.safetensors + adapter_config.json
// directly loadable by Dory2ModelHip::load_lora_adapter (d2s-server --lora)!
class TrainLoraSet {
public:
    void init(const Dory2Config& cfg, const TrainLoraConfig& lcfg, hipStream_t stream);
    void destroy();

    void zero_grad(hipStream_t stream);
    float compute_grad_norm(hipStream_t stream) const;
    void adamw_step(float lr, float beta1, float beta2, float eps, float weight_decay,
                    float grad_scale, int step, hipStream_t stream);

    // Export PEFT adapter_model.safetensors + adapter_config.json (directly loadable by d2s-server!)
    void export_peft(const std::string& out_dir, hipStream_t stream) const;

    // Resume LoRA weights from existing PEFT adapter_model.safetensors
    void load_peft(const std::string& safetensors_path, hipStream_t stream);

    // Perturb / seed small non-zero B weights (only for E2E finite-diff gradcheck!)
    void seed_nonzero_b_for_gradcheck(float std_val, uint64_t seed, hipStream_t stream);

    float* grad_buf() { return grad_f32_.as<float>(); }
    const float* grad_buf() const { return grad_f32_.as<float>(); }
    size_t total_params() const { return total_params_; }
    size_t vram_bytes() const {
        return param_f32_.bytes + param_bf16_.bytes + grad_f32_.bytes +
               m_f32_.bytes + v_f32_.bytes + d_norm_sq_.bytes;
    }
    int rank() const { return rank_; }
    float alpha() const { return alpha_; }
    float scale() const { return rank_ > 0 ? alpha_ / static_cast<float>(rank_) : 0.0f; }
    int min_trainable_layer() const { return min_trainable_layer_; }
    size_t layer_grad_offset(int l) const { return layer_grad_off_[l]; }
    size_t layer_grad_count(int l) const { return layer_grad_cnt_[l]; }

    TrainLayerLora& layer(int l) { return layers_[l]; }
    const TrainLayerLora& layer(int l) const { return layers_[l]; }
    const std::vector<TrainLoraPair*>& all_pairs() const { return all_pairs_; }

private:
    int rank_ = 16;
    float alpha_ = 32.0f;
    size_t total_params_ = 0;
    int min_trainable_layer_ = 0;
    std::vector<std::string> active_target_names_;

    DeviceBuffer param_f32_;
    DeviceBuffer param_bf16_;
    DeviceBuffer grad_f32_;
    DeviceBuffer m_f32_;
    DeviceBuffer v_f32_;
    mutable DeviceBuffer d_norm_sq_;

    std::vector<TrainLayerLora> layers_;
    std::vector<size_t> layer_grad_off_;
    std::vector<size_t> layer_grad_cnt_;
    std::vector<TrainLoraPair*> all_pairs_;
};

} // namespace d2s

#endif // D2S_USE_HIP
