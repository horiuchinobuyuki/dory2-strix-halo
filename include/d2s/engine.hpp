#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include "d2s/config.hpp"
#include "d2s/kv_cache.hpp"
#include "d2s/lora.hpp"
#include "d2s/scheduler.hpp"

namespace d2s {

struct EngineConfig {
    std::string model_dir;
    WeightPrecision weight_precision = WeightPrecision::BF16;
    KvPrecision kv_precision = KvPrecision::FP8_E4M3;
    RecurrentKvCacheMode kv_mode = RecurrentKvCacheMode::LastLoop;
    int max_active_seqs = 32;
    int max_ctx = 32768;
    int max_loops = 4;
    bool enable_loop_draft = true;
    int loop_draft_tokens = 3;
    size_t lora_vram_budget_bytes = 512ULL * 1024 * 1024;
    bool mock_mode = true;
};

// CPU reference helpers for Dory 2.0 Elastic Latent Recurrence math (used in Phase 0 unit tests
// and Phase 2 GPU parity verification).
std::vector<float> compute_sinusoidal_embedding(float value, int dim);
float softplus_f32(float x);
float sigmoid_f32(float x);
std::vector<float> apply_state_update_ref(const std::vector<float>& state,
                                          const std::vector<float>& new_state,
                                          const std::vector<float>& proj_logits,
                                          const std::vector<float>& base_alpha_raw,
                                          const std::vector<float>& exit_gate);

class MockInferenceEngine {
public:
    void init(const EngineConfig& ecfg, const Dory2Config& mcfg);
    std::vector<int32_t> execute_step(const StepPlan& plan);

    const Dory2Config& model_config() const { return model_cfg_; }
    Dory2HybridCacheManager& cache() { return cache_; }
    MultiLoraRegistry& lora() { return lora_; }
    Dory2Scheduler& scheduler() { return scheduler_; }

private:
    EngineConfig engine_cfg_;
    Dory2Config model_cfg_;
    Dory2HybridCacheManager cache_;
    MultiLoraRegistry lora_;
    Dory2Scheduler scheduler_;
};

} // namespace d2s
