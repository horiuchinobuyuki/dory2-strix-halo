#include "d2s/engine.hpp"

#include <cmath>
#include <stdexcept>

namespace d2s {

std::vector<float> compute_sinusoidal_embedding(float value, int dim) {
    if (dim <= 0 || (dim % 2) != 0) {
        throw std::runtime_error("compute_sinusoidal_embedding: dim must be positive even");
    }
    const int half = dim / 2;
    std::vector<float> out(static_cast<size_t>(dim), 0.0f);
    const float log100 = std::log(100.0f);
    for (int i = 0; i < half; ++i) {
        float freq = std::exp(-log100 * static_cast<float>(i) / static_cast<float>(half));
        float arg = value * freq * 100.0f;
        out[static_cast<size_t>(i)] = std::cos(arg);
        out[static_cast<size_t>(half + i)] = std::sin(arg);
    }
    return out;
}

float softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

float sigmoid_f32(float x) {
    if (x >= 0.0f) {
        float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    float z = std::exp(x);
    return z / (1.0f + z);
}

std::vector<float> apply_state_update_ref(const std::vector<float>& state,
                                          const std::vector<float>& new_state,
                                          const std::vector<float>& proj_logits,
                                          const std::vector<float>& base_alpha_raw,
                                          const std::vector<float>& exit_gate) {
    const size_t n = state.size();
    std::vector<float> out(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        float beta = sigmoid_f32(proj_logits[i]) * softplus_f32(base_alpha_raw[i]);
        float updated = state[i] + beta * (new_state[i] - state[i]);
        out[i] = state[i] + exit_gate[i] * (updated - state[i]);
    }
    return out;
}

void MockInferenceEngine::init(const EngineConfig& ecfg, const Dory2Config& mcfg) {
    engine_cfg_ = ecfg;
    model_cfg_ = mcfg;
    cache_.init(model_cfg_, ecfg.kv_precision, ecfg.kv_mode, ecfg.max_loops,
                /*num_kv_blocks=*/4096,
                /*num_gdp_slots=*/ecfg.max_active_seqs,
                /*num_gdp_checkpoints=*/64,
                /*num_host_swap_blocks=*/2048);
    lora_.init(model_cfg_, ecfg.lora_vram_budget_bytes);

    SchedulerConfig scfg;
    scfg.max_active_seqs = ecfg.max_active_seqs;
    scfg.max_ctx = ecfg.max_ctx;
    scfg.max_loops = ecfg.max_loops;
    scfg.enable_loop_draft = ecfg.enable_loop_draft;
    scfg.num_speculative_tokens = ecfg.loop_draft_tokens;
    scheduler_.init(scfg, &cache_, &lora_);
}

std::vector<int32_t> MockInferenceEngine::execute_step(const StepPlan& plan) {
    std::vector<int32_t> sampled;
    for (const auto& sl : plan.slices) {
        if (!sl.needs_logits) continue;
        // Deterministic mock token incorporating loop count & adapter_id for invariant tests
        uint64_t mix = static_cast<uint64_t>(sl.seq->id) * 1315423911ULL
                     ^ static_cast<uint64_t>(sl.start_pos + sl.num_tokens) * 2654435761ULL
                     ^ (static_cast<uint64_t>(sl.num_loops) << 16)
                     ^ (static_cast<uint64_t>(sl.adapter_id) << 24);
        int32_t tok = static_cast<int32_t>(100 + (mix % 30000));
        sampled.push_back(tok);
    }
    return sampled;
}

} // namespace d2s
