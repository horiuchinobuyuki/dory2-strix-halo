#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include "d2s/config.hpp"

namespace d2s {

// Linear projection roles eligible for Multi-LoRA injection in Dory 2.0
enum class LoraTargetRole : uint32_t {
    AttnQ     = 1u << 0,
    AttnK     = 1u << 1,
    AttnV     = 1u << 2,
    AttnO     = 1u << 3,
    GdpInProj = 1u << 4, // z, v_0..2, k_0..2, q, b_0..2, a
    GdpOut    = 1u << 5,
    MlpUp     = 1u << 6,
    MlpDown   = 1u << 7,
    AllLinear = 0xFFu,
};

struct LoraAdapterInfo {
    uint32_t id = 0;       // 0 = base model (no LoRA)
    uint64_t ns_hash = 0;  // Stable 64-bit namespace hash for Prefix Cache isolation
    std::string name;
    std::string path;
    int rank = 16;
    float alpha = 32.0f;
    uint32_t target_mask = static_cast<uint32_t>(LoraTargetRole::AllLinear);
    size_t vram_bytes = 0;
    bool loaded = false;
};

// SGMV / BGMV grouping descriptor built per scheduled batch
struct LoraBatchGroup {
    uint32_t adapter_id = 0;
    int rank = 0;
    float scale = 0.0f;
    std::vector<int32_t> token_indices; // Indices into current step's flattened token tensor
};

struct LoraBatchPlan {
    bool has_any_lora = false; // Zero kernel launch overhead when false
    std::vector<LoraBatchGroup> groups;
};

// Thread-safe Multi-LoRA adapter registry supporting concurrent per-request adapters in the same batch.
class MultiLoraRegistry {
public:
    MultiLoraRegistry() = default;

    void init(const Dory2Config& cfg, size_t max_vram_budget_bytes);

    bool load_adapter(const std::string& name,
                      const std::string& path,
                      int rank,
                      float alpha,
                      uint32_t target_mask = static_cast<uint32_t>(LoraTargetRole::AllLinear),
                      std::string* err = nullptr);
    bool unload_adapter(const std::string& name);

    bool has(const std::string& name) const;
    uint32_t adapter_id(const std::string& name) const;
    uint64_t adapter_namespace(const std::string& name) const;
    std::vector<LoraAdapterInfo> list() const;

    size_t used_vram_bytes() const;
    size_t max_vram_budget_bytes() const { return max_vram_budget_bytes_; }

    // Build SGMV grouping plan for a batch of per-token adapter IDs
    LoraBatchPlan build_batch_plan(const std::vector<uint32_t>& token_adapter_ids) const;

    static size_t estimate_adapter_vram_bytes(const Dory2Config& cfg, int rank, uint32_t target_mask);

private:
    Dory2Config cfg_;
    size_t max_vram_budget_bytes_ = 0;
    mutable std::mutex mu_;
    uint32_t next_id_ = 1;
    size_t used_vram_bytes_ = 0;
    std::unordered_map<std::string, LoraAdapterInfo> by_name_;
    std::unordered_map<uint32_t, std::string> id_to_name_;
};

} // namespace d2s
