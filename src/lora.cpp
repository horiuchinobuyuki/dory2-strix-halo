#include "d2s/lora.hpp"

#include <algorithm>
#include <map>

namespace d2s {

static uint64_t fnv1a_64(const std::string& s) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 0x100000001B3ULL;
    }
    return h;
}

void MultiLoraRegistry::init(const Dory2Config& cfg, size_t max_vram_budget_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
    max_vram_budget_bytes_ = max_vram_budget_bytes;
    by_name_.clear();
    id_to_name_.clear();
    next_id_ = 1;
    used_vram_bytes_ = 0;
}

size_t MultiLoraRegistry::estimate_adapter_vram_bytes(const Dory2Config& cfg, int rank, uint32_t target_mask) {
    if (rank <= 0) return 0;
    const size_t r = static_cast<size_t>(rank);
    const size_t h = static_cast<size_t>(cfg.hidden_size);
    const size_t n_attn = static_cast<size_t>(cfg.count_layers(LayerType::FullAttention, 0, cfg.num_hidden_layers));
    const size_t n_gdp = static_cast<size_t>(cfg.count_layers(LayerType::LinearAttention, 0, cfg.num_hidden_layers));
    const size_t n_mlp = static_cast<size_t>(cfg.count_layers(LayerType::MLP, 0, cfg.num_hidden_layers));

    size_t params = 0;
    const size_t q_dim = static_cast<size_t>(cfg.num_attention_heads * cfg.head_dim);
    const size_t kv_dim = static_cast<size_t>(cfg.num_key_value_heads * cfg.head_dim);
    if (target_mask & static_cast<uint32_t>(LoraTargetRole::AttnQ)) params += n_attn * r * (h + q_dim);
    if (target_mask & static_cast<uint32_t>(LoraTargetRole::AttnK)) params += n_attn * r * (h + kv_dim);
    if (target_mask & static_cast<uint32_t>(LoraTargetRole::AttnV)) params += n_attn * r * (h + kv_dim);
    if (target_mask & static_cast<uint32_t>(LoraTargetRole::AttnO)) params += n_attn * r * (q_dim + h);

    if (target_mask & static_cast<uint32_t>(LoraTargetRole::GdpInProj)) {
        params += n_gdp * r * (h + static_cast<size_t>(cfg.gdp_in_proj_dim()));
    }
    if (target_mask & static_cast<uint32_t>(LoraTargetRole::GdpOut)) {
        params += n_gdp * r * (static_cast<size_t>(cfg.gdp_value_dim()) + h);
    }
    if (target_mask & static_cast<uint32_t>(LoraTargetRole::MlpUp)) {
        params += n_mlp * r * (h + static_cast<size_t>(cfg.intermediate_size));
    }
    if (target_mask & static_cast<uint32_t>(LoraTargetRole::MlpDown)) {
        params += n_mlp * r * (static_cast<size_t>(cfg.intermediate_size) + h);
    }
    return params * 2ULL; // BF16 weights
}

bool MultiLoraRegistry::load_adapter(const std::string& name,
                                     const std::string& path,
                                     int rank,
                                     float alpha,
                                     uint32_t target_mask,
                                     std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (name.empty() || rank <= 0) {
        if (err) *err = "Invalid adapter name or rank";
        return false;
    }
    size_t vram = estimate_adapter_vram_bytes(cfg_, rank, target_mask);
    size_t existing_vram = 0;
    auto it = by_name_.find(name);
    if (it != by_name_.end()) existing_vram = it->second.vram_bytes;

    if (max_vram_budget_bytes_ > 0 && (used_vram_bytes_ - existing_vram + vram) > max_vram_budget_bytes_) {
        if (err) *err = "LoRA VRAM budget exceeded";
        return false;
    }

    LoraAdapterInfo info;
    info.id = (it != by_name_.end()) ? it->second.id : next_id_++;
    info.ns_hash = fnv1a_64(name + "@" + path);
    info.name = name;
    info.path = path;
    info.rank = rank;
    info.alpha = alpha;
    info.target_mask = target_mask;
    info.vram_bytes = vram;
    info.loaded = true;

    used_vram_bytes_ = used_vram_bytes_ - existing_vram + vram;
    by_name_[name] = info;
    id_to_name_[info.id] = name;
    return true;
}

bool MultiLoraRegistry::unload_adapter(const std::string& name) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_name_.find(name);
    if (it == by_name_.end()) return false;
    used_vram_bytes_ -= it->second.vram_bytes;
    id_to_name_.erase(it->second.id);
    by_name_.erase(it);
    return true;
}

bool MultiLoraRegistry::has(const std::string& name) const {
    std::lock_guard<std::mutex> lk(mu_);
    return by_name_.find(name) != by_name_.end();
}

uint32_t MultiLoraRegistry::adapter_id(const std::string& name) const {
    if (name.empty()) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_name_.find(name);
    return it == by_name_.end() ? 0u : it->second.id;
}

uint64_t MultiLoraRegistry::adapter_namespace(const std::string& name) const {
    if (name.empty()) return 0ULL;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_name_.find(name);
    return it == by_name_.end() ? 0ULL : it->second.ns_hash;
}

std::vector<LoraAdapterInfo> MultiLoraRegistry::list() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<LoraAdapterInfo> out;
    out.reserve(by_name_.size());
    for (const auto& [_, v] : by_name_) out.push_back(v);
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.id < b.id; });
    return out;
}

size_t MultiLoraRegistry::used_vram_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return used_vram_bytes_;
}

LoraBatchPlan MultiLoraRegistry::build_batch_plan(const std::vector<uint32_t>& token_adapter_ids) const {
    std::lock_guard<std::mutex> lk(mu_);
    LoraBatchPlan plan;
    std::map<uint32_t, std::vector<int32_t>> grouped;
    for (size_t i = 0; i < token_adapter_ids.size(); ++i) {
        uint32_t aid = token_adapter_ids[i];
        if (aid != 0) grouped[aid].push_back(static_cast<int32_t>(i));
    }
    if (grouped.empty()) return plan;

    plan.has_any_lora = true;
    plan.groups.reserve(grouped.size());
    for (auto& [aid, indices] : grouped) {
        auto nit = id_to_name_.find(aid);
        if (nit == id_to_name_.end()) continue;
        const auto& info = by_name_.at(nit->second);
        LoraBatchGroup g;
        g.adapter_id = aid;
        g.rank = info.rank;
        g.scale = info.alpha / static_cast<float>(std::max(1, info.rank));
        g.token_indices = std::move(indices);
        plan.groups.push_back(std::move(g));
    }
    if (plan.groups.empty()) plan.has_any_lora = false;
    return plan;
}

} // namespace d2s
