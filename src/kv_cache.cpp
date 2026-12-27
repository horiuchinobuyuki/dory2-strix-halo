#include "d2s/kv_cache.hpp"

#include <algorithm>

namespace d2s {

uint64_t Dory2HybridCacheManager::namespace_seed(int num_loops, uint64_t adapter_ns) {
    uint64_t h = 0xCBF29CE484222325ULL;
    h ^= static_cast<uint64_t>(num_loops) + 0x9E3779B97F4A7C15ULL;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= adapter_ns + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

uint64_t Dory2HybridCacheManager::hash_block(uint64_t parent_hash, const int32_t* toks, int count) {
    uint64_t h = parent_hash ^ 0x517CC1B727220A95ULL;
    for (int i = 0; i < count; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(toks[i])) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h *= 0x100000001B3ULL;
    }
    return h ^ (h >> 33);
}

void Dory2HybridCacheManager::init(const Dory2Config& cfg,
                                   KvPrecision kvp,
                                   RecurrentKvCacheMode kv_mode,
                                   int max_loops,
                                   int num_kv_blocks,
                                   int num_gdp_slots,
                                   int num_gdp_checkpoints,
                                   int num_host_swap_blocks) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    cfg_ = cfg;
    kvp_ = kvp;
    kv_mode_ = kv_mode;
    max_loops_ = std::max(1, max_loops);

    const int attn_layers = cfg_.total_attention_cache_layers(max_loops_, kv_mode_);
    const size_t kv_elem = (kvp_ == KvPrecision::FP8_E4M3) ? 1ULL : 2ULL;
    bytes_per_kv_block_ = static_cast<size_t>(attn_layers) *
                          static_cast<size_t>(kKvBlockSize) *
                          2ULL * static_cast<size_t>(cfg_.num_key_value_heads) *
                          static_cast<size_t>(cfg_.head_dim) * kv_elem;

    const int gdp_layers = cfg_.total_gdp_state_layers(max_loops_);
    const size_t conv_bytes = static_cast<size_t>(cfg_.gdp_conv_dim()) *
                              static_cast<size_t>(cfg_.linear_conv_kernel_dim - 1) * 2ULL;
    const size_t ssm_bytes = static_cast<size_t>(cfg_.linear_num_value_heads) *
                             static_cast<size_t>(cfg_.linear_value_head_dim) *
                             static_cast<size_t>(cfg_.linear_key_head_dim) * 4ULL;
    bytes_per_gdp_slot_ = static_cast<size_t>(gdp_layers) * (conv_bytes + ssm_bytes);

    kv_blocks_.assign(static_cast<size_t>(std::max(0, num_kv_blocks)), KvBlockMeta{});
    free_kv_blocks_.clear();
    free_kv_blocks_.reserve(kv_blocks_.size());
    for (int i = static_cast<int>(kv_blocks_.size()) - 1; i >= 0; --i) free_kv_blocks_.push_back(i);
    evictable_kv_lru_.clear();
    kv_prefix_table_.clear();

    total_gdp_slots_ = std::max(0, num_gdp_slots);
    free_gdp_slots_.clear();
    free_gdp_slots_.reserve(static_cast<size_t>(total_gdp_slots_));
    for (int i = total_gdp_slots_ - 1; i >= 0; --i) free_gdp_slots_.push_back(i);

    gdp_ckpts_.assign(static_cast<size_t>(std::max(0, num_gdp_checkpoints)), GdpCheckpointMeta{});
    free_gdp_ckpts_.clear();
    free_gdp_ckpts_.reserve(gdp_ckpts_.size());
    for (int i = static_cast<int>(gdp_ckpts_.size()) - 1; i >= 0; --i) free_gdp_ckpts_.push_back(i);
    gdp_ckpt_lru_.clear();
    gdp_ckpt_table_.clear();

    total_host_blocks_ = std::max(0, num_host_swap_blocks);
    free_host_blocks_.clear();
    free_host_blocks_.reserve(static_cast<size_t>(total_host_blocks_));
    for (int i = total_host_blocks_ - 1; i >= 0; --i) free_host_blocks_.push_back(i);

    prefix_hit_tokens_ = 0;
    prefix_miss_tokens_ = 0;
    evictions_ = 0;
}

bool Dory2HybridCacheManager::evict_one_kv_block() {
    if (evictable_kv_lru_.empty()) return false;
    int32_t bid = evictable_kv_lru_.front();
    evictable_kv_lru_.pop_front();
    auto& meta = kv_blocks_[bid];
    if (meta.in_prefix_cache) {
        auto it = kv_prefix_table_.find(meta.prefix_hash);
        if (it != kv_prefix_table_.end()) {
            auto& vec = it->second;
            vec.erase(std::remove(vec.begin(), vec.end(), bid), vec.end());
            if (vec.empty()) kv_prefix_table_.erase(it);
        }
    }
    meta.in_prefix_cache = false;
    meta.prefix_hash = 0;
    meta.tokens.clear();
    free_kv_blocks_.push_back(bid);
    ++evictions_;
    return true;
}

int32_t Dory2HybridCacheManager::alloc_kv_block() {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    if (free_kv_blocks_.empty() && !evict_one_kv_block()) {
        return -1;
    }
    int32_t bid = free_kv_blocks_.back();
    free_kv_blocks_.pop_back();
    kv_blocks_[bid].ref_count = 1;
    kv_blocks_[bid].in_prefix_cache = false;
    return bid;
}

void Dory2HybridCacheManager::retain_kv_blocks(const std::vector<int32_t>& block_ids, int count) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    int n = std::min<int>(count, static_cast<int>(block_ids.size()));
    for (int i = 0; i < n; ++i) {
        int32_t bid = block_ids[i];
        if (bid < 0 || static_cast<size_t>(bid) >= kv_blocks_.size()) continue;
        auto& m = kv_blocks_[bid];
        if (m.ref_count == 0 && m.in_prefix_cache) {
            evictable_kv_lru_.erase(m.lru_it);
        }
        ++m.ref_count;
    }
}

void Dory2HybridCacheManager::release_kv_blocks(const std::vector<int32_t>& block_ids) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    for (int32_t bid : block_ids) {
        if (bid < 0 || static_cast<size_t>(bid) >= kv_blocks_.size()) continue;
        auto& m = kv_blocks_[bid];
        if (m.ref_count > 0) --m.ref_count;
        if (m.ref_count == 0) {
            if (m.in_prefix_cache) {
                evictable_kv_lru_.push_back(bid);
                m.lru_it = std::prev(evictable_kv_lru_.end());
            } else {
                free_kv_blocks_.push_back(bid);
            }
        }
    }
}

int32_t Dory2HybridCacheManager::alloc_gdp_slot() {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    if (free_gdp_slots_.empty()) return -1;
    int32_t s = free_gdp_slots_.back();
    free_gdp_slots_.pop_back();
    return s;
}

void Dory2HybridCacheManager::free_gdp_slot(int32_t slot_id) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    if (slot_id >= 0 && slot_id < total_gdp_slots_) {
        free_gdp_slots_.push_back(slot_id);
    }
}

int32_t Dory2HybridCacheManager::alloc_gdp_checkpoint_slot() {
    if (!free_gdp_ckpts_.empty()) {
        int32_t id = free_gdp_ckpts_.back();
        free_gdp_ckpts_.pop_back();
        return id;
    }
    if (gdp_ckpt_lru_.empty()) return -1;
    int32_t victim = gdp_ckpt_lru_.front();
    gdp_ckpt_lru_.pop_front();
    auto& meta = gdp_ckpts_[victim];
    if (meta.valid) {
        auto it = gdp_ckpt_table_.find(meta.prefix_hash);
        if (it != gdp_ckpt_table_.end() && it->second == victim) {
            gdp_ckpt_table_.erase(it);
        }
    }
    meta.valid = false;
    meta.tokens.clear();
    return victim;
}

void Dory2HybridCacheManager::register_prefix(const std::vector<int32_t>& tokens,
                                              const std::vector<int32_t>& kv_block_ids,
                                              int checkpoint_token_len,
                                              int num_loops,
                                              uint64_t adapter_ns) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    const int n_full_blocks = std::min(static_cast<int>(tokens.size()) / kKvBlockSize,
                                       static_cast<int>(kv_block_ids.size()));
    uint64_t h = namespace_seed(num_loops, adapter_ns);
    uint64_t ckpt_hash = 0;
    const int ckpt_blocks = (checkpoint_token_len > 0 && checkpoint_token_len % kGdpCheckpointAlign == 0)
        ? std::min(n_full_blocks, checkpoint_token_len / kKvBlockSize)
        : 0;

    for (int b = 0; b < n_full_blocks; ++b) {
        const int32_t* ptr = tokens.data() + static_cast<size_t>(b) * kKvBlockSize;
        h = hash_block(h, ptr, kKvBlockSize);
        if (b + 1 == ckpt_blocks) ckpt_hash = h;

        int32_t bid = kv_block_ids[b];
        if (bid < 0 || static_cast<size_t>(bid) >= kv_blocks_.size()) continue;
        auto& meta = kv_blocks_[bid];
        if (!meta.in_prefix_cache) {
            meta.in_prefix_cache = true;
            meta.prefix_hash = h;
            meta.tokens.assign(ptr, ptr + kKvBlockSize);
            kv_prefix_table_[h].push_back(bid);
        }
    }

    if (ckpt_blocks > 0 && !gdp_ckpts_.empty()) {
        auto it = gdp_ckpt_table_.find(ckpt_hash);
        if (it != gdp_ckpt_table_.end()) {
            int32_t cid = it->second;
            gdp_ckpt_lru_.erase(gdp_ckpts_[cid].lru_it);
            gdp_ckpt_lru_.push_back(cid);
            gdp_ckpts_[cid].lru_it = std::prev(gdp_ckpt_lru_.end());
            return;
        }
        int32_t cid = alloc_gdp_checkpoint_slot();
        if (cid >= 0) {
            auto& cm = gdp_ckpts_[cid];
            cm.valid = true;
            cm.prefix_hash = ckpt_hash;
            cm.token_len = ckpt_blocks * kKvBlockSize;
            cm.tokens.assign(tokens.begin(), tokens.begin() + cm.token_len);
            gdp_ckpt_lru_.push_back(cid);
            cm.lru_it = std::prev(gdp_ckpt_lru_.end());
            gdp_ckpt_table_[ckpt_hash] = cid;
        }
    }
}

PrefixMatchResult Dory2HybridCacheManager::match_prefix(const std::vector<int32_t>& tokens,
                                                        int num_loops,
                                                        uint64_t adapter_ns,
                                                        int min_tail_tokens,
                                                        bool count_metrics) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    PrefixMatchResult res;
    const int max_matchable = std::max(0, static_cast<int>(tokens.size()) - std::max(1, min_tail_tokens));
    const int max_blocks = max_matchable / kKvBlockSize;

    std::vector<int32_t> candidate_blocks;
    candidate_blocks.reserve(static_cast<size_t>(max_blocks));

    uint64_t h = namespace_seed(num_loops, adapter_ns);
    int best_ckpt_blocks = 0;
    int32_t best_ckpt_slot = -1;

    for (int b = 0; b < max_blocks; ++b) {
        const int32_t* ptr = tokens.data() + static_cast<size_t>(b) * kKvBlockSize;
        h = hash_block(h, ptr, kKvBlockSize);
        auto it = kv_prefix_table_.find(h);
        if (it == kv_prefix_table_.end()) break;

        int32_t matched_bid = -1;
        for (int32_t bid : it->second) {
            const auto& m = kv_blocks_[bid];
            if (m.tokens.size() == kKvBlockSize &&
                std::equal(m.tokens.begin(), m.tokens.end(), ptr)) {
                matched_bid = bid;
                break;
            }
        }
        if (matched_bid < 0) break;
        candidate_blocks.push_back(matched_bid);

        // Because Dory 2.0 has 23 GDP linear-attention layers, a prefix can only skip recomputation
        // up to a point where a matching GDP checkpoint exists (64-token aligned).
        int tok_pos = (b + 1) * kKvBlockSize;
        if (tok_pos % kGdpCheckpointAlign == 0) {
            auto cit = gdp_ckpt_table_.find(h);
            if (cit != gdp_ckpt_table_.end()) {
                int32_t cid = cit->second;
                const auto& cm = gdp_ckpts_[cid];
                if (cm.valid && cm.token_len == tok_pos &&
                    std::equal(cm.tokens.begin(), cm.tokens.end(), tokens.begin())) {
                    best_ckpt_blocks = b + 1;
                    best_ckpt_slot = cid;
                }
            }
        }
    }

    if (best_ckpt_blocks > 0 && best_ckpt_slot >= 0) {
        res.kv_block_ids.assign(candidate_blocks.begin(), candidate_blocks.begin() + best_ckpt_blocks);
        retain_kv_blocks(res.kv_block_ids, best_ckpt_blocks);
        res.matched_tokens = best_ckpt_blocks * kKvBlockSize;
        res.l1_gpu_matched_tokens = res.matched_tokens;
        res.gdp_checkpoint_slot = best_ckpt_slot;

        // Touch checkpoint LRU
        gdp_ckpt_lru_.erase(gdp_ckpts_[best_ckpt_slot].lru_it);
        gdp_ckpt_lru_.push_back(best_ckpt_slot);
        gdp_ckpts_[best_ckpt_slot].lru_it = std::prev(gdp_ckpt_lru_.end());
    }

    if (count_metrics) {
        prefix_hit_tokens_ += static_cast<uint64_t>(res.matched_tokens);
        prefix_miss_tokens_ += static_cast<uint64_t>(tokens.size() - static_cast<size_t>(res.matched_tokens));
    }
    return res;
}

std::vector<int32_t> Dory2HybridCacheManager::swap_out_blocks(const std::vector<int32_t>& gpu_block_ids) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    if (free_host_blocks_.size() < gpu_block_ids.size()) return {};
    std::vector<int32_t> host_ids;
    host_ids.reserve(gpu_block_ids.size());
    for (size_t i = 0; i < gpu_block_ids.size(); ++i) {
        host_ids.push_back(free_host_blocks_.back());
        free_host_blocks_.pop_back();
    }
    release_kv_blocks(gpu_block_ids);
    return host_ids;
}

std::vector<int32_t> Dory2HybridCacheManager::swap_in_blocks(const std::vector<int32_t>& host_block_ids) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    if (free_kv_blocks_including_evictable() < static_cast<int>(host_block_ids.size())) return {};
    std::vector<int32_t> gpu_ids;
    gpu_ids.reserve(host_block_ids.size());
    for (size_t i = 0; i < host_block_ids.size(); ++i) {
        int32_t bid = alloc_kv_block();
        if (bid < 0) {
            release_kv_blocks(gpu_ids);
            return {};
        }
        gpu_ids.push_back(bid);
    }
    free_host_swap_blocks(host_block_ids);
    return gpu_ids;
}

void Dory2HybridCacheManager::free_host_swap_blocks(const std::vector<int32_t>& host_block_ids) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    for (int32_t hid : host_block_ids) {
        if (hid >= 0 && hid < total_host_blocks_) free_host_blocks_.push_back(hid);
    }
}

void Dory2HybridCacheManager::clear_prefix_cache() {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    while (!evictable_kv_lru_.empty()) evict_one_kv_block();
    kv_prefix_table_.clear();
    for (size_t i = 0; i < gdp_ckpts_.size(); ++i) {
        if (gdp_ckpts_[i].valid) {
            gdp_ckpts_[i].valid = false;
            gdp_ckpts_[i].tokens.clear();
            free_gdp_ckpts_.push_back(static_cast<int32_t>(i));
        }
    }
    gdp_ckpt_lru_.clear();
    gdp_ckpt_table_.clear();
}

int Dory2HybridCacheManager::free_kv_blocks_including_evictable() const {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    return static_cast<int>(free_kv_blocks_.size() + evictable_kv_lru_.size());
}

int Dory2HybridCacheManager::free_gdp_slots() const {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    return static_cast<int>(free_gdp_slots_.size());
}

CachePoolStats Dory2HybridCacheManager::stats() const {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    CachePoolStats s;
    s.total_kv_blocks = static_cast<int>(kv_blocks_.size());
    s.cached_prefix_blocks = static_cast<int>(evictable_kv_lru_.size());
    s.used_kv_blocks = s.total_kv_blocks - static_cast<int>(free_kv_blocks_.size()) - s.cached_prefix_blocks;
    s.total_gdp_slots = total_gdp_slots_;
    s.used_gdp_slots = total_gdp_slots_ - static_cast<int>(free_gdp_slots_.size());
    s.total_gdp_checkpoints = static_cast<int>(gdp_ckpts_.size());
    s.cached_gdp_checkpoints = static_cast<int>(gdp_ckpt_lru_.size());
    s.total_host_swap_blocks = total_host_blocks_;
    s.used_host_swap_blocks = total_host_blocks_ - static_cast<int>(free_host_blocks_.size());
    s.prefix_hit_tokens_total = prefix_hit_tokens_;
    s.prefix_miss_tokens_total = prefix_miss_tokens_;
    s.evictions_total = evictions_;
    return s;
}

} // namespace d2s
