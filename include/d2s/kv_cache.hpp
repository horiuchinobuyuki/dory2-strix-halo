#pragma once

#include <cstdint>
#include <list>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>
#include "d2s/config.hpp"

namespace d2s {

constexpr int kKvBlockSize = 32;          // Attention Paged KV block size (tokens)
constexpr int kGdpCheckpointAlign = 64;   // FLA_CHUNK_SIZE / gcd(64, m=3) = 64 tokens

struct PrefixMatchResult {
    int matched_tokens = 0;            // Always aligned to kGdpCheckpointAlign when GDP checkpoint hit, else 0
    int l1_gpu_matched_tokens = 0;
    int l2_ram_matched_tokens = 0;
    std::vector<int32_t> kv_block_ids; // Ref-counted Attention KV block IDs
    int32_t gdp_checkpoint_slot = -1;  // Matching GDP recurrent+conv1d checkpoint slot (-1 if none)
    std::vector<std::pair<int32_t, int32_t>> l2_promote_transfers;
};

struct CachePoolStats {
    int total_kv_blocks = 0;
    int used_kv_blocks = 0;
    int cached_prefix_blocks = 0;
    int total_gdp_slots = 0;
    int used_gdp_slots = 0;
    int total_gdp_checkpoints = 0;
    int cached_gdp_checkpoints = 0;
    int total_host_swap_blocks = 0;
    int used_host_swap_blocks = 0;
    uint64_t prefix_hit_tokens_total = 0;
    uint64_t prefix_miss_tokens_total = 0;
    uint64_t evictions_total = 0;
};

// Manages Dory 2.0 hybrid cache state:
//  1) Paged Attention KV blocks (32 tok/block, supporting both per_loop and last_loop modes)
//  2) GDP Recurrent + Conv1d state slots (1 active slot per running sequence + speculative rollback slots)
//  3) Radix Prefix Cache strictly namespaced by (num_loops, adapter_ns), paired with 64-tok-aligned GDP checkpoints
//  4) L2 Pinned Host-RAM swap block bookkeeping for preemptive scheduling
class Dory2HybridCacheManager {
public:
    Dory2HybridCacheManager() = default;

    void init(const Dory2Config& cfg,
              KvPrecision kvp,
              RecurrentKvCacheMode kv_mode,
              int max_loops,
              int num_kv_blocks,
              int num_gdp_slots,
              int num_gdp_checkpoints,
              int num_host_swap_blocks = 2048);

    // Match longest cached prefix where BOTH Attention KV blocks AND a GDP checkpoint exist
    // for the exact (num_loops, adapter_ns) namespace.
    PrefixMatchResult match_prefix(const std::vector<int32_t>& tokens,
                                   int num_loops,
                                   uint64_t adapter_ns,
                                   int min_tail_tokens = 1,
                                   bool count_metrics = true);

    int32_t alloc_kv_block();
    void release_kv_blocks(const std::vector<int32_t>& block_ids);
    void retain_kv_blocks(const std::vector<int32_t>& block_ids, int count);

    int32_t alloc_gdp_slot();
    void free_gdp_slot(int32_t slot_id);

    // Register completed Attention KV blocks + optional 64-tok-aligned GDP checkpoint into Radix Prefix Cache.
    void register_prefix(const std::vector<int32_t>& tokens,
                         const std::vector<int32_t>& kv_block_ids,
                         int checkpoint_token_len,
                         int num_loops,
                         uint64_t adapter_ns);

    std::vector<int32_t> swap_out_blocks(const std::vector<int32_t>& gpu_block_ids);
    std::vector<int32_t> swap_in_blocks(const std::vector<int32_t>& host_block_ids);
    void free_host_swap_blocks(const std::vector<int32_t>& host_block_ids);

    void clear_prefix_cache();
    int free_kv_blocks_including_evictable() const;
    int free_gdp_slots() const;
    size_t bytes_per_kv_block() const { return bytes_per_kv_block_; }
    size_t bytes_per_gdp_slot() const { return bytes_per_gdp_slot_; }
    RecurrentKvCacheMode kv_mode() const { return kv_mode_; }
    CachePoolStats stats() const;

    static uint64_t namespace_seed(int num_loops, uint64_t adapter_ns);
    static uint64_t hash_block(uint64_t parent_hash, const int32_t* toks, int count);

private:
    struct KvBlockMeta {
        int ref_count = 0;
        bool in_prefix_cache = false;
        uint64_t prefix_hash = 0;
        std::vector<int32_t> tokens;
        std::list<int32_t>::iterator lru_it;
    };

    struct GdpCheckpointMeta {
        bool valid = false;
        uint64_t prefix_hash = 0;
        int token_len = 0;
        std::vector<int32_t> tokens;
        std::list<int32_t>::iterator lru_it;
    };

    bool evict_one_kv_block();
    int32_t alloc_gdp_checkpoint_slot();

    Dory2Config cfg_;
    KvPrecision kvp_ = KvPrecision::FP8_E4M3;
    RecurrentKvCacheMode kv_mode_ = RecurrentKvCacheMode::LastLoop;
    int max_loops_ = 4;
    size_t bytes_per_kv_block_ = 0;
    size_t bytes_per_gdp_slot_ = 0;

    mutable std::recursive_mutex mu_;
    std::vector<KvBlockMeta> kv_blocks_;
    std::vector<int32_t> free_kv_blocks_;
    std::list<int32_t> evictable_kv_lru_;
    std::unordered_map<uint64_t, std::vector<int32_t>> kv_prefix_table_;

    std::vector<int32_t> free_gdp_slots_;
    int total_gdp_slots_ = 0;

    std::vector<GdpCheckpointMeta> gdp_ckpts_;
    std::vector<int32_t> free_gdp_ckpts_;
    std::list<int32_t> gdp_ckpt_lru_;
    std::unordered_map<uint64_t, int32_t> gdp_ckpt_table_;

    std::vector<int32_t> free_host_blocks_;
    int total_host_blocks_ = 0;

    uint64_t prefix_hit_tokens_ = 0;
    uint64_t prefix_miss_tokens_ = 0;
    uint64_t evictions_ = 0;
};

} // namespace d2s
