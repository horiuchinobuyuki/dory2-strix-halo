#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace d2s {

// O(1) lossless 3-gram Prompt-Lookup Speculative Draft Index (zero GPU cost).
// Maintains a direct-mapped 65536-entry table (256 KiB, L2-resident) mapping the most recent
// occurrence of each 3-gram (t0, t1, t2) in [prompt + generated_so_far] to its end index `p`.
// Exact token equality is always verified before proposing `tokens[p + 1 .. p + len]`, so hash
// collisions never produce bogus drafts, and GPU verification via `forward_verify_greedy`
// checks each proposed token.
class PromptLookupIndex {
public:
    static constexpr uint32_t kTableSize = 65536;
    static constexpr uint32_t kTableMask = kTableSize - 1;

    PromptLookupIndex() : table_(kTableSize, -1) {}

    void init(const std::vector<int32_t>& prompt_ids) {
        std::fill(table_.begin(), table_.end(), -1);
        tokens_ = prompt_ids;
        const int n = static_cast<int>(tokens_.size());
        // Index all trigrams ending at i in [2, n - 2] (leave n - 1 unindexed until next push
        // so querying the current suffix never self-matches).
        for (int i = 2; i + 1 < n; ++i) {
            table_[hash3(tokens_[i - 2], tokens_[i - 1], tokens_[i])] = i;
        }
    }

    void push(int32_t tok) {
        const int n = static_cast<int>(tokens_.size());
        if (n >= 3) {
            table_[hash3(tokens_[n - 3], tokens_[n - 2], tokens_[n - 1])] = n - 1;
        }
        tokens_.push_back(tok);
    }

    std::vector<int32_t> propose(int max_draft) const {
        const int n = static_cast<int>(tokens_.size());
        if (n < 4 || max_draft <= 0) return {};
        const int32_t t0 = tokens_[n - 3];
        const int32_t t1 = tokens_[n - 2];
        const int32_t t2 = tokens_[n - 1];
        const int p = table_[hash3(t0, t1, t2)];
        if (p < 2 || p + 1 >= n) return {};
        if (tokens_[p - 2] != t0 || tokens_[p - 1] != t1 || tokens_[p] != t2) return {};
        const int len = std::min(max_draft, n - 1 - p);
        if (len <= 0) return {};
        return std::vector<int32_t>(tokens_.begin() + p + 1, tokens_.begin() + p + 1 + len);
    }

    size_t size() const { return tokens_.size(); }

private:
    static inline uint32_t hash3(int32_t a, int32_t b, int32_t c) {
        uint32_t h = static_cast<uint32_t>(a) * 2654435761u;
        h ^= static_cast<uint32_t>(b) * 2246822519u;
        h = (h << 13) | (h >> 19);
        h ^= static_cast<uint32_t>(c) * 3266489917u;
        h ^= (h >> 16);
        return h & kTableMask;
    }

    std::vector<int32_t> table_;
    std::vector<int32_t> tokens_;
};

} // namespace d2s
