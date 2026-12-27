#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace d2s {

struct ChatToolCall {
    std::string name;
    std::vector<std::pair<std::string, std::string>> arguments; // ordered (key, serialized value)
};

struct ChatToolParam {
    std::string name;
    std::string type;
    std::string description;
    std::vector<std::string> enum_values; // raw JSON literals or strings
    std::vector<std::pair<std::string, std::string>> extra_keys;
};

struct ChatToolDef {
    std::string name;
    std::string description;
    std::vector<ChatToolParam> parameters;
    std::vector<std::string> required;
    std::vector<std::pair<std::string, std::string>> extra_param_keys;
    std::vector<std::pair<std::string, std::string>> extra_tool_keys;
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::vector<ChatToolCall> tool_calls;
};

struct ChatTemplateOptions {
    bool add_generation_prompt = true;
    bool enable_thinking = true;
    bool medium_effort = false;
    bool truncate_history_thinking = true;
    std::vector<ChatToolDef> tools;
};

// Pure C++20 ByteLevel BPE Tokenizer + exact Dory 2.0 chat_template.jinja renderer.
// Zero Python / external runtime dependencies.
class Tokenizer {
public:
    void load_from_dir(const std::string& model_dir);
    void load_hf_json(const std::string& tokenizer_json_path);
    void load_mock_byte_tokenizer();

    std::vector<int32_t> encode(std::string_view text, bool add_bos = false) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const;
    std::string decode_token(int32_t id, bool skip_special_tokens = false) const;

    // Exact match to NVIDIA-Nemotron-Labs-Dory2.0-4B chat_template.jinja
    static std::string apply_chat_template(const std::vector<ChatMessage>& messages,
                                           const ChatTemplateOptions& opts = {});

    int vocab_size() const { return static_cast<int>(id_to_piece_.size()); }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t pad_id() const { return pad_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t think_start_id() const { return think_start_id_; }
    int32_t think_end_id() const { return think_end_id_; }
    bool is_special(int32_t id) const;
    bool is_loaded() const { return !id_to_piece_.empty(); }

private:
    struct BpeEntry {
        uint64_t key = UINT64_MAX;
        uint32_t rank = UINT32_MAX;
        int32_t merged_id = -1;
    };

    struct AddedTrieNode {
        int32_t token_id = -1;
        uint32_t edge_begin = 0;
        uint32_t edge_end = 0;
    };

    struct AddedTrieEdge {
        uint8_t ch = 0;
        int32_t child = -1;
    };

    void build_byte_tables();
    void build_added_trie();
    bool bpe_lookup(int32_t left, int32_t right, uint32_t& out_rank, int32_t& out_merged) const;
    void encode_segment(std::string_view seg, std::vector<int32_t>& out) const;
    void bpe_encode_piece(std::string_view raw_bytes, std::vector<int32_t>& out) const;

    bool mock_mode_ = false;
    int32_t bos_id_ = 1;
    int32_t eos_id_ = 11;
    int32_t pad_id_ = 11;
    int32_t im_start_id_ = 10;
    int32_t im_end_id_ = 11;
    int32_t think_start_id_ = 12;
    int32_t think_end_id_ = 13;

    std::vector<std::string> id_to_piece_;
    std::vector<uint8_t> is_special_;
    std::vector<uint8_t> is_added_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::vector<std::pair<std::string, int32_t>> added_tokens_;

    // Compact Trie for longest-match added_tokens splitting
    std::vector<AddedTrieNode> added_nodes_;
    std::vector<AddedTrieEdge> added_edges_;
    int32_t added_root_next_[256]{};

    // Open-addressed hash table for O(1) BPE merge rank lookup
    std::vector<BpeEntry> bpe_table_;
    uint32_t bpe_mask_ = 0;

    // GPT-2 ByteLevel tables
    std::string byte_to_utf8_[256];
    int32_t byte_to_token_id_[256]{};
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;
};

} // namespace d2s
