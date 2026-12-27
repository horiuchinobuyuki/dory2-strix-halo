#pragma once

#include "d2s/json.hpp"
#include "d2s/tokenizer.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace d2s {

struct SftSample {
    std::vector<int32_t> input_ids; // length == seq_len
    std::vector<int32_t> targets;   // length == seq_len (-100 masked)
    std::vector<int32_t> doc_ids;   // length == seq_len (for Sequence Packing)
};

struct DpoSample {
    std::vector<int32_t> chosen_ids;    // length == seq_len
    std::vector<int32_t> chosen_tgts;   // length == seq_len (-100 masked on prompt/pad)
    std::vector<int32_t> rejected_ids;  // length == seq_len
    std::vector<int32_t> rejected_tgts; // length == seq_len (-100 masked on prompt/pad)
    // Optional precomputed reference sum log-probs (NaN if not precomputed)
    bool has_ref_logp = false;
    float ref_chosen_logp = 0.0f;
    float ref_rejected_logp = 0.0f;
};

struct DatasetOptions {
    int seq_len = 1024;
    bool assistant_only = true;
    bool use_chat_template = true;
    bool enable_thinking = false;
};

namespace detail {

inline void finalize_sft_sample(const std::vector<int32_t>& full_ids,
                                const std::vector<uint8_t>& loss_mask,
                                int seq_len, int32_t pad_id,
                                SftSample& out) {
    out.input_ids.assign(seq_len, pad_id);
    out.targets.assign(seq_len, -100);
    out.doc_ids.assign(seq_len, 0);
    const int n = std::min<int>(static_cast<int>(full_ids.size()), seq_len);
    for (int t = 0; t < n; ++t) {
        out.input_ids[t] = full_ids[t];
    }
    for (int t = 0; t + 1 < n; ++t) {
        if (t + 1 < static_cast<int>(loss_mask.size()) && loss_mask[t + 1]) {
            out.targets[t] = full_ids[t + 1];
        }
    }
}

inline void finalize_sft_prefix_mask(const std::vector<int32_t>& full_ids,
                                     int prompt_len, int seq_len, int32_t pad_id,
                                     SftSample& out) {
    std::vector<uint8_t> mask(full_ids.size(), 1);
    int mlen = std::min<int>(prompt_len, static_cast<int>(mask.size()));
    for (int i = 0; i < mlen; ++i) mask[i] = 0;
    finalize_sft_sample(full_ids, mask, seq_len, pad_id, out);
}

inline const JsonValue* json_find(const JsonValue& obj, const std::string& key) {
    if (!obj.contains(key)) return nullptr;
    return &obj.at(key);
}

inline std::vector<ChatMessage> parse_messages_array(const JsonValue& arr) {
    std::vector<ChatMessage> msgs;
    if (!arr.is_array()) return msgs;
    for (const auto& m : arr.as_array()) {
        if (!m.is_object()) continue;
        ChatMessage cm;
        if (const auto* r = json_find(m, "role"); r && r->is_string()) cm.role = r->as_string();
        if (const auto* c = json_find(m, "content"); c && c->is_string()) cm.content = c->as_string();
        if (const auto* rc = json_find(m, "reasoning_content"); rc && rc->is_string()) {
            cm.reasoning_content = rc->as_string();
        }
        msgs.push_back(std::move(cm));
    }
    return msgs;
}

} // namespace detail

// Pure C++20 SFT JSONL loader supporting:
//  1) {"messages": [{"role":"system"|"user"|"assistant", "content":"..."}, ...]}
//     (renders with exact Dory 2.0 chat_template.jinja + exact per-assistant-turn loss mask)
//  2) {"prompt": "...", "completion": "..."}
//  3) {"text": "..."}
inline std::vector<SftSample> load_sft_jsonl(const std::string& path,
                                             const Tokenizer& tok,
                                             const DatasetOptions& opts) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open SFT JSONL: " + path);

    std::vector<SftSample> out;
    const int32_t pad_id = tok.pad_id();
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        size_t first_ns = line.find_first_not_of(" \t\r\n");
        if (first_ns == std::string::npos || line[first_ns] != '{') continue;

        JsonValue j = JsonParser::parse(line);
        if (!j.is_object()) continue;

        SftSample sample;
        if (const auto* j_msgs = detail::json_find(j, "messages"); j_msgs && j_msgs->is_array()) {
            auto msgs = detail::parse_messages_array(*j_msgs);
            if (msgs.empty()) continue;

            ChatTemplateOptions ct;
            ct.add_generation_prompt = false;
            ct.enable_thinking = opts.enable_thinking;
            ct.truncate_history_thinking = false;

            std::string full_text = Tokenizer::apply_chat_template(msgs, ct);
            auto full_ids = tok.encode(full_text, false);
            if (full_ids.size() < 2) continue;

            std::vector<uint8_t> mask(full_ids.size(), opts.assistant_only ? 0 : 1);
            if (opts.assistant_only) {
                // Exact assistant-turn masking: compute prefix lengths before each assistant turn
                for (size_t i = 0; i < msgs.size(); ++i) {
                    if (msgs[i].role != "assistant") continue;
                    std::vector<ChatMessage> pre(msgs.begin(), msgs.begin() + static_cast<ptrdiff_t>(i));
                    std::vector<ChatMessage> inc(msgs.begin(), msgs.begin() + static_cast<ptrdiff_t>(i + 1));
                    ChatTemplateOptions ct_pre = ct;
                    ct_pre.add_generation_prompt = true;
                    std::string s_pre = Tokenizer::apply_chat_template(pre, ct_pre);
                    std::string s_inc = Tokenizer::apply_chat_template(inc, ct);
                    auto ids_pre = tok.encode(s_pre, false);
                    auto ids_inc = tok.encode(s_inc, false);
                    size_t beg = std::min(ids_pre.size(), mask.size());
                    size_t end = std::min(ids_inc.size(), mask.size());
                    for (size_t k = beg; k < end; ++k) mask[k] = 1;
                }
            }
            detail::finalize_sft_sample(full_ids, mask, opts.seq_len, pad_id, sample);
            out.push_back(std::move(sample));
        } else if (const auto* jp = detail::json_find(j, "prompt"); jp && jp->is_string()) {
            const auto* jc = detail::json_find(j, "completion");
            if (!jc) jc = detail::json_find(j, "response");
            if (!jc || !jc->is_string()) continue;

            if (opts.use_chat_template) {
                std::vector<ChatMessage> pre = {{"user", jp->as_string(), "", {}}};
                std::vector<ChatMessage> full = {
                    {"user", jp->as_string(), "", {}},
                    {"assistant", jc->as_string(), "", {}}
                };
                ChatTemplateOptions ct_pre;
                ct_pre.add_generation_prompt = true;
                ct_pre.enable_thinking = opts.enable_thinking;
                ChatTemplateOptions ct_full;
                ct_full.add_generation_prompt = false;
                ct_full.enable_thinking = opts.enable_thinking;
                auto p_ids = tok.encode(Tokenizer::apply_chat_template(pre, ct_pre), false);
                auto f_ids = tok.encode(Tokenizer::apply_chat_template(full, ct_full), false);
                detail::finalize_sft_prefix_mask(
                    f_ids, opts.assistant_only ? static_cast<int>(p_ids.size()) : 0,
                    opts.seq_len, pad_id, sample);
            } else {
                auto p_ids = tok.encode(jp->as_string(), true);
                auto f_ids = tok.encode(jp->as_string() + jc->as_string(), true);
                f_ids.push_back(tok.eos_id());
                detail::finalize_sft_prefix_mask(
                    f_ids, opts.assistant_only ? static_cast<int>(p_ids.size()) : 0,
                    opts.seq_len, pad_id, sample);
            }
            out.push_back(std::move(sample));
        } else if (const auto* jt = detail::json_find(j, "text"); jt && jt->is_string()) {
            auto f_ids = tok.encode(jt->as_string(), true);
            f_ids.push_back(tok.eos_id());
            detail::finalize_sft_prefix_mask(f_ids, 0, opts.seq_len, pad_id, sample);
            out.push_back(std::move(sample));
        }
    }

    size_t dropped = 0;
    out.erase(std::remove_if(out.begin(), out.end(), [&](const SftSample& s) {
        for (int32_t t : s.targets) if (t >= 0) return false;
        ++dropped;
        return true;
    }), out.end());
    if (dropped > 0) {
        std::printf("[dataset] Filtered %zu zero-target SFT samples.\n", dropped);
    }
    std::printf("[dataset] Loaded %zu SFT samples from %s (seq=%d, assistant_only=%d, chat_tpl=%d)\n",
                out.size(), path.c_str(), opts.seq_len,
                opts.assistant_only ? 1 : 0, opts.use_chat_template ? 1 : 0);
    return out;
}

// Pure C++20 DPO JSONL loader supporting:
//  1) {"prompt": "...", "chosen": "...", "rejected": "..."}
//  2) {"messages": [...], "chosen": "...", "rejected": "..."}
inline std::vector<DpoSample> load_dpo_jsonl(const std::string& path,
                                             const Tokenizer& tok,
                                             const DatasetOptions& opts) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open DPO JSONL: " + path);

    std::vector<DpoSample> out;
    const int32_t pad_id = tok.pad_id();
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        size_t first_ns = line.find_first_not_of(" \t\r\n");
        if (first_ns == std::string::npos || line[first_ns] != '{') continue;

        JsonValue j = JsonParser::parse(line);
        if (!j.is_object()) continue;

        const auto* jc = detail::json_find(j, "chosen");
        const auto* jr = detail::json_find(j, "rejected");
        if (!jc || !jr || !jc->is_string() || !jr->is_string()) continue;

        std::vector<int32_t> p_ids, c_ids, r_ids;
        if (const auto* j_msgs = detail::json_find(j, "messages"); j_msgs && j_msgs->is_array()) {
            auto pre = detail::parse_messages_array(*j_msgs);
            auto full_c = pre;
            full_c.push_back({"assistant", jc->as_string(), "", {}});
            auto full_r = pre;
            full_r.push_back({"assistant", jr->as_string(), "", {}});

            ChatTemplateOptions ct_pre;
            ct_pre.add_generation_prompt = true;
            ct_pre.enable_thinking = opts.enable_thinking;
            ChatTemplateOptions ct_full;
            ct_full.add_generation_prompt = false;
            ct_full.enable_thinking = opts.enable_thinking;

            p_ids = tok.encode(Tokenizer::apply_chat_template(pre, ct_pre), false);
            c_ids = tok.encode(Tokenizer::apply_chat_template(full_c, ct_full), false);
            r_ids = tok.encode(Tokenizer::apply_chat_template(full_r, ct_full), false);
        } else if (const auto* jp = detail::json_find(j, "prompt"); jp && jp->is_string()) {
            if (opts.use_chat_template) {
                std::vector<ChatMessage> pre = {{"user", jp->as_string(), "", {}}};
                std::vector<ChatMessage> full_c = {
                    {"user", jp->as_string(), "", {}},
                    {"assistant", jc->as_string(), "", {}}
                };
                std::vector<ChatMessage> full_r = {
                    {"user", jp->as_string(), "", {}},
                    {"assistant", jr->as_string(), "", {}}
                };
                ChatTemplateOptions ct_pre;
                ct_pre.add_generation_prompt = true;
                ct_pre.enable_thinking = opts.enable_thinking;
                ChatTemplateOptions ct_full;
                ct_full.add_generation_prompt = false;
                ct_full.enable_thinking = opts.enable_thinking;

                p_ids = tok.encode(Tokenizer::apply_chat_template(pre, ct_pre), false);
                c_ids = tok.encode(Tokenizer::apply_chat_template(full_c, ct_full), false);
                r_ids = tok.encode(Tokenizer::apply_chat_template(full_r, ct_full), false);
            } else {
                p_ids = tok.encode(jp->as_string(), true);
                c_ids = tok.encode(jp->as_string() + jc->as_string(), true);
                c_ids.push_back(tok.eos_id());
                r_ids = tok.encode(jp->as_string() + jr->as_string(), true);
                r_ids.push_back(tok.eos_id());
            }
        } else {
            continue;
        }

        SftSample sc, sr;
        detail::finalize_sft_prefix_mask(c_ids, static_cast<int>(p_ids.size()), opts.seq_len, pad_id, sc);
        detail::finalize_sft_prefix_mask(r_ids, static_cast<int>(p_ids.size()), opts.seq_len, pad_id, sr);

        bool has_c = false, has_r = false;
        for (int32_t t : sc.targets) if (t >= 0) { has_c = true; break; }
        for (int32_t t : sr.targets) if (t >= 0) { has_r = true; break; }
        if (!has_c || !has_r) continue;

        DpoSample ds;
        ds.chosen_ids = std::move(sc.input_ids);
        ds.chosen_tgts = std::move(sc.targets);
        ds.rejected_ids = std::move(sr.input_ids);
        ds.rejected_tgts = std::move(sr.targets);
        out.push_back(std::move(ds));
    }
    std::printf("[dataset] Loaded %zu DPO pairs from %s (seq=%d, chat_tpl=%d)\n",
                out.size(), path.c_str(), opts.seq_len, opts.use_chat_template ? 1 : 0);
    return out;
}

// Greedy First-Fit Sequence Packing with exact doc_ids (prevents cross-document attention & GDP leakage!)
inline std::vector<SftSample> pack_sft_samples(const std::vector<SftSample>& raw,
                                               int seq_len, int32_t pad_id) {
    std::vector<SftSample> packed;
    SftSample cur;
    cur.input_ids.assign(seq_len, pad_id);
    cur.targets.assign(seq_len, -100);
    cur.doc_ids.assign(seq_len, -1);
    int cur_pos = 0;
    int cur_doc = 0;
    size_t total_valid_toks = 0;

    auto flush = [&]() {
        if (cur_pos > 0) {
            packed.push_back(std::move(cur));
            cur.input_ids.assign(seq_len, pad_id);
            cur.targets.assign(seq_len, -100);
            cur.doc_ids.assign(seq_len, -1);
            cur_pos = 0;
            cur_doc = 0;
        }
    };

    for (const auto& s : raw) {
        int len = static_cast<int>(s.input_ids.size());
        while (len > 1 && s.input_ids[len - 1] == pad_id && s.targets[len - 1] == -100) --len;
        if (len <= 1) continue;
        if (cur_pos + len > seq_len) flush();
        int copy_len = std::min(len, seq_len - cur_pos);
        for (int t = 0; t < copy_len; ++t) {
            cur.input_ids[cur_pos + t] = s.input_ids[t];
            cur.targets[cur_pos + t] = (t == copy_len - 1) ? -100 : s.targets[t];
            cur.doc_ids[cur_pos + t] = cur_doc;
            if (cur.targets[cur_pos + t] >= 0) ++total_valid_toks;
        }
        cur_pos += copy_len;
        ++cur_doc;
    }
    flush();

    double ratio = raw.empty() ? 1.0 : static_cast<double>(raw.size()) / std::max<size_t>(1, packed.size());
    std::printf("[dataset] Sequence Packing: %zu raw -> %zu packed (%.2fx denser, %zu valid targets)\n",
                raw.size(), packed.size(), ratio, total_valid_toks);
    return packed;
}

} // namespace d2s
