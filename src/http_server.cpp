#include "d2s/http_server.hpp"
#include "d2s/prompt_lookup.hpp"

#if D2S_USE_HIP

#include "d2s/json.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace d2s {

namespace {

static std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv.size(), '\0');
    for (size_t i = 0; i < sv.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(sv[i]);
        out[i] = static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c);
    }
    return out;
}

static std::string trim_ws(std::string_view sv) {
    size_t b = 0, e = sv.size();
    while (b < e && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n')) ++b;
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n')) --e;
    return std::string(sv.substr(b, e - b));
}

static bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef MSG_NOSIGNAL
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
#else
        ssize_t n = ::send(fd, data + sent, len - sent, 0);
#endif
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

static bool send_str(int fd, std::string_view sv) {
    return send_all(fd, sv.data(), sv.size());
}

static void send_http_response(int fd, int status, const char* status_text,
                               const char* content_type, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    (void)send_str(fd, oss.str());
}

static void send_json_error(int fd, int status, const char* status_text, const std::string& msg) {
    JsonValue err = JsonValue::Object{
        {"error", JsonValue::Object{
            {"message", msg},
            {"type", "invalid_request_error"},
        }}
    };
    send_http_response(fd, status, status_text, "application/json", err.dump());
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
};

static bool read_http_request(int fd, HttpRequest& req, size_t max_body_bytes = 64ULL * 1024 * 1024) {
    std::string buf;
    buf.reserve(4096);
    char tmp[65536];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
        if (buf.size() > 128 * 1024) return false;
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        buf.append(tmp, static_cast<size_t>(n));
        header_end = buf.find("\r\n\r\n");
    }

    std::string header_part = buf.substr(0, header_end);
    std::string rest = buf.substr(header_end + 4);

    std::istringstream hs(header_part);
    std::string req_line;
    if (!std::getline(hs, req_line)) return false;
    if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();
    {
        std::istringstream ls(req_line);
        std::string target, ver;
        if (!(ls >> req.method >> target >> ver)) return false;
        size_t qpos = target.find('?');
        if (qpos == std::string::npos) {
            req.path = target;
        } else {
            req.path = target.substr(0, qpos);
            req.query = target.substr(qpos + 1);
        }
    }

    std::string line;
    while (std::getline(hs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string k = to_lower_ascii(trim_ws(std::string_view(line).substr(0, colon)));
        std::string v = trim_ws(std::string_view(line).substr(colon + 1));
        req.headers[k] = v;
    }

    auto te_it = req.headers.find("transfer-encoding");
    bool is_chunked = (te_it != req.headers.end() &&
                       to_lower_ascii(te_it->second).find("chunked") != std::string::npos);

    if (is_chunked) {
        std::string raw = std::move(rest);
        std::string decoded;
        size_t pos = 0;
        while (true) {
            while (raw.find("\r\n", pos) == std::string::npos) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw.append(tmp, static_cast<size_t>(n));
            }
            size_t crlf = raw.find("\r\n", pos);
            std::string hex_sz = raw.substr(pos, crlf - pos);
            size_t semi = hex_sz.find(';');
            if (semi != std::string::npos) hex_sz.resize(semi);
            size_t chunk_len = std::strtoull(hex_sz.c_str(), nullptr, 16);
            pos = crlf + 2;
            if (chunk_len == 0) break;
            if (decoded.size() + chunk_len > max_body_bytes) return false;
            while (raw.size() - pos < chunk_len + 2) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw.append(tmp, static_cast<size_t>(n));
            }
            decoded.append(raw, pos, chunk_len);
            pos += chunk_len + 2;
        }
        req.body = std::move(decoded);
        return true;
    }

    size_t content_len = 0;
    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) {
        content_len = std::strtoull(cl_it->second.c_str(), nullptr, 10);
    }
    if (content_len > max_body_bytes) return false;

    req.body = std::move(rest);
    if (req.body.size() < content_len) {
        req.body.reserve(content_len);
        while (req.body.size() < content_len) {
            ssize_t n = ::recv(fd, tmp, std::min(sizeof(tmp), content_len - req.body.size()), 0);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                return false;
            }
            req.body.append(tmp, static_cast<size_t>(n));
        }
    } else if (req.body.size() > content_len) {
        req.body.resize(content_len);
    }
    return true;
}

// Validate and sanitize arbitrary byte sequences into strict RFC 3629 UTF-8.
// Incomplete multi-byte sequences truncated at the very end (e.g. max_tokens mid-kanji) are
// trimmed cleanly; stray invalid interior bytes are replaced with U+FFFD.
static std::string sanitize_utf8(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        size_t need = 0;
        uint32_t cp = 0;
        if ((c & 0xE0) == 0xC0 && c >= 0xC2) {
            need = 2; cp = c & 0x1F;
        } else if ((c & 0xF0) == 0xE0) {
            need = 3; cp = c & 0x0F;
        } else if ((c & 0xF8) == 0xF0 && c <= 0xF4) {
            need = 4; cp = c & 0x07;
        } else {
            // Invalid lead / stray continuation byte
            out += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        if (i + need > n) {
            // Truncated multi-byte character at tail: trim cleanly
            break;
        }
        bool valid = true;
        for (size_t k = 1; k < need; ++k) {
            unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc & 0xC0) != 0x80) { valid = false; break; }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (valid) {
            if ((need == 3 && (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))) ||
                (need == 4 && (cp < 0x10000 || cp > 0x10FFFF))) {
                valid = false;
            }
        }
        if (valid) {
            out.append(s.data() + i, need);
            i += need;
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
        }
    }
    return out;
}

// Compute length of valid complete UTF-8 prefix so SSE chunks never split a multi-byte character.
static size_t valid_utf8_prefix_len(const std::string& s) {
    size_t n = s.size();
    if (n == 0) return 0;
    for (size_t back = 1; back <= std::min<size_t>(3, n); ++back) {
        unsigned char b = static_cast<unsigned char>(s[n - back]);
        if ((b & 0x80) == 0) return n;
        if ((b & 0xC0) == 0xC0) {
            size_t need = 0;
            if ((b & 0xE0) == 0xC0) need = 2;
            else if ((b & 0xF0) == 0xE0) need = 3;
            else if ((b & 0xF8) == 0xF0) need = 4;
            else return n;
            return (back < need) ? (n - back) : n;
        }
    }
    return n;
}

struct TokenEvent {
    int32_t token_id = -1;
    bool finished = false;
    std::string finish_reason;
};

struct ServingRequest {
    uint64_t id = 0;
    std::string completion_id;
    bool is_chat = true;
    bool stream = false;
    std::vector<int32_t> prompt_ids;
    int system_boundary = 0; // Optional exact token boundary after system prompt for Radix Cache
    int num_loops = 2;
    int prefill_loops = 0;       // 0 = same as num_loops; < num_loops enables Split-K Prefill
    int prefill_tail_tokens = 256;
    bool split_copied = false;
    int max_tokens = 1024;
    bool ignore_eos = false;
    int adapter_id = 0;
    std::string adapter_name;
    int speculative_draft_loops = 0; // 0 = engine default
    SamplingParams sampling;
    std::vector<std::string> stop_sequences;

    // Runtime state (owned by GPU engine thread once admitted)
    int slot = -1;
    int cur_pos = 0;
    int cached_prefix_tokens = 0;
    bool prefill_done = false;
    bool saved_sys_cp = false;
    int next_periodic_cp = 4096;
    std::vector<int32_t> generated_ids;
    PromptLookupIndex lookup_index;
    bool lookup_ready = false;
    std::chrono::steady_clock::time_point arrival_ts;
    std::chrono::steady_clock::time_point first_tok_ts;
    bool got_first_tok = false;

    // Producer-consumer token queue (GPU engine thread -> HTTP connection thread)
    std::mutex ch_mu;
    std::condition_variable ch_cv;
    std::deque<TokenEvent> events;
    bool done = false;
    std::atomic<bool> cancelled{false};

    void push_token(int32_t tok_id, bool is_done, const std::string& reason = "") {
        {
            std::lock_guard<std::mutex> lk(ch_mu);
            events.push_back(TokenEvent{tok_id, is_done, reason});
            if (is_done) done = true;
        }
        ch_cv.notify_one();
    }

    void finish(const std::string& reason) {
        {
            std::lock_guard<std::mutex> lk(ch_mu);
            if (!done) {
                events.push_back(TokenEvent{-1, true, reason});
                done = true;
            }
        }
        ch_cv.notify_one();
    }
};

} // namespace

struct Dory2HttpServer::Impl {
    Dory2ModelHip& model;
    const Tokenizer& tok;
    ServeOptions opts;

    int listen_fd = -1;
    std::atomic<bool> running{false};
    std::atomic<uint64_t> next_req_id{1};

    // Engine queue & sync
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<std::shared_ptr<ServingRequest>> pending;
    std::thread engine_thread;

    // Metrics
    std::atomic<uint64_t> total_requests{0};
    std::atomic<uint64_t> completed_requests{0};
    std::atomic<uint64_t> active_slots_gauge{0};
    std::atomic<uint64_t> pending_gauge{0};
    std::atomic<uint64_t> total_prompt_tokens{0};
    std::atomic<uint64_t> total_generated_tokens{0};
    std::atomic<uint64_t> total_ttft_us{0};
    std::atomic<uint64_t> total_ttft_cnt{0};
    std::atomic<uint64_t> total_tpot_us{0};
    std::atomic<uint64_t> total_tpot_cnt{0};
    std::atomic<uint64_t> total_spec_accepted{0};
    std::atomic<uint64_t> total_spec_drafted{0};

    Impl(Dory2ModelHip& m, const Tokenizer& t, const ServeOptions& o)
        : model(m), tok(t), opts(o) {}

    bool is_eos(int32_t id) const {
        for (int e : model.config().eos_token_ids) {
            if (e == id) return true;
        }
        return id == tok.eos_id();
    }

    void submit_request(std::shared_ptr<ServingRequest> req) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            pending.push_back(std::move(req));
            pending_gauge.store(pending.size(), std::memory_order_relaxed);
        }
        q_cv.notify_one();
    }

    void engine_loop() {
        const int max_seqs = model.options().max_seqs;
        const int max_seq_len = model.options().max_seq_len;
        std::vector<int> free_slots;
        free_slots.reserve(max_seqs);
        for (int s = max_seqs - 1; s >= 0; --s) free_slots.push_back(s);

        std::vector<std::shared_ptr<ServingRequest>> active;
        active.reserve(max_seqs);

        auto release_req = [&](size_t idx, const std::string& reason) {
            auto r = active[idx];
            if (!r->done) r->finish(reason);
            free_slots.push_back(r->slot);
            active.erase(active.begin() + static_cast<ptrdiff_t>(idx));
            active_slots_gauge.store(active.size(), std::memory_order_relaxed);
            completed_requests.fetch_add(1, std::memory_order_relaxed);
            if (r->got_first_tok && r->generated_ids.size() > 1) {
                auto now = std::chrono::steady_clock::now();
                double dec_us = std::chrono::duration<double, std::micro>(now - r->first_tok_ts).count();
                total_tpot_us.fetch_add(static_cast<uint64_t>(dec_us), std::memory_order_relaxed);
                total_tpot_cnt.fetch_add(static_cast<uint64_t>(r->generated_ids.size() - 1), std::memory_order_relaxed);
            }
        };

        while (running.load(std::memory_order_relaxed) || !active.empty()) {
            // 1. Admit pending requests into free GPU slots (wait if idle)
            {
                std::unique_lock<std::mutex> lk(q_mu);
                if (active.empty() && pending.empty()) {
                    q_cv.wait_for(lk, std::chrono::milliseconds(20), [&] {
                        return !running.load(std::memory_order_relaxed) || !pending.empty();
                    });
                }
                while (!free_slots.empty() && !pending.empty()) {
                    auto req = std::move(pending.front());
                    pending.pop_front();
                    if (req->cancelled.load(std::memory_order_relaxed)) {
                        req->finish("cancelled");
                        continue;
                    }
                    int prompt_len = static_cast<int>(req->prompt_ids.size());
                    if (prompt_len <= 0 || prompt_len >= max_seq_len) {
                        req->finish("length");
                        continue;
                    }
                    req->slot = free_slots.back();
                    free_slots.pop_back();
                    req->cur_pos = 0;
                    req->prefill_done = false;
                    req->next_periodic_cp = 1024;
                    active.push_back(std::move(req));
                }
                pending_gauge.store(pending.size(), std::memory_order_relaxed);
                active_slots_gauge.store(active.size(), std::memory_order_relaxed);
            }

            if (active.empty()) continue;

            // Prune any cancelled requests first
            for (size_t i = active.size(); i > 0; --i) {
                if (active[i - 1]->cancelled.load(std::memory_order_relaxed)) {
                    release_req(i - 1, "cancelled");
                }
            }
            if (active.empty()) continue;

            // Partition active into Decoding vs Prefilling
            std::vector<size_t> decode_indices;
            std::vector<size_t> prefill_indices;
            for (size_t i = 0; i < active.size(); ++i) {
                if (active[i]->prefill_done) decode_indices.push_back(i);
                else prefill_indices.push_back(i);
            }

            // 2. Step A: Batched Mixed-K Decode (all ready decoding slots run together in 1 HIP Graph!)
            if (!decode_indices.empty()) {
                bool used_spec = false;
                if (decode_indices.size() == 1 && prefill_indices.empty() &&
                    (opts.enable_loop_draft || opts.enable_prompt_lookup)) {
                    auto& r = active[decode_indices[0]];
                    int dk = (r->speculative_draft_loops > 0) ? r->speculative_draft_loops : opts.draft_k;
                    bool greedy = (r->sampling.temperature <= 0.0f || r->sampling.top_k == 1) &&
                                  (r->sampling.repetition_penalty == 1.0f);
                    int rem = r->max_tokens - static_cast<int>(r->generated_ids.size());
                    if (greedy && r->adapter_id == 0 && rem > 1 && r->cur_pos + 3 < max_seq_len) {
                        std::vector<int32_t> pl_drafts;
                        if (opts.enable_prompt_lookup) {
                            if (!r->lookup_ready) {
                                r->lookup_index.init(r->prompt_ids);
                                for (int32_t gt : r->generated_ids) r->lookup_index.push(gt);
                                r->lookup_ready = true;
                            }
                            pl_drafts = r->lookup_index.propose(std::min(7, rem - 1));
                        }
                        if (!pl_drafts.empty()) {
                            auto sr = model.speculative_verify_draft_greedy(
                                r->slot, r->cur_pos, r->num_loops, r->generated_ids.back(), pl_drafts);
                            total_spec_accepted.fetch_add(static_cast<uint64_t>(sr.accepted_draft), std::memory_order_relaxed);
                            total_spec_drafted.fetch_add(static_cast<uint64_t>(sr.drafted), std::memory_order_relaxed);
                            bool finished = false;
                            std::string reason = "length";
                            for (int32_t t : sr.emitted_tokens) {
                                r->generated_ids.push_back(t);
                                r->lookup_index.push(t);
                                ++r->cur_pos;
                                total_generated_tokens.fetch_add(1, std::memory_order_relaxed);
                                bool hit_eos = (!r->ignore_eos && is_eos(t));
                                bool hit_len = (static_cast<int>(r->generated_ids.size()) >= r->max_tokens) ||
                                               (r->cur_pos >= max_seq_len);
                                if (hit_eos || hit_len) {
                                    finished = true;
                                    reason = hit_eos ? "stop" : "length";
                                    r->push_token(hit_eos ? -1 : t, true, reason);
                                    break;
                                } else {
                                    r->push_token(t, false);
                                }
                            }
                            if (finished) release_req(decode_indices[0], reason);
                            used_spec = true;
                        } else if (opts.enable_loop_draft && r->num_loops > dk) {
                            int dlen = std::min(opts.draft_len, rem - 1);
                            auto sr = model.speculative_step_greedy(
                                r->slot, r->cur_pos, r->num_loops, r->generated_ids.back(), dk, dlen);
                            total_spec_accepted.fetch_add(static_cast<uint64_t>(sr.accepted_draft), std::memory_order_relaxed);
                            total_spec_drafted.fetch_add(static_cast<uint64_t>(sr.drafted), std::memory_order_relaxed);
                            bool finished = false;
                            std::string reason = "length";
                            for (int32_t t : sr.emitted_tokens) {
                                r->generated_ids.push_back(t);
                                if (r->lookup_ready) r->lookup_index.push(t);
                                ++r->cur_pos;
                                total_generated_tokens.fetch_add(1, std::memory_order_relaxed);
                                bool hit_eos = (!r->ignore_eos && is_eos(t));
                                bool hit_len = (static_cast<int>(r->generated_ids.size()) >= r->max_tokens) ||
                                               (r->cur_pos >= max_seq_len);
                                if (hit_eos || hit_len) {
                                    finished = true;
                                    reason = hit_eos ? "stop" : "length";
                                    r->push_token(hit_eos ? -1 : t, true, reason);
                                    break;
                                } else {
                                    r->push_token(t, false);
                                }
                            }
                            if (finished) release_req(decode_indices[0], reason);
                            used_spec = true;
                        }
                    }
                }

                if (!used_spec) {
                    const size_t B = decode_indices.size();
                    std::vector<BatchSeqInput> batch;
                    std::vector<SamplingParams> sparams;
                    std::vector<std::vector<int32_t>> histories;
                    batch.reserve(B);
                    sparams.reserve(B);
                    histories.reserve(B);
                    bool any_stoch_or_rep = false;

                    for (size_t idx : decode_indices) {
                        auto& r = active[idx];
                        BatchSeqInput in;
                        in.slot = r->slot;
                        in.start_pos = r->cur_pos;
                        in.num_loops = r->num_loops;
                        in.tokens = {r->generated_ids.back()};
                        in.adapter_id = r->adapter_id;
                        batch.push_back(std::move(in));

                        SamplingParams sp = r->sampling;
                        sp.seed = r->sampling.seed +
                                  static_cast<uint64_t>(r->generated_ids.size()) * 0x9e3779b97f4a7c15ULL;
                        if ((sp.temperature > 0.0f && sp.top_k != 1) || sp.repetition_penalty != 1.0f) {
                            any_stoch_or_rep = true;
                        }
                        sparams.push_back(sp);
                        histories.push_back(r->generated_ids);
                    }

                    std::vector<int32_t> next_ids = any_stoch_or_rep
                        ? model.forward_sample(batch, sparams, histories)
                        : model.forward_greedy(batch);

                    std::vector<std::pair<size_t, std::string>> to_release;
                    for (size_t bi = 0; bi < B; ++bi) {
                        size_t aidx = decode_indices[bi];
                        auto& r = active[aidx];
                        int32_t tok_id = next_ids[bi];
                        r->generated_ids.push_back(tok_id);
                        if (r->lookup_ready) r->lookup_index.push(tok_id);
                        ++r->cur_pos;
                        total_generated_tokens.fetch_add(1, std::memory_order_relaxed);
                        bool hit_eos = (!r->ignore_eos && is_eos(tok_id));
                        bool hit_len = (static_cast<int>(r->generated_ids.size()) >= r->max_tokens) ||
                                       (r->cur_pos >= max_seq_len);
                        if (hit_eos || hit_len) {
                            std::string reason = hit_eos ? "stop" : "length";
                            r->push_token(hit_eos ? -1 : tok_id, true, reason);
                            to_release.emplace_back(aidx, reason);
                        } else {
                            r->push_token(tok_id, false);
                        }
                    }
                    std::sort(to_release.begin(), to_release.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                    for (const auto& [aidx, reason] : to_release) {
                        release_req(aidx, reason);
                    }
                }
            }

            // Recompute first prefilling request index (in case decode released a slot)
            size_t pf_idx = active.size();
            bool has_decoding = false;
            for (size_t i = 0; i < active.size(); ++i) {
                if (active[i]->prefill_done) has_decoding = true;
                else if (pf_idx == active.size()) pf_idx = i;
            }

            // 3. Step B: Interleaved Chunked Prefill + Radix Prefix Cache
            if (pf_idx < active.size()) {
                auto& r = active[pf_idx];
                const int prompt_len = static_cast<int>(r->prompt_ids.size());
                const int eff_pf_k = (r->prefill_loops > 0 && r->prefill_loops < r->num_loops)
                                     ? r->prefill_loops : r->num_loops;
                const bool use_split_k = (eff_pf_k < r->num_loops && r->prefill_tail_tokens > 0 &&
                                          prompt_len > r->prefill_tail_tokens);
                const int split_pos = use_split_k ? (prompt_len - r->prefill_tail_tokens) : prompt_len;
                const int cp_step = (prompt_len >= 16384) ? 8192 : 4096;

                // First chunk: reset slot and attempt Radix Prefix Cache restore (base model, K-agnostic when Split-K!)
                if (r->cur_pos == 0) {
                    model.reset_slot(r->slot);
                    r->next_periodic_cp = cp_step;
                    if (opts.enable_prefix_cache && r->adapter_id == 0) {
                        int cached = model.try_restore_prefix(r->slot, r->prompt_ids, use_split_k ? eff_pf_k : r->num_loops, split_pos);
                        if (cached > 0) {
                            r->cur_pos = cached;
                            r->cached_prefix_tokens = cached;
                            if (r->system_boundary > 0 && cached >= r->system_boundary) {
                                r->saved_sys_cp = true;
                            }
                            r->next_periodic_cp = ((cached / cp_step) + 1) * cp_step;
                        }
                    }
                }

                // If Split-K boundary reached (including directly from Radix cache hit), copy loop states once
                if (use_split_k && !r->split_copied && r->cur_pos >= split_pos) {
                    model.copy_loop_states(r->slot, r->cur_pos, eff_pf_k - 1, eff_pf_k, r->num_loops);
                    r->split_copied = true;
                }

                const bool in_cheap_prefix = (use_split_k && r->cur_pos < split_pos);
                const int chunk_k = in_cheap_prefix ? eff_pf_k : r->num_loops;
                const int phase_limit = in_cheap_prefix ? split_pos : prompt_len;

                int chunk_budget = has_decoding ? opts.prefill_chunk : opts.idle_prefill_chunk;
                chunk_budget = std::min(chunk_budget, model.options().max_batch_tokens);
                int next_pos = std::min(phase_limit, r->cur_pos + chunk_budget);

                // Snap chunk boundary to exact system_boundary / sparse periodic_cp (4K/8K) / end_cp
                bool save_after = false;
                if (opts.enable_prefix_cache && r->adapter_id == 0 && (!use_split_k || in_cheap_prefix)) {
                    if (!r->saved_sys_cp && r->system_boundary > r->cur_pos && r->system_boundary <= next_pos) {
                        next_pos = r->system_boundary;
                        save_after = true;
                    } else if (prompt_len >= 4096 && r->next_periodic_cp > r->cur_pos &&
                               r->next_periodic_cp < phase_limit && r->next_periodic_cp <= next_pos) {
                        next_pos = r->next_periodic_cp;
                        save_after = true;
                    } else if (next_pos == phase_limit) {
                        int end_cp = ((phase_limit - 1) / 64) * 64;
                        if (end_cp > r->cur_pos && end_cp < phase_limit) {
                            next_pos = end_cp;
                            save_after = true;
                        }
                    }
                }

                const bool is_final = (next_pos == prompt_len);
                std::vector<int32_t> chunk(r->prompt_ids.begin() + r->cur_pos,
                                           r->prompt_ids.begin() + next_pos);
                BatchSeqInput pfin;
                pfin.slot = r->slot;
                pfin.start_pos = r->cur_pos;
                pfin.num_loops = chunk_k;
                pfin.tokens = std::move(chunk);
                pfin.adapter_id = r->adapter_id;

                auto pf_out = model.forward({pfin}, false, false, is_final);
                r->cur_pos = next_pos;

                if (save_after && opts.enable_prefix_cache && r->adapter_id == 0) {
                    model.save_prefix_checkpoint(r->slot, r->prompt_ids, r->cur_pos, chunk_k);
                    if (r->cur_pos == r->system_boundary) r->saved_sys_cp = true;
                    while (r->next_periodic_cp <= r->cur_pos) r->next_periodic_cp += cp_step;
                }
                if (use_split_k && !r->split_copied && r->cur_pos >= split_pos) {
                    model.copy_loop_states(r->slot, r->cur_pos, eff_pf_k - 1, eff_pf_k, r->num_loops);
                    r->split_copied = true;
                }

                if (is_final) {
                    r->prefill_done = true;
                    r->got_first_tok = true;
                    r->first_tok_ts = std::chrono::steady_clock::now();
                    double ttft_us = std::chrono::duration<double, std::micro>(r->first_tok_ts - r->arrival_ts).count();
                    total_ttft_us.fetch_add(static_cast<uint64_t>(ttft_us), std::memory_order_relaxed);
                    total_ttft_cnt.fetch_add(1, std::memory_order_relaxed);
                    total_prompt_tokens.fetch_add(static_cast<uint64_t>(prompt_len), std::memory_order_relaxed);

                    bool need_samp = (r->sampling.temperature > 0.0f && r->sampling.top_k != 1) ||
                                     (r->sampling.repetition_penalty != 1.0f);
                    int32_t first_tok = need_samp
                        ? model.sample_from_last_logits({r->sampling}, {r->prompt_ids})[0]
                        : pf_out.greedy_tokens[0];
                    r->generated_ids.push_back(first_tok);
                    total_generated_tokens.fetch_add(1, std::memory_order_relaxed);

                    bool hit_eos = (!r->ignore_eos && is_eos(first_tok));
                    bool hit_len = (r->max_tokens <= 1) || (r->cur_pos >= max_seq_len);
                    if (hit_eos || hit_len) {
                        std::string reason = hit_eos ? "stop" : "length";
                        r->push_token(hit_eos ? -1 : first_tok, true, reason);
                        release_req(pf_idx, reason);
                    } else {
                        r->push_token(first_tok, false);
                    }
                }
            }
        }
    }

    std::string build_metrics_prometheus() const {
        auto pc = model.prefix_cache_stats();
        uint64_t ttft_c = total_ttft_cnt.load(std::memory_order_relaxed);
        double avg_ttft_ms = ttft_c ? (static_cast<double>(total_ttft_us.load(std::memory_order_relaxed)) / (1000.0 * ttft_c)) : 0.0;
        uint64_t tpot_c = total_tpot_cnt.load(std::memory_order_relaxed);
        double avg_tpot_ms = tpot_c ? (static_cast<double>(total_tpot_us.load(std::memory_order_relaxed)) / (1000.0 * tpot_c)) : 0.0;

        std::ostringstream oss;
        oss << "# TYPE d2s_requests_total counter\n"
            << "d2s_requests_total " << total_requests.load(std::memory_order_relaxed) << "\n"
            << "# TYPE d2s_requests_completed_total counter\n"
            << "d2s_requests_completed_total " << completed_requests.load(std::memory_order_relaxed) << "\n"
            << "# TYPE d2s_active_slots gauge\n"
            << "d2s_active_slots " << active_slots_gauge.load(std::memory_order_relaxed) << "\n"
            << "# TYPE d2s_pending_requests gauge\n"
            << "d2s_pending_requests " << pending_gauge.load(std::memory_order_relaxed) << "\n"
            << "# TYPE d2s_prompt_tokens_total counter\n"
            << "d2s_prompt_tokens_total " << total_prompt_tokens.load(std::memory_order_relaxed) << "\n"
            << "# TYPE d2s_generated_tokens_total counter\n"
            << "d2s_generated_tokens_total " << total_generated_tokens.load(std::memory_order_relaxed) << "\n"
            << "# TYPE d2s_ttft_ms_avg gauge\n"
            << "d2s_ttft_ms_avg " << avg_ttft_ms << "\n"
            << "# TYPE d2s_tpot_ms_avg gauge\n"
            << "d2s_tpot_ms_avg " << avg_tpot_ms << "\n"
            << "# TYPE d2s_prefix_cache_hits_total counter\n"
            << "d2s_prefix_cache_hits_total " << pc.hits << "\n"
            << "# TYPE d2s_prefix_cache_misses_total counter\n"
            << "d2s_prefix_cache_misses_total " << pc.misses << "\n"
            << "# TYPE d2s_prefix_cache_saved_tokens_total counter\n"
            << "d2s_prefix_cache_saved_tokens_total " << pc.saved_tokens << "\n"
            << "# TYPE d2s_prefix_cache_used_bytes gauge\n"
            << "d2s_prefix_cache_used_bytes " << pc.used_bytes << "\n"
            << "# TYPE d2s_speculative_accepted_total counter\n"
            << "d2s_speculative_accepted_total " << total_spec_accepted.load(std::memory_order_relaxed) << "\n"
            << "# TYPE d2s_speculative_drafted_total counter\n"
            << "d2s_speculative_drafted_total " << total_spec_drafted.load(std::memory_order_relaxed) << "\n"
            << "# TYPE d2s_nan_guard_events_total counter\n"
            << "d2s_nan_guard_events_total " << model.nan_guard_events() << "\n";
        return oss.str();
    }

    void handle_inference(int fd, const HttpRequest& hreq, bool is_chat) {
        JsonValue body;
        try {
            body = JsonParser::parse(hreq.body);
        } catch (const std::exception& e) {
            send_json_error(fd, 400, "Bad Request", std::string("Invalid JSON: ") + e.what());
            return;
        }
        if (!body.is_object()) {
            send_json_error(fd, 400, "Bad Request", "JSON body must be an object");
            return;
        }

        auto sreq = std::make_shared<ServingRequest>();
        sreq->id = next_req_id.fetch_add(1, std::memory_order_relaxed);
        sreq->completion_id = (is_chat ? "chatcmpl-d2s-" : "cmpl-d2s-") + std::to_string(sreq->id);
        sreq->is_chat = is_chat;
        sreq->arrival_ts = std::chrono::steady_clock::now();
        sreq->stream = body.at("stream").as_bool(false);
        sreq->max_tokens = static_cast<int>(std::clamp<int64_t>(body.at("max_tokens").as_int(1024), 1, 65536));
        sreq->ignore_eos = body.at("ignore_eos").as_bool(false);

        // Sampling params
        sreq->sampling.temperature = static_cast<float>(body.at("temperature").as_double(0.0));
        sreq->sampling.top_p = static_cast<float>(body.at("top_p").as_double(0.95));
        sreq->sampling.top_k = static_cast<int>(body.at("top_k").as_int(0));
        sreq->sampling.repetition_penalty = static_cast<float>(body.at("repetition_penalty").as_double(1.0));
        sreq->sampling.seed = body.contains("seed")
            ? static_cast<uint64_t>(body.at("seed").as_int(42))
            : (42ULL ^ (sreq->id * 0x9e3779b97f4a7c15ULL));

        // Dory 2.0 loop count K (num_loops | loops | K | X-D2-Loops header)
        int req_k = opts.default_loops;
        if (body.contains("num_loops")) req_k = static_cast<int>(body.at("num_loops").as_int(req_k));
        else if (body.contains("loops")) req_k = static_cast<int>(body.at("loops").as_int(req_k));
        else if (body.contains("K")) req_k = static_cast<int>(body.at("K").as_int(req_k));
        else if (auto it = hreq.headers.find("x-d2-loops"); it != hreq.headers.end()) {
            req_k = std::atoi(it->second.c_str());
        }
        sreq->num_loops = std::clamp(req_k, 1, model.config().n_recurrent_loops);

        // Optional Split-K Prefill overrides (prefill_loops, prefill_tail_tokens)
        int pf_k = opts.default_prefill_loops;
        if (body.contains("prefill_loops")) pf_k = static_cast<int>(body.at("prefill_loops").as_int(pf_k));
        sreq->prefill_loops = (pf_k > 0) ? std::clamp(pf_k, 1, sreq->num_loops) : 0;
        int pf_tail = opts.default_prefill_tail_tokens;
        if (body.contains("prefill_tail_tokens")) pf_tail = static_cast<int>(body.at("prefill_tail_tokens").as_int(pf_tail));
        sreq->prefill_tail_tokens = std::max(0, pf_tail);

        // Thinking toggle (enable_thinking | thinking)
        bool thinking = opts.default_thinking;
        if (body.contains("enable_thinking")) thinking = body.at("enable_thinking").as_bool(thinking);
        else if (body.contains("thinking")) {
            const auto& tv = body.at("thinking");
            if (tv.is_bool()) thinking = tv.as_bool(thinking);
            else if (tv.is_string()) thinking = (tv.as_string() == "on" || tv.as_string() == "true");
        }

        // Speculative draft loops override
        if (body.contains("speculative_draft_loops")) {
            sreq->speculative_draft_loops = static_cast<int>(body.at("speculative_draft_loops").as_int(0));
        }

        // LoRA adapter name (lora_adapter | lora | adapter | X-D2-Adapter)
        if (body.contains("lora_adapter")) sreq->adapter_name = body.at("lora_adapter").as_string();
        else if (body.contains("lora")) sreq->adapter_name = body.at("lora").as_string();
        else if (body.contains("adapter")) sreq->adapter_name = body.at("adapter").as_string();
        else if (auto it = hreq.headers.find("x-d2-adapter"); it != hreq.headers.end()) {
            sreq->adapter_name = it->second;
        }
        if (!sreq->adapter_name.empty()) {
            int aid = model.resolve_lora_adapter_id(sreq->adapter_name);
            if (aid <= 0) {
                send_json_error(fd, 400, "Bad Request", "Unknown lora_adapter: " + sreq->adapter_name);
                return;
            }
            sreq->adapter_id = aid;
        }

        // Stop sequences
        if (body.contains("stop")) {
            const auto& st = body.at("stop");
            if (st.is_string() && !st.as_string().empty()) {
                sreq->stop_sequences.push_back(st.as_string());
            } else if (st.is_array()) {
                for (const auto& s : st.as_array()) {
                    if (s.is_string() && !s.as_string().empty()) sreq->stop_sequences.push_back(s.as_string());
                }
            }
        }

        // Tokenize prompt
        if (is_chat) {
            if (!body.contains("messages") || !body.at("messages").is_array() ||
                body.at("messages").as_array().empty()) {
                send_json_error(fd, 400, "Bad Request", "Missing or empty 'messages' array");
                return;
            }
            std::vector<ChatMessage> msgs;
            for (const auto& m : body.at("messages").as_array()) {
                ChatMessage cm;
                cm.role = m.at("role").as_string();
                cm.content = m.at("content").as_string();
                if (m.contains("reasoning_content")) cm.reasoning_content = m.at("reasoning_content").as_string();
                msgs.push_back(std::move(cm));
            }
            ChatTemplateOptions topts;
            topts.enable_thinking = thinking;
            std::string rendered = Tokenizer::apply_chat_template(msgs, topts);
            sreq->prompt_ids = tok.encode(rendered, false);

            // Detect exact system-prompt prefix boundary for Radix Prefix Cache sharing!
            if (msgs.size() >= 2 && msgs[0].role == "system") {
                ChatTemplateOptions sys_opts;
                sys_opts.add_generation_prompt = false;
                sys_opts.enable_thinking = thinking;
                std::string sys_rendered = Tokenizer::apply_chat_template({msgs[0]}, sys_opts);
                auto sys_ids = tok.encode(sys_rendered, false);
                int match = 0;
                int lim = static_cast<int>(std::min(sys_ids.size(), sreq->prompt_ids.size()));
                while (match < lim && sys_ids[match] == sreq->prompt_ids[match]) ++match;
                if (match >= 64 && match < static_cast<int>(sreq->prompt_ids.size())) {
                    sreq->system_boundary = match;
                }
            }
        } else {
            if (!body.contains("prompt") || !body.at("prompt").is_string()) {
                send_json_error(fd, 400, "Bad Request", "Missing string 'prompt'");
                return;
            }
            sreq->prompt_ids = tok.encode(body.at("prompt").as_string(), false);
        }

        if (sreq->prompt_ids.empty()) {
            send_json_error(fd, 400, "Bad Request", "Prompt tokenized to 0 tokens");
            return;
        }
        if (static_cast<int>(sreq->prompt_ids.size()) >= model.options().max_seq_len) {
            send_json_error(fd, 400, "Bad Request",
                            "Prompt length (" + std::to_string(sreq->prompt_ids.size()) +
                            ") exceeds server max_seq_len (" + std::to_string(model.options().max_seq_len) + ")");
            return;
        }

        total_requests.fetch_add(1, std::memory_order_relaxed);
        const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
        const int prompt_tok_cnt = static_cast<int>(sreq->prompt_ids.size());
        const std::string model_label = sreq->adapter_name.empty() ? opts.model_name : sreq->adapter_name;

        submit_request(sreq);

        if (sreq->stream) {
            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n\r\n";
            if (!send_str(fd, hdr)) {
                sreq->cancelled.store(true, std::memory_order_relaxed);
                return;
            }

            // Send initial role chunk for chat completions
            if (is_chat) {
                JsonValue init_chunk = JsonValue::Object{
                    {"id", sreq->completion_id},
                    {"object", "chat.completion.chunk"},
                    {"created", created_ts},
                    {"model", model_label},
                    {"choices", JsonValue::Array{
                        JsonValue::Object{
                            {"index", 0},
                            {"delta", JsonValue::Object{{"role", "assistant"}}},
                            {"finish_reason", nullptr},
                        }
                    }},
                };
                if (!send_str(fd, "data: " + init_chunk.dump() + "\n\n")) {
                    sreq->cancelled.store(true, std::memory_order_relaxed);
                    return;
                }
            }

            std::string pending_utf8;
            std::string full_text;
            std::string finish_reason = "stop";
            bool client_alive = true;
            bool hit_stop_seq = false;

            while (client_alive) {
                std::deque<TokenEvent> local;
                {
                    std::unique_lock<std::mutex> lk(sreq->ch_mu);
                    sreq->ch_cv.wait(lk, [&] { return !sreq->events.empty() || sreq->done; });
                    local.swap(sreq->events);
                }
                bool stream_done = false;
                for (const auto& ev : local) {
                    if (ev.token_id >= 0 && !hit_stop_seq) {
                        std::string piece = tok.decode_token(ev.token_id, /*skip_special_tokens=*/true);
                        pending_utf8 += piece;
                        size_t emit_len = valid_utf8_prefix_len(pending_utf8);
                        if (emit_len > 0) {
                            std::string delta_txt = sanitize_utf8(std::string_view(pending_utf8).substr(0, emit_len));
                            pending_utf8.erase(0, emit_len);
                            full_text += delta_txt;
                            for (const auto& ss : sreq->stop_sequences) {
                                if (full_text.size() >= ss.size() &&
                                    full_text.compare(full_text.size() - ss.size(), ss.size(), ss) == 0) {
                                    hit_stop_seq = true;
                                    sreq->cancelled.store(true, std::memory_order_relaxed);
                                    finish_reason = "stop";
                                    break;
                                }
                            }
                            if (!delta_txt.empty()) {
                                JsonValue chunk = is_chat
                                    ? JsonValue(JsonValue::Object{
                                        {"id", sreq->completion_id},
                                        {"object", "chat.completion.chunk"},
                                        {"created", created_ts},
                                        {"model", model_label},
                                        {"choices", JsonValue::Array{
                                            JsonValue::Object{
                                                {"index", 0},
                                                {"delta", JsonValue::Object{{"content", delta_txt}}},
                                                {"finish_reason", nullptr},
                                            }
                                        }},
                                    })
                                    : JsonValue(JsonValue::Object{
                                        {"id", sreq->completion_id},
                                        {"object", "text_completion"},
                                        {"created", created_ts},
                                        {"model", model_label},
                                        {"choices", JsonValue::Array{
                                            JsonValue::Object{
                                                {"index", 0},
                                                {"text", delta_txt},
                                                {"finish_reason", nullptr},
                                            }
                                        }},
                                    });
                                if (!send_str(fd, "data: " + chunk.dump() + "\n\n")) {
                                    client_alive = false;
                                    sreq->cancelled.store(true, std::memory_order_relaxed);
                                    break;
                                }
                            }
                        }
                    }
                    if (ev.finished) {
                        stream_done = true;
                        if (!hit_stop_seq && !ev.finish_reason.empty()) finish_reason = ev.finish_reason;
                        break;
                    }
                }
                if (stream_done || hit_stop_seq) break;
            }

            if (client_alive) {
                JsonValue final_chunk = is_chat
                    ? JsonValue(JsonValue::Object{
                        {"id", sreq->completion_id},
                        {"object", "chat.completion.chunk"},
                        {"created", created_ts},
                        {"model", model_label},
                        {"choices", JsonValue::Array{
                            JsonValue::Object{
                                {"index", 0},
                                {"delta", JsonValue::Object{}},
                                {"finish_reason", finish_reason},
                            }
                        }},
                    })
                    : JsonValue(JsonValue::Object{
                        {"id", sreq->completion_id},
                        {"object", "text_completion"},
                        {"created", created_ts},
                        {"model", model_label},
                        {"choices", JsonValue::Array{
                            JsonValue::Object{
                                {"index", 0},
                                {"text", ""},
                                {"finish_reason", finish_reason},
                            }
                        }},
                    });
                (void)send_str(fd, "data: " + final_chunk.dump() + "\n\n");
                (void)send_str(fd, "data: [DONE]\n\n");
            }
            return;
        }

        // Non-streaming: collect all tokens until done
        std::vector<int32_t> out_ids;
        std::string finish_reason = "stop";
        while (true) {
            std::deque<TokenEvent> local;
            {
                std::unique_lock<std::mutex> lk(sreq->ch_mu);
                sreq->ch_cv.wait(lk, [&] { return !sreq->events.empty() || sreq->done; });
                local.swap(sreq->events);
            }
            bool done = false;
            for (const auto& ev : local) {
                if (ev.token_id >= 0) out_ids.push_back(ev.token_id);
                if (ev.finished) {
                    done = true;
                    if (!ev.finish_reason.empty()) finish_reason = ev.finish_reason;
                    break;
                }
            }
            if (done) break;
        }

        std::string content = sanitize_utf8(tok.decode(out_ids, /*skip_special_tokens=*/true));
        for (const auto& ss : sreq->stop_sequences) {
            size_t pos = content.find(ss);
            if (pos != std::string::npos) {
                content.resize(pos);
                finish_reason = "stop";
            }
        }
        int comp_tok_cnt = static_cast<int>(out_ids.size());

        JsonValue resp;
        if (is_chat) {
            resp = JsonValue::Object{
                {"id", sreq->completion_id},
                {"object", "chat.completion"},
                {"created", created_ts},
                {"model", model_label},
                {"choices", JsonValue::Array{
                    JsonValue::Object{
                        {"index", 0},
                        {"message", JsonValue::Object{
                            {"role", "assistant"},
                            {"content", content},
                        }},
                        {"finish_reason", finish_reason},
                    }
                }},
                {"usage", JsonValue::Object{
                    {"prompt_tokens", prompt_tok_cnt},
                    {"completion_tokens", comp_tok_cnt},
                    {"total_tokens", prompt_tok_cnt + comp_tok_cnt},
                    {"cached_tokens", sreq->cached_prefix_tokens},
                }},
                {"d2s_meta", JsonValue::Object{
                    {"num_loops", sreq->num_loops},
                    {"cached_prefix_tokens", sreq->cached_prefix_tokens},
                }},
            };
        } else {
            resp = JsonValue::Object{
                {"id", sreq->completion_id},
                {"object", "text_completion"},
                {"created", created_ts},
                {"model", model_label},
                {"choices", JsonValue::Array{
                    JsonValue::Object{
                        {"index", 0},
                        {"text", content},
                        {"finish_reason", finish_reason},
                    }
                }},
                {"usage", JsonValue::Object{
                    {"prompt_tokens", prompt_tok_cnt},
                    {"completion_tokens", comp_tok_cnt},
                    {"total_tokens", prompt_tok_cnt + comp_tok_cnt},
                    {"cached_tokens", sreq->cached_prefix_tokens},
                }},
            };
        }
        send_http_response(fd, 200, "OK", "application/json", resp.dump());
    }

    void handle_connection(int client_fd) {
        int one = 1;
        (void)::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        struct timeval tv{};
        tv.tv_sec = 30;
        tv.tv_usec = 0;
        (void)::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        HttpRequest hreq;
        if (read_http_request(client_fd, hreq)) {
            if (hreq.headers.contains("origin")) {
                send_http_response(client_fd, 403, "Forbidden", "text/plain", "Use a local API client.");
            } else if (hreq.method == "OPTIONS") {
                send_http_response(client_fd, 204, "No Content", "text/plain", "");
            } else if (hreq.method == "GET" &&
                       (hreq.path == "/health" || hreq.path == "/health/live" || hreq.path == "/health/ready")) {
                JsonValue j = JsonValue::Object{
                    {"status", "ok"},
                    {"model", opts.model_name},
                    {"active_slots", static_cast<int64_t>(active_slots_gauge.load(std::memory_order_relaxed))},
                    {"max_seqs", model.options().max_seqs},
                    {"max_seq_len", model.options().max_seq_len},
                    {"nan_guard_events", static_cast<int64_t>(model.nan_guard_events())},
                };
                send_http_response(client_fd, 200, "OK", "application/json", j.dump());
            } else if (hreq.method == "GET" && hreq.path == "/v1/models") {
                JsonValue::Array arr;
                arr.push_back(JsonValue::Object{
                    {"id", opts.model_name},
                    {"object", "model"},
                    {"owned_by", "d2s-strix-halo"},
                });
                for (const auto& name : model.list_lora_adapters()) {
                    arr.push_back(JsonValue::Object{
                        {"id", name},
                        {"object", "model"},
                        {"owned_by", "d2s-lora"},
                    });
                }
                JsonValue j = JsonValue::Object{
                    {"object", "list"},
                    {"data", std::move(arr)},
                };
                send_http_response(client_fd, 200, "OK", "application/json", j.dump());
            } else if (hreq.method == "GET" && hreq.path == "/admin/v1/adapters") {
                JsonValue::Array arr;
                for (const auto& name : model.list_lora_adapters()) {
                    arr.push_back(JsonValue::Object{
                        {"name", name},
                        {"id", model.resolve_lora_adapter_id(name)},
                    });
                }
                JsonValue j = JsonValue::Object{{"adapters", std::move(arr)}};
                send_http_response(client_fd, 200, "OK", "application/json", j.dump());
            } else if (hreq.method == "GET" && hreq.path == "/metrics") {
                if (hreq.query.find("format=json") != std::string::npos) {
                    auto pc = model.prefix_cache_stats();
                    JsonValue j = JsonValue::Object{
                        {"requests_total", static_cast<int64_t>(total_requests.load(std::memory_order_relaxed))},
                        {"completed_requests", static_cast<int64_t>(completed_requests.load(std::memory_order_relaxed))},
                        {"active_slots", static_cast<int64_t>(active_slots_gauge.load(std::memory_order_relaxed))},
                        {"pending_requests", static_cast<int64_t>(pending_gauge.load(std::memory_order_relaxed))},
                        {"prompt_tokens_total", static_cast<int64_t>(total_prompt_tokens.load(std::memory_order_relaxed))},
                        {"generated_tokens_total", static_cast<int64_t>(total_generated_tokens.load(std::memory_order_relaxed))},
                        {"prefix_cache_hits", static_cast<int64_t>(pc.hits)},
                        {"prefix_cache_misses", static_cast<int64_t>(pc.misses)},
                        {"prefix_cache_saved_tokens", static_cast<int64_t>(pc.saved_tokens)},
                        {"nan_guard_events", static_cast<int64_t>(model.nan_guard_events())},
                    };
                    send_http_response(client_fd, 200, "OK", "application/json", j.dump());
                } else {
                    send_http_response(client_fd, 200, "OK", "text/plain; version=0.0.4", build_metrics_prometheus());
                }
            } else if (hreq.method == "POST" && hreq.path == "/v1/chat/completions") {
                handle_inference(client_fd, hreq, /*is_chat=*/true);
            } else if (hreq.method == "POST" && hreq.path == "/v1/completions") {
                handle_inference(client_fd, hreq, /*is_chat=*/false);
            } else {
                send_json_error(client_fd, 404, "Not Found", "Unknown endpoint: " + hreq.method + " " + hreq.path);
            }
        }
        ::close(client_fd);
    }
};

Dory2HttpServer::Dory2HttpServer(Dory2ModelHip& model, const Tokenizer& tokenizer, const ServeOptions& opts)
    : impl_(std::make_unique<Impl>(model, tokenizer, opts)) {}

Dory2HttpServer::~Dory2HttpServer() {
    stop();
}

void Dory2HttpServer::stop() {
    if (!impl_) return;
    bool was_running = impl_->running.exchange(false);
    if (impl_->listen_fd >= 0) {
        ::shutdown(impl_->listen_fd, SHUT_RDWR);
        ::close(impl_->listen_fd);
        impl_->listen_fd = -1;
    }
    impl_->q_cv.notify_all();
    if (was_running && impl_->engine_thread.joinable()) {
        impl_->engine_thread.join();
    }
}

void Dory2HttpServer::run() {
    ::signal(SIGPIPE, SIG_IGN);

    impl_->listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (impl_->listen_fd < 0) {
        throw std::runtime_error("socket() failed");
    }
    int yes = 1;
    (void)::setsockopt(impl_->listen_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(impl_->opts.port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    if (::bind(impl_->listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        int e = errno;
        ::close(impl_->listen_fd);
        impl_->listen_fd = -1;
        throw std::runtime_error("bind() failed on " + impl_->opts.host + ":" +
                                 std::to_string(impl_->opts.port) + ": " + std::strerror(e));
    }
    if (::listen(impl_->listen_fd, 128) < 0) {
        ::close(impl_->listen_fd);
        impl_->listen_fd = -1;
        throw std::runtime_error("listen() failed");
    }

    impl_->running.store(true);
    impl_->engine_thread = std::thread([this]() { impl_->engine_loop(); });

    std::printf("[d2s-server] Listening on http://%s:%d | model=%s max_seqs=%d max_seq_len=%d w=%s kv=%s w4a4=%s prefix_cache=%s loop_draft=%s prompt_lookup=%s\n",
                impl_->opts.host.c_str(), impl_->opts.port, impl_->opts.model_name.c_str(),
                impl_->model.options().max_seqs, impl_->model.options().max_seq_len,
                weight_quant_name(impl_->model.options().weight_quant),
                kv_quant_name(impl_->model.options().kv_quant),
                w4a4_prefill_name(impl_->model.options().w4a4_prefill),
                impl_->opts.enable_prefix_cache ? "on" : "off",
                impl_->opts.enable_loop_draft ? "on" : "off",
                impl_->opts.enable_prompt_lookup ? "on" : "off");
    std::fflush(stdout);

    while (impl_->running.load(std::memory_order_relaxed)) {
        struct pollfd pfd{};
        pfd.fd = impl_->listen_fd;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, 200);
        if (pr <= 0) continue;
        if (!(pfd.revents & POLLIN)) continue;

        sockaddr_in peer{};
        socklen_t plen = sizeof(peer);
        int cfd = ::accept(impl_->listen_fd, reinterpret_cast<sockaddr*>(&peer), &plen);
        if (cfd < 0) continue;

        std::thread([this, cfd]() {
            impl_->handle_connection(cfd);
        }).detach();
    }

    stop();
}

} // namespace d2s

#endif // D2S_USE_HIP
