#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#if D2S_USE_HIP

#include "d2s/model_hip.hpp"
#include "d2s/tokenizer.hpp"

namespace d2s {

struct ServeOptions {
    inline static const std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_name = "NVIDIA-Nemotron-Labs-Dory2.0-4B";
    int default_loops = 2;
    int default_prefill_loops = 0;        // 0 = same as num_loops; >0 = Split-K Prefill default
    int default_prefill_tail_tokens = 256;// Tail tokens run at full target K when Split-K active
    bool default_thinking = false;
    int prefill_chunk = 2048;      // Chunk size when interleaving with active decode
    int idle_prefill_chunk = 4096; // Chunk size when no active decode streams
    bool enable_prefix_cache = true;
    bool enable_loop_draft = false;
    bool enable_prompt_lookup = false;
    int draft_k = 1;
    int draft_len = 4;
};

// Pure C++20 POSIX-socket OpenAI-compatible HTTP/1.1 + SSE server with dynamic K=1..4
// Continuous Batching, Chunked Prefill, Radix Prefix Cache, and Self-Speculative Decoding.
class Dory2HttpServer {
public:
    Dory2HttpServer(Dory2ModelHip& model, const Tokenizer& tokenizer, const ServeOptions& opts);
    ~Dory2HttpServer();

    Dory2HttpServer(const Dory2HttpServer&) = delete;
    Dory2HttpServer& operator=(const Dory2HttpServer&) = delete;

    // Blocks until stop() is called (e.g. via SIGINT/SIGTERM).
    void run();
    void stop();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace d2s

#endif // D2S_USE_HIP
