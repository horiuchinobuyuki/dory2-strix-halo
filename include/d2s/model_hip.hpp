#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "d2s/config.hpp"

#if D2S_USE_HIP
#include "d2s/hip_runtime.hpp"
#include "d2s/kernels_hip.hpp"

namespace d2s {

struct BatchSeqInput {
    int slot = 0;                 // Sequence cache slot in [0, max_seqs)
    int start_pos = 0;            // Starting position in sequence (0 = fresh prefill, >0 = continuation/decode)
    int num_loops = 4;            // Dynamic per-request K in [1..max_loops]
    std::vector<int32_t> tokens;  // Tokens to run in this step
    int adapter_id = 0;           // 0 = base model, >0 = Multi-LoRA adapter slot ID
};

struct StepProfile {
    double embed_norm_ms = 0.0;
    double linear_gemm_ms = 0.0;
    double gdp_conv_ms = 0.0;
    double gdp_core_ms = 0.0;
    double gdp_norm_ms = 0.0;
    double attn_kv_ms = 0.0;
    double attn_core_ms = 0.0;
    double loop_seam_ms = 0.0;
    double lm_head_ms = 0.0;
    double total_ms = 0.0;
};

struct ForwardOutput {
    // Logits for the LAST token of each sequence in the batch: [num_seqs, vocab_size]
    std::vector<float> last_logits;
    // GPU-computed greedy token IDs per sequence (always populated)
    std::vector<int32_t> greedy_tokens;
    // Optional diagnostic norms (populated when capture_diagnostics = true)
    std::vector<float> stage_l2_norms;
    // Optional HIP-event breakdown (populated when profile != nullptr)
    StepProfile profile;
};

enum class WeightQuantMode {
    BF16,
    Q8_0,
    Q5H,    // Hadamard-128 rotated Q5_0 (4-bit nibble + 1-bit high-plane + FP16 scale = 5.25 bpp) on all linear layers
    Q5H_HQ, // Q5H on bulk layers + Q8_0 on sensitive/small layers (lm_head, state_proj, cond_down/up)
};

enum class KvQuantMode {
    BF16,
    Q8,
    Q4H,
};

enum class W4A4PrefillMode {
    Off,   // INT8 WMMA Prefill (50.7 TOPS)
    Nvfp4, // Official NVFP4-allocated MLP layers (up 17/23 + down 21/23) on iu4 (~92 TOPS), rest INT8
    Mlp,   // All MLP up/down layers (46/46) on iu4, rest INT8
    Bulk,  // All large input/MLP projections (up/down + in_proj + qkv) on iu4, keep sensitive out_proj/o_proj on INT8
    All,   // All large K>=3072 layers (MLP + in_proj + qkv + out + o) on iu4
};

inline const char* w4a4_prefill_name(W4A4PrefillMode m) {
    if (m == W4A4PrefillMode::Nvfp4) return "nvfp4";
    if (m == W4A4PrefillMode::Mlp) return "mlp";
    if (m == W4A4PrefillMode::Bulk) return "bulk";
    if (m == W4A4PrefillMode::All) return "all";
    return "off";
}

inline W4A4PrefillMode parse_w4a4_prefill(const std::string& s) {
    if (s == "off" || s == "none" || s == "0") return W4A4PrefillMode::Off;
    if (s == "nvfp4" || s == "alloc" || s == "official") return W4A4PrefillMode::Nvfp4;
    if (s == "mlp") return W4A4PrefillMode::Mlp;
    if (s == "bulk") return W4A4PrefillMode::Bulk;
    if (s == "all") return W4A4PrefillMode::All;
    throw std::runtime_error("Unknown --w4a4-prefill: " + s + " (expected off|nvfp4|mlp|bulk|all)");
}

inline const char* weight_quant_name(WeightQuantMode m) {
    if (m == WeightQuantMode::Q8_0) return "q8";
    if (m == WeightQuantMode::Q5H) return "q5h";
    if (m == WeightQuantMode::Q5H_HQ) return "q5h_hq";
    return "bf16";
}

inline const char* kv_quant_name(KvQuantMode m) {
    if (m == KvQuantMode::Q4H) return "q4h";
    return (m == KvQuantMode::Q8) ? "q8" : "bf16";
}

inline WeightQuantMode parse_weight_quant(const std::string& s) {
    if (s == "q8" || s == "q8_0" || s == "int8") return WeightQuantMode::Q8_0;
    if (s == "q5h" || s == "q5" || s == "q5_0") return WeightQuantMode::Q5H;
    if (s == "q5h_hq" || s == "q5_hq" || s == "q5h-hq") return WeightQuantMode::Q5H_HQ;
    if (s == "bf16" || s == "fp16") return WeightQuantMode::BF16;
    throw std::runtime_error("Unknown --weight-quant: " + s + " (expected bf16|q8|q5h|q5h_hq)");
}

inline KvQuantMode parse_kv_quant(const std::string& s) {
    if (s == "q4h" || s == "q4" || s == "int4") return KvQuantMode::Q4H;
    if (s == "q8" || s == "q8_0" || s == "int8") return KvQuantMode::Q8;
    if (s == "bf16" || s == "fp16") return KvQuantMode::BF16;
    throw std::runtime_error("Unknown --kv-quant: " + s + " (expected bf16|q8|q4h)");
}

struct Dory2HipOptions {
    int max_seqs = 4;
    int max_seq_len = 4096;
    int max_batch_tokens = 4096;
    RecurrentKvCacheMode kv_mode = RecurrentKvCacheMode::LastLoop;
    WeightQuantMode weight_quant = WeightQuantMode::BF16;
    KvQuantMode kv_quant = KvQuantMode::BF16;
    bool enable_hip_graph = true;
    bool enable_int8_prefill = true;
    W4A4PrefillMode w4a4_prefill = W4A4PrefillMode::Off;
    int w4a4_min_m = 256;
    float w4a4_clip = 0.0f;
    bool w4a4_cache = true;        // Pre-build W4A4 packed int4 weights in VRAM on load (~1.3 GiB for bulk)
    bool w8_cache = true;          // Pre-build INT8 Prefill weights in VRAM on load (~2.9 GiB, eliminates 1TB re-dequant @ 256K)
    size_t prefix_cache_mb = 2048; // GPU VRAM budget for Radix Prefix Cache (MiB)
    int kv_top_blocks = 0;         // Opt-in NoPE Exact-Bound Block-Sparse Q4H Decode (0=dense exact, e.g. 64 => 82 blks)
};

struct PrefillOptions {
    int prefill_k = 0;              // 0 => same as target_k; else K used for prefix/prefill (1..target_k)
    int tail_tokens = 0;            // if prefill_k < target_k && tail_tokens > 0: run last tail_tokens at target_k
    bool use_prefix_cache = false;  // enable Radix Prefix Cache lookup + snapshot
    int prefix_cache_boundary = 0;  // optional explicit checkpoint token boundary (e.g. end of system prompt)
    int chunk_size = 4096;          // chunked prefill size (0 => opts.max_batch_tokens)
    bool capture_diagnostics = false;
    bool profile_step = false;
};

struct PrefillResult {
    ForwardOutput output;
    int cached_prefix_tokens = 0;
    int prefix_cheap_tokens = 0;
    int tail_full_tokens = 0;
    double cache_restore_ms = 0.0;
    double cache_save_ms = 0.0;
};

struct PrefixCacheStats {
    size_t num_nodes = 0;
    size_t used_bytes = 0;
    size_t max_bytes = 0;
    size_t hits = 0;
    size_t misses = 0;
    size_t saved_tokens = 0;
};

struct SpeculativeStepResult {
    std::vector<int32_t> emitted_tokens; // 1 .. draft_len+1 accepted/corrected tokens
    int accepted_draft = 0;              // 0 .. draft_len matched draft tokens
    int drafted = 0;                     // actual draft steps attempted
};

struct EvalPplResult {
    int num_tokens = 0;
    int eval_tokens = 0;
    double mean_nll = 0.0;
    double ppl = 0.0;
    double prefill_ms = 0.0;
    // Sampled positions (up to 64 evenly spaced) FP32 logits for exact BF16 comparison
    std::vector<int32_t> sampled_positions;
    std::vector<float> sampled_logits; // [sampled_positions.size(), vocab_size]
};

struct SamplingParams {
    float temperature = 0.0f;         // <= 0.0f => greedy argmax
    int top_k = 0;                    // <= 0 => disabled
    float top_p = 1.0f;               // >= 1.0f => disabled
    float repetition_penalty = 1.0f;  // 1.0f => disabled
    uint64_t seed = 42;               // Deterministic per-step seed
};

// Pure C++20 / HIP (gfx1151) BF16 Dory 2.0-4B Inference Engine (Phase 2/3 BF16 core).
// Supports:
//  - Safetensors mmap direct upload to VRAM (BF16)
//  - Precomputed 14-row Loop Conditioning & Loop Seam tables (FP32)
//  - Dynamic per-request K=1..4 mixed batches
//  - Both per_loop and last_loop (+ stash) NoPE Full Attention KV cache
//  - Wave32 1-pass Householder m=3 Gated DeltaProduct (FP32 state)
//  - 2-stage HIP Graph capture (warmup -> capture -> hipGraphLaunch) for decode
class Dory2ModelHip {
public:
    Dory2ModelHip() = default;
    ~Dory2ModelHip();

    Dory2ModelHip(const Dory2ModelHip&) = delete;
    Dory2ModelHip& operator=(const Dory2ModelHip&) = delete;

    void load(const std::string& model_dir, const Dory2HipOptions& opts = {});
    void reset_slot(int slot);

    // Run a single prefill/decode/mixed batch step and return last-token FP32 logits per sequence.
    // Set compute_logits = false to skip lm_head + D2H logits copy on intermediate prefill chunks.
    ForwardOutput forward(const std::vector<BatchSeqInput>& batch,
                          bool capture_diagnostics = false,
                          bool profile_step = false,
                          bool compute_logits = true);

    // Unified single-sequence Prefill supporting:
    //  1) Radix Prefix Cache (GPU KV + GDP exact state restore/snapshot)
    //  2) Asymmetric Prefill/Decode K (prefill_k < target_k)
    //  3) Split-K Prefill (prefix at prefill_k, last tail_tokens at target_k)
    PrefillResult prefill_prompt(int slot, const std::vector<int32_t>& prompt_ids,
                                 int target_k, const PrefillOptions& p_opts = {});

    // Copy recurrent loop state (GDP conv+ssm, plus per_loop KV if kv_mode==PerLoop)
    // from src_loop into [dst_loop_begin .. dst_loop_end) for slot at current position `cur_pos`.
    void copy_loop_states(int slot, int cur_pos, int src_loop, int dst_loop_begin, int dst_loop_end);

    void clear_prefix_cache();
    PrefixCacheStats prefix_cache_stats() const;

    // Fine-grained Radix Prefix Cache helpers for Continuous Batching Chunked Prefill:
    //  - try_restore_prefix: restores longest cached prefix < prompt_ids.size() into `slot`, returning cached token count.
    //  - save_prefix_checkpoint: snapshots [0..end_pos) (or delta from existing cached ancestor) into the Radix tree.
    int try_restore_prefix(int slot, const std::vector<int32_t>& prompt_ids, int eff_k, int max_pos);
    void save_prefix_checkpoint(int slot, const std::vector<int32_t>& prompt_ids, int end_pos, int eff_k);

    // Fast decode/prefill path returning ONLY GPU-computed greedy token IDs (zero 512 KiB D2H logits copy;
    // uses 2-stage HIP Graph capture automatically when decoding 1 token/seq!).
    std::vector<int32_t> forward_greedy(const std::vector<BatchSeqInput>& batch);

    // GPU-resident stochastic/greedy sampling (Temperature + Top-k + Top-p + Repetition Penalty + NaN/Inf guard).
    // Reuses the 2-stage HIP Graph automatically for pure decode batches (1 token/seq) with zero logits D2H!
    std::vector<int32_t> forward_sample(const std::vector<BatchSeqInput>& batch,
                                        const std::vector<SamplingParams>& params,
                                        const std::vector<std::vector<int32_t>>& recent_histories = {});

    // Sample directly on GPU from d_logits_ produced by the most recent forward()/prefill_prompt() call
    // (zero logits D2H!).
    std::vector<int32_t> sample_from_last_logits(const std::vector<SamplingParams>& params,
                                                 const std::vector<std::vector<int32_t>>& recent_histories = {});

    // Total number of non-finite (NaN/Inf) logit rows intercepted & sanitized by the NaN/Inf guard.
    uint64_t nan_guard_events() const { return nan_guard_events_; }

    // Multi-LoRA adapter management (slot ID 0 = base model, 1..S = loaded adapters)
    int load_lora_adapter(const std::string& name, const std::string& path,
                          int default_rank = 16, float default_alpha = 32.0f);
    int load_synthetic_lora_adapter(const std::string& name, int rank = 16,
                                    float alpha = 32.0f, uint64_t seed = 1337,
                                    float init_std = 0.015f);
    bool verify_multi_lora_kernel_parity() const;

    int resolve_lora_adapter_id(const std::string& name) const {
        auto it = lora_name_to_id_.find(name);
        return (it == lora_name_to_id_.end()) ? 0 : it->second;
    }
    std::vector<std::string> list_lora_adapters() const {
        std::vector<std::string> out;
        out.reserve(lora_name_to_id_.size());
        for (const auto& [k, _] : lora_name_to_id_) out.push_back(k);
        return out;
    }

    // Parallel verification of M = draft_len + 1 tokens for a single sequence at target_K,
    // returning all M greedy next-token predictions (uses 2-stage HIP Graph + saves GDP step checkpoints).
    std::vector<int32_t> forward_verify_greedy(int slot, int start_pos, int target_K,
                                               const std::vector<int32_t>& tokens,
                                               bool save_verify_steps = true);

    // Self-Speculative Decoding (loop_draft): drafts `draft_len` tokens at `draft_k` (default K=1),
    // verifies all `draft_len + 1` tokens in one parallel pass at `target_K` (K=2..4),
    // and rolls back GDP conv+SSM states exactly to the last accepted token.
    SpeculativeStepResult speculative_step_greedy(int slot, int cur_pos, int target_K,
                                                  int32_t cur_tok, int draft_k = 1,
                                                  int draft_len = 4);

    // Zero-draft-cost speculative verification of externally proposed draft tokens (e.g. Prompt-Lookup).
    // Works for all target_K = 1..4 with O(1) GDP rollback.
    SpeculativeStepResult speculative_verify_draft_greedy(int slot, int cur_pos, int target_K,
                                                          int32_t cur_tok,
                                                          const std::vector<int32_t>& draft_tokens);

    // Teacher-forcing Perplexity + sampled FP32 logits evaluation (for exact quantization fidelity eval)
    EvalPplResult eval_ppl(int slot, const std::vector<int32_t>& token_ids,
                           int num_loops, int eval_start = 1, int chunk_size = 4096,
                           int max_sampled_positions = 32);

    // Convenience: greedy argmax over logits for sequence index i
    int32_t argmax_token(const ForwardOutput& out, int seq_idx) const;

    const Dory2Config& config() const { return cfg_; }
    const Dory2HipOptions& options() const { return opts_; }

private:
    struct DecodeGraphEntry {
        int stage = 0; // 0 = need warmup, 1 = need capture, 2 = ready
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
    };

    struct RadixNode {
        std::vector<int32_t> tokens; // exact token IDs for [start_pos, end_pos)
        int start_pos = 0;
        int end_pos = 0;
        int eff_k = 0;               // K used when this node's KV/GDP states were produced
        uint64_t last_used = 0;
        size_t vram_bytes = 0;
        RadixNode* parent = nullptr;

        // Delta Attention KV for [start_pos, end_pos) across all num_attn_cache_layers_
        std::vector<DeviceBuffer> kv_k;
        std::vector<DeviceBuffer> kv_v;
        std::vector<DeviceBuffer> sc_k; // only when kv_quant == Q8
        std::vector<DeviceBuffer> sc_v;

        // Active GDP recurrent state at end_pos for eff_k only (saves 39-59% vs storing all K=4 loops!)
        std::vector<int> gdp_layer_indices;
        std::vector<DeviceBuffer> gdp_conv;
        std::vector<DeviceBuffer> gdp_ssm;

        std::unordered_map<uint64_t, std::unique_ptr<RadixNode>> children;
    };

    static uint64_t hash_token_span(const int32_t* data, size_t len, int eff_k);
    RadixNode* radix_find_longest(const std::vector<int32_t>& prompt_ids, int eff_k, int max_pos) const;
    void radix_restore(int slot, RadixNode* node);
    RadixNode* radix_insert(int slot, RadixNode* parent, const std::vector<int32_t>& prompt_ids,
                            int start_pos, int end_pos, int eff_k);
    void radix_evict_if_needed(size_t incoming_bytes, const RadixNode* protect);

    struct LinearWeight {
        DeviceBuffer bf16;       // populated when BF16
        DeviceBuffer q8_data;    // int8_t   [N, K]     when Q8_0
        DeviceBuffer q8_scales;  // float    [N, K/64]  when Q8_0
        DeviceBuffer q5h_lo;     // uint8_t  [N, K/2]   when Q5H
        DeviceBuffer q5h_hi;     // uint32_t [N, K/32]  when Q5H
        DeviceBuffer q5h_scales; // uint16_t [N, K/64]  (FP16) when Q5H
        DeviceBuffer w4_data;    // uint8_t  [N, K/2]   optional cached W4A4 prefill weights
        DeviceBuffer w4_scales;  // float    [N]        optional cached W4A4 prefill row scales
        DeviceBuffer w8_data;    // int8_t   [N, K]     optional cached INT8 prefill weights
        DeviceBuffer w8_scales;  // float    [N]        optional cached INT8 prefill row scales
        bool allow_w4a4 = false; // Eligible for gfx1151 iu4 WMMA Prefill

        // Optional ReLU^2 sparse column-major [K, N] weights for mlp.down_proj (M=1..32)
        DeviceBuffer bf16_col;      // hip_bfloat16 [K, N]    when BF16
        DeviceBuffer q8_col_data;   // int8_t       [K, N]    when Q8_0
        DeviceBuffer q8_col_scales; // uint16_t     [K, N/64] (FP16) when Q8_0
        DeviceBuffer q5_col_lo;     // uint8_t      [K, N/2]  when Q5H
        DeviceBuffer q5_col_hi;     // uint32_t     [K, N/32] when Q5H
        DeviceBuffer q5_col_scales; // uint16_t     [K, N/64] (FP16) when Q5H
        bool has_sparse_col() const {
            return q5_col_lo.ptr != nullptr || q8_col_data.ptr != nullptr || bf16_col.ptr != nullptr;
        }

        // Multi-LoRA per-projection pointer tables indexed by adapter_id (0 = base nullptr, 1..S = adapters)
        bool lora_has_any = false;
        std::vector<const hip_bfloat16*> h_lora_a_ptrs;
        std::vector<const hip_bfloat16*> h_lora_bt_ptrs;
        DeviceBuffer d_lora_a_ptrs;
        DeviceBuffer d_lora_bt_ptrs;

        bool is_q8() const { return q8_data.ptr != nullptr; }
        bool is_q5h() const { return q5h_lo.ptr != nullptr; }
    };

    struct LayerWeights {
        LayerType type = LayerType::MLP;
        DeviceBuffer norm_w; // [H]

        // GDP (linear_attention)
        LinearWeight in_proj_w;   // fused [z(3072), v(9216), k(1536), q(512), b(288), a(96)] = [14720, H]
        DeviceBuffer conv1d_w;    // [11264, 4]
        DeviceBuffer A_log;       // [96]
        DeviceBuffer dt_bias;     // [96]
        DeviceBuffer gdp_norm_w;  // [3072]
        LinearWeight out_proj_w;  // [3072, 3072]

        // Full Attention
        LinearWeight qkv_proj_w;  // fused [q(3072), k(1024), v(1024)] = [5120, H]
        LinearWeight o_proj_w;    // [3072, 3072]

        // MLP
        LinearWeight up_proj_w;   // [14336, 3072]
        LinearWeight down_proj_w; // [3072, 14336]

        // Loop Conditioning (layers >= n_input_layers)
        bool has_loop_cond = false;
        DeviceBuffer cond_table;     // FP32 [14, 3*H + R] = [scale, shift, gate, adapter_gate]
        LinearWeight cond_down_w;    // [R, H]
        LinearWeight cond_up_w;      // [H, R]
    };

    void run_linear(const hip_bfloat16* x, const LinearWeight& w, hip_bfloat16* y,
                    int M, int N, int K, float alpha = 1.0f, float beta = 0.0f,
                    const hip_bfloat16* bias = nullptr);
    void run_linear_to_f32(const hip_bfloat16* x, const LinearWeight& w, float* y_f32,
                           int M, int N, int K);

    void run_layer(int layer_idx, int loop, int T, int num_seqs, int max_q_len,
                   hip_bfloat16* hidden, const int32_t* d_rows, const int32_t* d_loop_counts,
                   const std::vector<int32_t>* h_seq_starts = nullptr,
                   const std::vector<int32_t>* h_state_slots = nullptr,
                   const std::vector<uint8_t>* h_has_init = nullptr,
                   StepProfile* prof = nullptr,
                   bool save_verify_steps = false,
                   bool prenorm_done = false,
                   const hip_bfloat16* next_norm_w = nullptr,
                   const float* next_cond_table = nullptr,
                   hip_bfloat16* next_normed_out = nullptr);
    void run_graph_body(int T, int num_seqs, int max_q_len, int max_K, bool save_verify_steps,
                        const std::array<int, 4>* active_per_loop = nullptr);
    void run_decode_batch_to_logits(const std::vector<BatchSeqInput>& batch);
    void check_nan_flags(const std::vector<int32_t>& h_nan_flags, const char* context);
    void ensure_speculative_buffers();
    void snapshot_gdp_for_k(int slot, int k);
    void restore_gdp_for_k(int slot, int k);
    void rollback_gdp_verify_step(int slot, int k, int accepted_step);
    void destroy_decode_graphs();
    void allocate_caches_and_scratch();
    int gdp_cache_index(int layer_idx, int loop) const;
    int attn_cache_index(int layer_idx, int loop) const;
    bool is_loop_shared_attn(int layer_idx) const;

    Dory2Config cfg_;
    Dory2HipOptions opts_;
    hipStream_t stream_ = nullptr;
    HipBlasDispatch blas_;
    std::unordered_map<uint64_t, DecodeGraphEntry> decode_graphs_;

    // Global weights
    DeviceBuffer embed_w_;           // [vocab, H] (always BF16: only 1 row/tok read)
    DeviceBuffer norm_f_w_;          // [H]
    LinearWeight lm_head_w_;         // [vocab, H]
    DeviceBuffer seam_entry_norm_w_; // [H]
    DeviceBuffer seam_table_;        // FP32 [14, 4*H] = [entry_scale, entry_shift, exit_gate, input_mix]
    LinearWeight state_proj_w_;      // [H, H]
    DeviceBuffer state_proj_b_;      // [H]
    DeviceBuffer state_base_alpha_;  // [H]

    std::vector<LayerWeights> layers_;

    // Cache index lookup maps
    std::vector<int> layer_to_gdp_local_;
    std::vector<int> layer_to_attn_local_;
    int num_gdp_cache_layers_ = 0;
    int num_attn_cache_layers_ = 0;
    int last_stateful_layer_ = 50; // Highest layer index with Attention/GDP state (Layer 51 is stateless MLP)
    std::vector<int> last_decode_perm_; // Maps sorted descending-K slot -> original batch index
    int active_draft_kv_window_ = 0;    // >0 during K=1 loop_draft at long ctx: Sink(64)+Window(4096)
    bool active_draft_matryoshka_ = false; // true during K=1 loop_draft: skip w_hi (zero-VRAM 4-bit draft!)

    // GPU Caches (indexed by cache_layer)
    std::vector<DeviceBuffer> gdp_conv_states_; // each [max_seqs, 11264, 3] BF16
    std::vector<DeviceBuffer> gdp_ssm_states_;  // each [max_seqs, 96, 32, 64] FP32
    std::vector<DeviceBuffer> attn_k_caches_;   // BF16: [S, T, 8, 128]; Q8 HND: [S, 8, kv_stride_, 128] int8
    std::vector<DeviceBuffer> attn_v_caches_;   // BF16: [S, T, 8, 128]; Q8 HND: [S, 8, kv_stride_, 128] int8
    std::vector<DeviceBuffer> attn_k_scales_;   // Q8 HND: [S, 8, kv_stride_] FP16 (uint16_t)
    std::vector<DeviceBuffer> attn_v_scales_;   // Q8 HND: [S, 8, kv_stride_] FP16 (uint16_t)
    std::vector<DeviceBuffer> attn_k_bboxes_;   // Opt-in Block-Sparse Q4H: [S, 8, kv_max_blocks_, 2, 128] FP16
    int kv_stride_ = 0;                         // Q8 HND padded token stride (max_seq_len + 64 to break MALL aliasing)
    int kv_max_blocks_ = 0;                     // ceil(max_seq_len / 32) when kv_top_blocks > 0
    DeviceBuffer d_sparse_blk_scores_;          // [max_seqs, 8, kv_max_blocks_] FP32
    DeviceBuffer d_sparse_blk_indices_;         // [max_seqs, 8, 2 + kv_top_blocks + 16] int32
    std::vector<DeviceBuffer> attn_stashes_;    // only for last_loop recurrent attn: [max_batch_tokens, 2*1024] BF16

    // Persistent scratch buffers
    DeviceBuffer d_token_ids_;
    DeviceBuffer d_token_seq_ids_;
    DeviceBuffer d_token_positions_;
    DeviceBuffer d_seq_starts_;
    DeviceBuffer d_state_slots_;
    DeviceBuffer d_has_init_state_;
    DeviceBuffer d_loop_counts_;
    DeviceBuffer d_loop_rows_; // [max_loops + 1, max_batch_tokens] pre-uploaded per step

    DeviceBuffer d_hidden_;      // [max_batch_tokens, H] BF16
    DeviceBuffer d_input_h_;     // [max_batch_tokens, H] BF16
    DeviceBuffer d_state_;       // [max_batch_tokens, H] BF16
    DeviceBuffer d_loop_input_;  // [max_batch_tokens, H] BF16
    DeviceBuffer d_normed_;      // [max_batch_tokens, H] BF16
    DeviceBuffer d_adapter_low_; // [max_batch_tokens, R] BF16
    DeviceBuffer d_mixer_out_;   // [max_batch_tokens, H] BF16
    DeviceBuffer d_mlp_inter_;   // [max_batch_tokens, 12288] BF16
    DeviceBuffer d_sparse_active_k_; // [32, 12288] int32 (lossless ReLU^2 sparse compaction, HIP Graph safe)
    DeviceBuffer d_sparse_active_v_; // [32, 12288] float
    DeviceBuffer d_sparse_nnz_;      // [32] int32
    DeviceBuffer d_gdp_in_proj_; // [max_batch_tokens, 14720] BF16
    DeviceBuffer d_gdp_conv_out_;// [max_batch_tokens, 11264] BF16
    DeviceBuffer d_gdp_core_out_;// [max_batch_tokens, 3072] BF16
    DeviceBuffer d_gdp_kq_pack_; // [8, max_batch_tokens, 4, 64] FP32 (pre-normalized K,Q for packed prefill)
    DeviceBuffer d_gdp_ba_pack_; // [96, max_batch_tokens, 4] FP32 (pre-computed beta[3], decay for packed prefill)
    DeviceBuffer d_qkv_;         // [max_batch_tokens, 5120] BF16
    DeviceBuffer d_splitk_ws_;   // [16, 24, 16, 130] FP32
    DeviceBuffer d_last_hidden_; // [max_seqs, H] BF16
    DeviceBuffer d_logits_;      // [max_seqs, vocab] FP32
    DeviceBuffer d_argmax_ids_;  // [max_seqs] int32
    DeviceBuffer d_nan_flags_;   // [max_seqs] int32 (non-intrusive NaN/Inf guard)
    DeviceBuffer d_samp_temps_;  // [max_seqs] float
    DeviceBuffer d_samp_topks_;  // [max_seqs] int32
    DeviceBuffer d_samp_topps_;  // [max_seqs] float
    DeviceBuffer d_samp_seeds_;  // [max_seqs] uint64
    DeviceBuffer d_rep_tokens_;  // dynamic int32 recent token buffer
    DeviceBuffer d_rep_offsets_; // [max_seqs + 1] int32
    DeviceBuffer d_rep_pens_;    // [max_seqs] float
    uint64_t nan_guard_events_ = 0;

    // Lazy-allocated buffers for Self-Speculative Decoding (loop_draft)
    static constexpr int kMaxDraftSteps = 8;
    static constexpr int kMaxVerifyTokens = kMaxDraftSteps + 1;
    bool spec_buffers_ready_ = false;
    size_t gdp_conv_slot_bytes_ = 0;
    size_t gdp_ssm_slot_bytes_ = 0;
    DeviceBuffer d_draft_snap_conv_;   // [num_gdp_layers, conv_slot_bytes]
    DeviceBuffer d_draft_snap_ssm_;    // [num_gdp_layers, ssm_slot_bytes]
    DeviceBuffer d_verify_step_conv_;  // [num_gdp_layers, kMaxDraftSteps, conv_slot_bytes]
    DeviceBuffer d_verify_step_ssm_;   // [num_gdp_layers, kMaxDraftSteps, ssm_slot_bytes]
    std::vector<int> k_gdp_layer_counts_;           // indexed by k in [0..max_loops]
    std::vector<DeviceBuffer> d_k_gdp_conv_ptrs_;   // [k] -> void*[count_k]
    std::vector<DeviceBuffer> d_k_gdp_ssm_ptrs_;
    std::vector<DeviceBuffer> d_k_draft_conv_ptrs_;
    std::vector<DeviceBuffer> d_k_draft_ssm_ptrs_;
    std::vector<DeviceBuffer> d_k_verify_conv_ptrs_;
    std::vector<DeviceBuffer> d_k_verify_ssm_ptrs_;

    // Pre-allocated workspace for Chunked WY GDP Prefill (macro-blocked up to 4096 tokens)
    static constexpr int kGdpMacroTokens = 4096;
    DeviceBuffer d_gdp_ws_k_virt_;
    DeviceBuffer d_gdp_ws_q_virt_;
    DeviceBuffer d_gdp_ws_W_;
    DeviceBuffer d_gdp_ws_U_;
    DeviceBuffer d_gdp_ws_H_;
    DeviceBuffer d_gdp_ws_Vnew_;
    DeviceBuffer d_gdp_ws_gcum_;
    GdpChunkWorkspace gdp_chunk_ws_;

    // Radix Prefix Cache (GPU VRAM hybrid KV + GDP state trie)
    std::unique_ptr<RadixNode> radix_root_;
    uint64_t radix_clock_ = 0;
    size_t radix_used_bytes_ = 0;
    size_t radix_num_nodes_ = 0;
    size_t radix_hits_ = 0;
    size_t radix_misses_ = 0;
    size_t radix_saved_tokens_ = 0;

    void sync_lora_pointer_tables();

    // Multi-LoRA adapter storage (slot 0 = base model, slots 1..S = loaded adapters)
    struct LoadedLoraStorage {
        int id = 0;
        std::string name;
        int rank = 0;
        float scale = 0.0f;
        std::vector<DeviceBuffer> buffers; // Owns all A[r, K] and B_T[r, N] GPU buffers
    };
    std::unordered_map<std::string, int> lora_name_to_id_;
    std::vector<LoadedLoraStorage> lora_adapters_;
    std::vector<int32_t> h_lora_ranks_{0};    // index 0 = base (rank 0)
    std::vector<float> h_lora_scales_{0.0f};  // index 0 = base (scale 0)
    DeviceBuffer d_lora_ranks_;
    DeviceBuffer d_lora_scales_;
    DeviceBuffer d_token_adapter_ids_;        // [max_batch_tokens] int32
    DeviceBuffer d_lora_mid_;                 // [max_batch_tokens, lora_max_rank_] FP32
    int lora_max_rank_ = 0;
    int lora_num_slots_ = 1;                  // 1 + loaded adapters
    bool batch_has_lora_ = false;
};

} // namespace d2s

#endif // D2S_USE_HIP
