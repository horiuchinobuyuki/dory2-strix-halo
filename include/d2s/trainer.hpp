#pragma once

#include "d2s/config.hpp"

#if D2S_USE_HIP
#include "d2s/hip_runtime.hpp"
#include "d2s/train_blas.hpp"
#include "d2s/train_lora.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace d2s {

class TrainTcpAllReduce;

struct TrainStepMetrics {
    float loss = 0.0f;
    float kl_loss = 0.0f;
    float chosen_reward = 0.0f;
    float rejected_reward = 0.0f;
    float grad_norm = 0.0f;
    double ms_total = 0.0;
    double ms_fwd = 0.0;
    double ms_head = 0.0;
    double ms_bwd = 0.0;
    double ms_comm = 0.0;
    double ms_opt = 0.0;
    int valid_tokens = 0;
    int non_pad_tokens = 0;
};

struct TrainOptimConfig {
    float lr = 1e-4f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1e-8f;
    float weight_decay = 0.01f;
};

// Pure C++20/HIP Zero-Python SFT / KL-SFT / Reference-Shared DPO LoRA Trainer
// for NVIDIA-Nemotron-Labs-Dory2.0-4B (52 layers, Elastic Latent Recurrence K=1..4,
// Householder m=3 GDP + NoPE 3:1 GQA Full Attention + ReLU^2 MLP) on Strix Halo (gfx1151).
class Dory2Trainer {
public:
    Dory2Trainer() = default;
    ~Dory2Trainer() { destroy(); }

    Dory2Trainer(const Dory2Trainer&) = delete;
    Dory2Trainer& operator=(const Dory2Trainer&) = delete;

    void init(const std::string& model_dir,
              const TrainLoraConfig& lora_cfg,
              int max_batch_size,
              int max_seq_len,
              int num_loops = 2,
              int chunk_size = 256);
    void destroy();

    // Forward pass returning final RMSNormed hidden state [B*S, H] BF16.
    // If save_ckpt == true, stores layer-boundary and loop-seam checkpoints for BPTT backward.
    void forward(const int32_t* h_token_ids, int B, int S, int K,
                 bool enable_lora, bool save_ckpt,
                 hip_bfloat16* out_h_final_bf16,
                 const int32_t* h_doc_ids = nullptr);

    // Compute per-sequence sum of target log-probs (for DPO reference precomputation or eval).
    // Returns one sum-logp per sequence in [0..B).
    std::vector<float> compute_seq_sum_logp(const int32_t* h_token_ids,
                                            const int32_t* h_targets,
                                            int B, int S, int K,
                                            bool enable_lora);

    // SFT (+ optional Reference-Shared KL-SFT when kl_beta > 0) forward & backward.
    TrainStepMetrics sft_forward_backward(const int32_t* h_token_ids,
                                          const int32_t* h_targets,
                                          int B, int S, int K,
                                          float kl_beta = 0.0f,
                                          bool zero_grads = true,
                                          const int32_t* h_doc_ids = nullptr,
                                          TrainTcpAllReduce* dp = nullptr);

    // Reference-Shared DPO forward & backward:
    //   h_token_ids & h_targets have [2 * n_pairs, S] (first n_pairs = chosen, next n_pairs = rejected).
    //   If h_precomputed_ref_sum_logp != nullptr (length 2*n_pairs), skips reference forward completely (2x faster!).
    TrainStepMetrics dpo_forward_backward(const int32_t* h_token_ids,
                                          const int32_t* h_targets,
                                          int n_pairs, int S, int K,
                                          float dpo_beta = 0.1f,
                                          float label_smoothing = 0.0f,
                                          float sft_weight = 0.0f,
                                          bool zero_grads = true,
                                          const float* h_precomputed_ref_sum_logp = nullptr,
                                          TrainTcpAllReduce* dp = nullptr);

    // Forward-only validation SFT loss (mean NLL over valid targets)
    float eval_sft_loss(const int32_t* h_token_ids, const int32_t* h_targets, int B, int S, int K);

    // Single AdamW update with optional L2 gradient clipping (returns pre-clip grad norm)
    float optimizer_step(const TrainOptimConfig& opt, int step,
                         float grad_scale = 1.0f, float max_grad_norm = 1.0f);

    // Full 52-layer end-to-end finite-difference gradient check across Input, Recurrent (BPTT), and Output blocks!
    bool gradcheck_e2e(const int32_t* h_token_ids, const int32_t* h_targets, int B, int S, int K);
    bool gradcheck_dpo_e2e(const int32_t* h_token_ids, const int32_t* h_targets, int n_pairs, int S, int K);
    // Exact 52-layer packed (doc_ids) vs unpacked (separate passes) forward + backward gradient parity check!
    bool gradcheck_packed_parity(int S, int K);

    const Dory2Config& config() const { return cfg_; }
    TrainLoraSet& lora() { return lora_; }
    const TrainLoraSet& lora() const { return lora_; }
    hipStream_t stream() const { return stream_; }
    size_t base_vram_bytes() const { return base_vram_bytes_; }
    size_t workspace_vram_bytes() const { return ws_vram_bytes_; }

private:
    struct FrozenLayerWeights {
        LayerType type = LayerType::MLP;
        DeviceBuffer norm_w; // [H] BF16

        // GDP
        DeviceBuffer in_proj_w;  // [14720, H] BF16
        DeviceBuffer conv1d_w;   // [11264, 4] BF16
        DeviceBuffer A_log;      // [96] BF16
        DeviceBuffer dt_bias;    // [96] BF16
        DeviceBuffer gdp_norm_w; // [3072] BF16
        DeviceBuffer out_proj_w; // [H, 3072] BF16

        // Full Attention
        DeviceBuffer qkv_proj_w; // [5120, H] BF16
        DeviceBuffer o_proj_w;   // [H, 3072] BF16

        // MLP
        DeviceBuffer up_proj_w;   // [12288, H] BF16
        DeviceBuffer down_proj_w; // [H, 12288] BF16

        // Loop Conditioning (layers >= n_input_layers)
        bool has_loop_cond = false;
        DeviceBuffer cond_table;  // [14, 3*H + R] FP32
        DeviceBuffer cond_down_w; // [R, H] BF16
        DeviceBuffer cond_up_w;   // [H, R] BF16
    };

    void load_base_weights(const std::string& model_dir);
    void allocate_workspace();

    void linear_lora_fwd(const hip_bfloat16* x, const hip_bfloat16* w_base,
                         const TrainLoraPair& lp, bool enable_lora,
                         hip_bfloat16* y, int M, int N, int K);

    void linear_lora_bwd(const hip_bfloat16* dy, const hip_bfloat16* x,
                         const hip_bfloat16* w_base, const TrainLoraPair& lp,
                         hip_bfloat16* dx, int M, int N, int K, bool accum_dx);

    void forward_layer(int layer_idx, int row_idx, int B, int S,
                       hip_bfloat16* hidden, bool enable_lora, bool has_doc_ids);

    void backward_layer(int layer_idx, int row_idx, int B, int S,
                        const hip_bfloat16* h_in_ckpt, hip_bfloat16* d_h_cur,
                        bool has_doc_ids);

    void backward_all_layers(int B, int S, int K, bool has_doc_ids, TrainTcpAllReduce* dp);

    Dory2Config cfg_;
    hipStream_t stream_ = nullptr;
    TrainBlas blas_;
    TrainLoraSet lora_;

    int max_bs_ = 0;
    int max_seq_ = 0;
    int max_tokens_ = 0;
    int max_loops_ = 2;
    int chunk_size_ = 256;
    size_t base_vram_bytes_ = 0;
    size_t ws_vram_bytes_ = 0;

    // Frozen BF16 base weights
    DeviceBuffer embed_w_;           // [vocab, H]
    DeviceBuffer norm_f_w_;          // [H]
    DeviceBuffer lm_head_w_;         // [vocab, H]
    DeviceBuffer seam_entry_norm_w_; // [H]
    DeviceBuffer seam_table_;        // [14, 4*H] FP32
    DeviceBuffer state_proj_w_;      // [H, H]
    DeviceBuffer state_proj_b_;      // [H]
    DeviceBuffer state_base_alpha_;  // [H]
    std::vector<FrozenLayerWeights> layers_;

    // Pre-uploaded constant row-index table [14, max_tokens] for launch_rmsnorm_film_bf16
    DeviceBuffer d_const_rows_;

    // Input/target/doc buffers
    DeviceBuffer d_token_ids_;
    DeviceBuffer d_targets_;
    DeviceBuffer d_doc_ids_;
    DeviceBuffer d_tok_weights_;
    DeviceBuffer d_tok_logp_;
    DeviceBuffer d_tok_kl_;
    DeviceBuffer d_valid_idx_;

    // Final hidden & chunked 131K LM-head buffers
    DeviceBuffer d_h_final_;      // [max_tokens, H] BF16 (post-norm_f)
    DeviceBuffer d_h_ref_;        // [max_tokens, H] BF16 (for KL-SFT / DPO ref)
    DeviceBuffer d_dh_final_;     // [max_tokens, H] BF16
    DeviceBuffer d_h_pre_normf_;  // [max_tokens, H] BF16 (pre-norm_f checkpoint)
    DeviceBuffer d_logits_chunk_; // [chunk_size, vocab] BF16
    DeviceBuffer d_ref_logits_chunk_; // [chunk_size, vocab] BF16 (lazy for KL-SFT)
    DeviceBuffer d_lm_compact_h_; // [max_tokens, H] BF16
    DeviceBuffer d_lm_compact_dh_;// [max_tokens, H] BF16
    DeviceBuffer d_lm_compact_ref_; // [max_tokens, H] BF16

    // Layer-boundary & loop-seam checkpoints
    // Total passes = 14 + max_loops * 24 + 14
    std::vector<DeviceBuffer> ckpt_layer_h_in_; // each [max_tokens, H] BF16
    DeviceBuffer ckpt_input_h_;                 // [max_tokens, H] BF16 (after L13)
    std::vector<DeviceBuffer> ckpt_loop_state_in_;   // [max_loops][max_tokens, H] BF16
    std::vector<DeviceBuffer> ckpt_loop_input_;      // [max_loops][max_tokens, H] BF16
    std::vector<DeviceBuffer> ckpt_loop_x_after_rec_;// [max_loops][max_tokens, H] BF16

    // Reusable per-layer forward/backward scratch
    bool prof_bwd_ = false;
    double prof_gdp_recomp_ms_ = 0.0;
    double prof_gdp_core_bwd_ms_ = 0.0;
    double prof_gdp_other_bwd_ms_ = 0.0;
    double prof_attn_bwd_ms_ = 0.0;
    double prof_mlp_bwd_ms_ = 0.0;
    DeviceBuffer d_hidden_;       // [max_tokens, H] BF16
    DeviceBuffer d_state_;        // [max_tokens, H] BF16
    DeviceBuffer d_loop_input_;   // [max_tokens, H] BF16
    DeviceBuffer d_normed_;       // [max_tokens, H] BF16
    DeviceBuffer d_adapter_low_;  // [max_tokens, R] BF16
    DeviceBuffer d_mixer_out_;    // [max_tokens, H] BF16
    DeviceBuffer d_dh_cur_;       // [max_tokens, H] BF16
    DeviceBuffer d_dh_tmp_;       // [max_tokens, H] BF16
    DeviceBuffer d_dstate_in_;    // [max_tokens, H] BF16
    DeviceBuffer d_dinput_h_;     // [max_tokens, H] BF16
    DeviceBuffer d_dlg_;          // [max_tokens, H] BF16
    DeviceBuffer d_dloop_proj_;   // [max_tokens, H] BF16
    DeviceBuffer d_lora_mid_;     // [max_tokens, max_rank] BF16
    DeviceBuffer d_lora_dmid_;    // [max_tokens, max_rank] BF16

    // MLP scratch
    DeviceBuffer d_mlp_pre_;      // [max_tokens, 12288] BF16
    DeviceBuffer d_mlp_act_;      // [max_tokens, 12288] BF16
    DeviceBuffer d_mlp_grad_;     // [max_tokens, 12288] BF16

    // Full Attention scratch
    DeviceBuffer d_qkv_;          // [max_tokens, 5120] BF16
    DeviceBuffer d_dqkv_;         // [max_tokens, 5120] BF16
    DeviceBuffer d_attn_O_;       // [max_tokens, 3072] BF16
    DeviceBuffer d_attn_dO_;      // [max_tokens, 3072] BF16
    DeviceBuffer d_attn_LSE_;     // [max_tokens, 24] FP32
    DeviceBuffer d_attn_Dvec_;    // [max_tokens, 24] FP32

    // GDP scratch
    DeviceBuffer d_gdp_in_proj_;  // [max_tokens, 14720] BF16
    DeviceBuffer d_gdp_din_proj_; // [max_tokens, 14720] BF16
    DeviceBuffer d_gdp_conv_out_; // [max_tokens, 11264] BF16
    DeviceBuffer d_gdp_dconv_out_;// [max_tokens, 11264] BF16
    DeviceBuffer d_gdp_core_out_; // [max_tokens, 3072] BF16
    DeviceBuffer d_gdp_dcore_;    // [max_tokens, 3072] BF16
    DeviceBuffer d_gdp_gnorm_out_;// [max_tokens, 3072] BF16
    DeviceBuffer d_gdp_dgnorm_;   // [max_tokens, 3072] BF16
    DeviceBuffer d_gdp_s_ckpt_;   // [max_bs, (max_seq+15)/16, 96, 32, 64] FP32
    DeviceBuffer d_gdp_s_chunk_;  // [max_bs, 96, 16, 32, 64] FP32
    DeviceBuffer d_gdp_dkq_;      // [max_tokens, 4, 8, 64] FP32
};

} // namespace d2s

#endif // D2S_USE_HIP
