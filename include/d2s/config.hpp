#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace d2s {

enum class LayerType {
    LinearAttention, // Gated DeltaProduct (GDP)
    FullAttention,   // NoPE GQA Full Attention
    MLP,             // Squared-ReLU MLP
};

enum class RecurrentKvCacheMode {
    PerLoop,  // Independent KV cache per loop iteration for recurrent attention layers
    LastLoop, // Shared single KV cache per recurrent attention layer (overwritten per active loop)
};

enum class WeightPrecision {
    BF16,
    OfficialMixedNvfp4, // searched-3p5gb: per-tensor BF16 + NVFP4 + MXFP8
    FP8,
};

enum class KvPrecision {
    BF16,
    FP8_E4M3,
};

enum class TensorQuantFormat {
    BF16,
    NVFP4,
    MXFP8,
};

struct Dory2Config {
    std::string model_type = "dory2";
    int vocab_size = 131072;
    int hidden_size = 3072;
    bool tie_word_embeddings = false;
    float rms_norm_eps = 1e-5f;
    int max_position_embeddings = 262144;
    int bos_token_id = 1;
    std::vector<int> eos_token_ids = {2, 11};
    int pad_token_id = 11;

    int num_hidden_layers = 52;
    int num_attention_heads = 24;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int intermediate_size = 12288;
    std::string hidden_act = "relu2";

    // Gated DeltaProduct (GDP) parameters
    int linear_num_value_heads = 96;
    int linear_value_head_dim = 32;
    int linear_num_key_heads = 8;
    int linear_key_head_dim = 64;
    int linear_conv_kernel_dim = 4;
    int linear_num_householder = 3;

    // Elastic Latent Recurrence parameters
    int n_input_layers = 14;
    int n_recurrent_layers = 24;
    int n_output_layers = 14;
    int n_recurrent_loops = 4;
    int loop_conditioning_hidden_size = 256;
    int loop_conditioning_max_loops = 4;
    int loop_adapter_rank = 256;
    bool loop_input_mixing = true;
    RecurrentKvCacheMode recurrent_kv_cache_mode = RecurrentKvCacheMode::PerLoop;

    std::vector<LayerType> layer_types;

    // Optional per-tensor mixed quantization allocation (from quantization_allocation.json)
    bool has_per_tensor_quant = false;
    std::string quant_recipe;
    std::unordered_map<std::string, TensorQuantFormat> tensor_formats;

    static Dory2Config official_4b_default();
    static Dory2Config from_json_str(const std::string& json_str);
    static Dory2Config load_from_dir(const std::string& model_dir);

    int gdp_value_dim() const { return linear_num_value_heads * linear_value_head_dim; }
    int gdp_key_dim() const { return linear_num_key_heads * linear_key_head_dim; }
    int gdp_conv_dim() const {
        return linear_num_householder * gdp_value_dim() + (linear_num_householder + 1) * gdp_key_dim();
    }
    int gdp_in_proj_dim() const {
        return gdp_value_dim() + gdp_conv_dim() + (linear_num_householder + 1) * linear_num_value_heads;
    }

    int count_layers(LayerType t, int begin, int end) const;
    int total_attention_cache_layers(int num_loops, RecurrentKvCacheMode mode) const;
    int total_gdp_state_layers(int num_loops) const;
    int effective_layer_passes(int num_loops) const {
        return n_input_layers + num_loops * n_recurrent_layers + n_output_layers;
    }

    // Row index into packed conditioning table for (num_loops in 1..max_loops, step in 0..num_loops)
    static int loop_table_row(int num_loops, int step) {
        return (num_loops - 1) * (num_loops + 2) / 2 + step;
    }
    static int total_loop_table_rows(int max_loops) {
        return max_loops * (max_loops + 3) / 2;
    }
};

struct CapacityPlanRequest {
    double vram_gb = 48.0;
    double bandwidth_gbs = 256.0; // Strix Halo LPDDR5X-8000 default
    WeightPrecision weight_precision = WeightPrecision::BF16;
    KvPrecision kv_precision = KvPrecision::FP8_E4M3;
    RecurrentKvCacheMode kv_mode = RecurrentKvCacheMode::LastLoop;
    int ctx_len = 16384;
    int loops = 2;
    int lora_slots = 4;
    int lora_rank = 32;
    bool ssm_fp32 = true;
    bool enable_loop_draft = true;
};

struct CapacityPlanResult {
    size_t weight_bytes = 0;
    size_t workspace_bytes = 0;
    size_t lora_pool_bytes = 0;
    size_t kv_bytes_per_seq = 0;
    size_t gdp_bytes_per_seq = 0;
    size_t total_state_bytes_per_seq = 0;
    size_t available_cache_bytes = 0;
    int max_concurrent_seqs = 0;
    double est_b1_decode_tps = 0.0;
    double est_weight_read_bytes_per_step = 0.0;
};

CapacityPlanResult estimate_capacity(const Dory2Config& cfg, const CapacityPlanRequest& req);

const char* layer_type_name(LayerType t);
const char* kv_mode_name(RecurrentKvCacheMode m);
const char* weight_precision_name(WeightPrecision p);
const char* kv_precision_name(KvPrecision p);
RecurrentKvCacheMode parse_kv_mode(const std::string& s);
WeightPrecision parse_weight_precision(const std::string& s);
KvPrecision parse_kv_precision(const std::string& s);

} // namespace d2s
