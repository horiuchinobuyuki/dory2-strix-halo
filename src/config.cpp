#include "d2s/config.hpp"
#include "d2s/json.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace d2s {

const char* layer_type_name(LayerType t) {
    switch (t) {
        case LayerType::LinearAttention: return "linear_attention";
        case LayerType::FullAttention:   return "full_attention";
        case LayerType::MLP:             return "mlp";
    }
    return "unknown";
}

const char* kv_mode_name(RecurrentKvCacheMode m) {
    return m == RecurrentKvCacheMode::LastLoop ? "last_loop" : "per_loop";
}

const char* weight_precision_name(WeightPrecision p) {
    switch (p) {
        case WeightPrecision::BF16:               return "bf16";
        case WeightPrecision::OfficialMixedNvfp4: return "nvfp4";
        case WeightPrecision::FP8:                return "fp8";
    }
    return "bf16";
}

const char* kv_precision_name(KvPrecision p) {
    return p == KvPrecision::FP8_E4M3 ? "fp8" : "bf16";
}

RecurrentKvCacheMode parse_kv_mode(const std::string& s) {
    if (s == "last_loop") return RecurrentKvCacheMode::LastLoop;
    if (s == "per_loop") return RecurrentKvCacheMode::PerLoop;
    throw std::runtime_error("Unsupported recurrent_kv_cache_mode: " + s);
}

WeightPrecision parse_weight_precision(const std::string& s) {
    if (s == "bf16") return WeightPrecision::BF16;
    if (s == "nvfp4" || s == "searched-3p5gb" || s == "mixed") return WeightPrecision::OfficialMixedNvfp4;
    if (s == "fp8") return WeightPrecision::FP8;
    throw std::runtime_error("Unsupported weight precision: " + s);
}

KvPrecision parse_kv_precision(const std::string& s) {
    if (s == "bf16") return KvPrecision::BF16;
    if (s == "fp8" || s == "fp8_e4m3") return KvPrecision::FP8_E4M3;
    throw std::runtime_error("Unsupported kv precision: " + s);
}

static LayerType parse_layer_type(const std::string& s) {
    if (s == "linear_attention") return LayerType::LinearAttention;
    if (s == "full_attention") return LayerType::FullAttention;
    if (s == "mlp") return LayerType::MLP;
    throw std::runtime_error("Unknown Dory2 layer_type: " + s);
}

Dory2Config Dory2Config::official_4b_default() {
    Dory2Config c;
    static const char* kOfficial52[52] = {
        // Input block (0..13): 6 GDP, 2 FullAttn (5,12), 6 MLP
        "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention",
        "full_attention", "mlp", "linear_attention", "mlp", "linear_attention",
        "mlp", "linear_attention", "full_attention", "mlp",
        // Recurrent block (14..37): 11 GDP, 3 FullAttn (19,26,33), 10 MLP
        "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention",
        "full_attention", "mlp", "linear_attention", "mlp", "linear_attention",
        "mlp", "linear_attention", "full_attention", "mlp", "linear_attention",
        "mlp", "linear_attention", "mlp", "linear_attention", "full_attention",
        "mlp", "linear_attention", "mlp", "linear_attention",
        // Output block (38..51): 6 GDP, 1 FullAttn (42), 7 MLP
        "mlp", "linear_attention", "mlp", "linear_attention", "full_attention",
        "mlp", "linear_attention", "mlp", "linear_attention", "mlp",
        "linear_attention", "mlp", "linear_attention", "mlp",
    };
    c.layer_types.reserve(52);
    for (const char* s : kOfficial52) c.layer_types.push_back(parse_layer_type(s));
    return c;
}

Dory2Config Dory2Config::from_json_str(const std::string& json_str) {
    JsonValue j = JsonParser::parse(json_str);
    if (!j.is_object()) {
        throw std::runtime_error("Dory2Config: config.json must be a JSON object");
    }
    Dory2Config c = official_4b_default();
    if (j.contains("model_type")) c.model_type = j.at("model_type").as_string();
    if (j.contains("vocab_size")) c.vocab_size = static_cast<int>(j.at("vocab_size").as_int(c.vocab_size));
    if (j.contains("hidden_size")) c.hidden_size = static_cast<int>(j.at("hidden_size").as_int(c.hidden_size));
    if (j.contains("tie_word_embeddings")) c.tie_word_embeddings = j.at("tie_word_embeddings").as_bool(false);
    if (j.contains("rms_norm_eps")) c.rms_norm_eps = static_cast<float>(j.at("rms_norm_eps").as_double(c.rms_norm_eps));
    if (j.contains("max_position_embeddings")) {
        c.max_position_embeddings = static_cast<int>(j.at("max_position_embeddings").as_int(c.max_position_embeddings));
    }
    if (j.contains("bos_token_id")) c.bos_token_id = static_cast<int>(j.at("bos_token_id").as_int(c.bos_token_id));
    if (j.contains("pad_token_id")) c.pad_token_id = static_cast<int>(j.at("pad_token_id").as_int(c.pad_token_id));
    if (j.contains("eos_token_id")) {
        c.eos_token_ids.clear();
        const auto& eos = j.at("eos_token_id");
        if (eos.is_array()) {
            for (const auto& item : eos.as_array()) c.eos_token_ids.push_back(static_cast<int>(item.as_int()));
        } else if (eos.is_number()) {
            c.eos_token_ids.push_back(static_cast<int>(eos.as_int()));
        }
    }
    if (j.contains("num_hidden_layers")) c.num_hidden_layers = static_cast<int>(j.at("num_hidden_layers").as_int(c.num_hidden_layers));
    if (j.contains("num_attention_heads")) c.num_attention_heads = static_cast<int>(j.at("num_attention_heads").as_int(c.num_attention_heads));
    if (j.contains("num_key_value_heads")) c.num_key_value_heads = static_cast<int>(j.at("num_key_value_heads").as_int(c.num_key_value_heads));
    if (j.contains("head_dim")) c.head_dim = static_cast<int>(j.at("head_dim").as_int(c.head_dim));
    if (j.contains("intermediate_size")) c.intermediate_size = static_cast<int>(j.at("intermediate_size").as_int(c.intermediate_size));
    if (j.contains("hidden_act")) c.hidden_act = j.at("hidden_act").as_string();

    if (j.contains("linear_num_value_heads")) c.linear_num_value_heads = static_cast<int>(j.at("linear_num_value_heads").as_int());
    if (j.contains("linear_value_head_dim")) c.linear_value_head_dim = static_cast<int>(j.at("linear_value_head_dim").as_int());
    if (j.contains("linear_num_key_heads")) c.linear_num_key_heads = static_cast<int>(j.at("linear_num_key_heads").as_int());
    if (j.contains("linear_key_head_dim")) c.linear_key_head_dim = static_cast<int>(j.at("linear_key_head_dim").as_int());
    if (j.contains("linear_conv_kernel_dim")) c.linear_conv_kernel_dim = static_cast<int>(j.at("linear_conv_kernel_dim").as_int());
    if (j.contains("linear_num_householder")) c.linear_num_householder = static_cast<int>(j.at("linear_num_householder").as_int());

    if (j.contains("n_input_layers")) c.n_input_layers = static_cast<int>(j.at("n_input_layers").as_int());
    if (j.contains("n_recurrent_layers")) c.n_recurrent_layers = static_cast<int>(j.at("n_recurrent_layers").as_int());
    if (j.contains("n_output_layers")) c.n_output_layers = static_cast<int>(j.at("n_output_layers").as_int());
    if (j.contains("n_recurrent_loops")) c.n_recurrent_loops = static_cast<int>(j.at("n_recurrent_loops").as_int());
    if (j.contains("loop_conditioning_hidden_size")) {
        c.loop_conditioning_hidden_size = static_cast<int>(j.at("loop_conditioning_hidden_size").as_int());
    }
    if (j.contains("loop_conditioning_max_loops")) {
        c.loop_conditioning_max_loops = static_cast<int>(j.at("loop_conditioning_max_loops").as_int());
    }
    if (j.contains("loop_adapter_rank")) c.loop_adapter_rank = static_cast<int>(j.at("loop_adapter_rank").as_int());
    if (j.contains("loop_input_mixing")) c.loop_input_mixing = j.at("loop_input_mixing").as_bool(true);
    if (j.contains("recurrent_kv_cache_mode")) {
        c.recurrent_kv_cache_mode = parse_kv_mode(j.at("recurrent_kv_cache_mode").as_string());
    }

    if (j.contains("layer_types")) {
        c.layer_types.clear();
        for (const auto& item : j.at("layer_types").as_array()) {
            c.layer_types.push_back(parse_layer_type(item.as_string()));
        }
    }
    if (static_cast<int>(c.layer_types.size()) != c.num_hidden_layers) {
        throw std::runtime_error("Dory2Config: layer_types length does not match num_hidden_layers");
    }
    if (c.n_input_layers + c.n_recurrent_layers + c.n_output_layers != c.num_hidden_layers) {
        throw std::runtime_error("Dory2Config: input + recurrent + output layers != num_hidden_layers");
    }

    if (j.contains("per_tensor_quantization") && j.at("per_tensor_quantization").is_object()) {
        c.has_per_tensor_quant = true;
        c.quant_recipe = j.at("per_tensor_quantization").at("recipe").as_string();
    }
    return c;
}

Dory2Config Dory2Config::load_from_dir(const std::string& model_dir) {
    fs::path dir(model_dir);
    std::ifstream ifs(dir / "config.json");
    if (!ifs) {
        throw std::runtime_error("Dory2Config: failed to open " + (dir / "config.json").string());
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    Dory2Config cfg = from_json_str(ss.str());

    fs::path qpath = dir / "quantization_allocation.json";
    if (fs::exists(qpath)) {
        std::ifstream qifs(qpath);
        std::ostringstream qss;
        qss << qifs.rdbuf();
        JsonValue qj = JsonParser::parse(qss.str());
        if (qj.contains("formats") && qj.at("formats").is_object()) {
            cfg.has_per_tensor_quant = true;
            for (const auto& [k, v] : qj.at("formats").as_object()) {
                const std::string& fmt = v.as_string();
                if (fmt == "NVFP4") cfg.tensor_formats[k] = TensorQuantFormat::NVFP4;
                else if (fmt == "MXFP8") cfg.tensor_formats[k] = TensorQuantFormat::MXFP8;
                else cfg.tensor_formats[k] = TensorQuantFormat::BF16;
            }
        }
    }
    return cfg;
}

int Dory2Config::count_layers(LayerType t, int begin, int end) const {
    int n = 0;
    int lo = std::max(0, begin);
    int hi = std::min(static_cast<int>(layer_types.size()), end);
    for (int i = lo; i < hi; ++i) {
        if (layer_types[i] == t) ++n;
    }
    return n;
}

int Dory2Config::total_attention_cache_layers(int num_loops, RecurrentKvCacheMode mode) const {
    int in_attn = count_layers(LayerType::FullAttention, 0, n_input_layers);
    int rec_attn = count_layers(LayerType::FullAttention, n_input_layers, n_input_layers + n_recurrent_layers);
    int out_attn = count_layers(LayerType::FullAttention, n_input_layers + n_recurrent_layers, num_hidden_layers);
    int rec_mult = (mode == RecurrentKvCacheMode::LastLoop) ? 1 : std::max(1, num_loops);
    return in_attn + rec_attn * rec_mult + out_attn;
}

int Dory2Config::total_gdp_state_layers(int num_loops) const {
    int in_gdp = count_layers(LayerType::LinearAttention, 0, n_input_layers);
    int rec_gdp = count_layers(LayerType::LinearAttention, n_input_layers, n_input_layers + n_recurrent_layers);
    int out_gdp = count_layers(LayerType::LinearAttention, n_input_layers + n_recurrent_layers, num_hidden_layers);
    return in_gdp + rec_gdp * std::max(1, num_loops) + out_gdp;
}

CapacityPlanResult estimate_capacity(const Dory2Config& cfg, const CapacityPlanRequest& req) {
    CapacityPlanResult r;
    const int loops = std::clamp(req.loops, 1, cfg.n_recurrent_loops);

    // Exact official BF16 checkpoint size = 8,232,405,632 bytes (~7.67 GiB);
    // Official searched-3p5gb NVFP4/MXFP8/BF16 mixed checkpoint ~ 3.50 GB.
    switch (req.weight_precision) {
        case WeightPrecision::BF16:
            r.weight_bytes = 8232405632ULL;
            break;
        case WeightPrecision::OfficialMixedNvfp4:
            r.weight_bytes = 3550000000ULL;
            break;
        case WeightPrecision::FP8:
            r.weight_bytes = 4700000000ULL;
            break;
    }

    // Reserve activations + cuBLASLt workspace + CUDA Graph static buffers
    r.workspace_bytes = 1800ULL * 1024 * 1024;
    // Estimate Multi-LoRA pool across all linear layers
    const size_t per_lora = static_cast<size_t>(std::max(1, req.lora_rank)) * 12ULL * 1024 * 1024;
    r.lora_pool_bytes = static_cast<size_t>(std::max(0, req.lora_slots)) * per_lora;

    // Attention KV cache per sequence
    const int attn_cache_layers = cfg.total_attention_cache_layers(loops, req.kv_mode);
    const size_t kv_elem_bytes = (req.kv_precision == KvPrecision::FP8_E4M3) ? 1ULL : 2ULL;
    const size_t kv_per_tok_per_layer =
        2ULL * static_cast<size_t>(cfg.num_key_value_heads) * static_cast<size_t>(cfg.head_dim) * kv_elem_bytes;
    r.kv_bytes_per_seq = static_cast<size_t>(attn_cache_layers) * static_cast<size_t>(req.ctx_len) * kv_per_tok_per_layer;

    // GDP recurrent + conv1d state per sequence (constant in ctx_len!)
    const int gdp_state_layers = cfg.total_gdp_state_layers(loops);
    const size_t conv_bytes_per_layer =
        static_cast<size_t>(cfg.gdp_conv_dim()) * static_cast<size_t>(cfg.linear_conv_kernel_dim - 1) * 2ULL;
    const size_t ssm_elem_bytes = req.ssm_fp32 ? 4ULL : 2ULL;
    const size_t ssm_bytes_per_layer =
        static_cast<size_t>(cfg.linear_num_value_heads) *
        static_cast<size_t>(cfg.linear_value_head_dim) *
        static_cast<size_t>(cfg.linear_key_head_dim) * ssm_elem_bytes;
    r.gdp_bytes_per_seq = static_cast<size_t>(gdp_state_layers) * (conv_bytes_per_layer + ssm_bytes_per_layer);

    // Optional self-speculative loop_draft (K=1 draft cache set)
    if (req.enable_loop_draft && loops > 1) {
        const int draft_attn_layers = cfg.total_attention_cache_layers(1, req.kv_mode);
        const int draft_gdp_layers = cfg.total_gdp_state_layers(1);
        r.kv_bytes_per_seq += static_cast<size_t>(draft_attn_layers) * static_cast<size_t>(req.ctx_len) * kv_per_tok_per_layer;
        r.gdp_bytes_per_seq += static_cast<size_t>(draft_gdp_layers) * (conv_bytes_per_layer + ssm_bytes_per_layer);
    }

    r.total_state_bytes_per_seq = r.kv_bytes_per_seq + r.gdp_bytes_per_seq;

    const size_t total_vram = static_cast<size_t>(req.vram_gb * 1024.0 * 1024.0 * 1024.0);
    const size_t fixed_bytes = r.weight_bytes + r.workspace_bytes + r.lora_pool_bytes;
    if (total_vram > fixed_bytes) {
        r.available_cache_bytes = total_vram - fixed_bytes;
        r.max_concurrent_seqs = (r.total_state_bytes_per_seq > 0)
            ? static_cast<int>(r.available_cache_bytes / r.total_state_bytes_per_seq)
            : 0;
    }

    // Effective weight traffic per decode step (input + loops * recurrent + output + lm_head)
    // Recurrent block holds 24/52 of transformer weights; embed+lm_head are ~1.61 GB in BF16.
    const double non_embed_frac = 0.80;
    const double rec_frac = static_cast<double>(cfg.n_recurrent_layers) / static_cast<double>(cfg.num_hidden_layers);
    const double eff_weight_mult = 1.0 + static_cast<double>(loops - 1) * non_embed_frac * rec_frac;
    r.est_weight_read_bytes_per_step =
        static_cast<double>(r.weight_bytes) * eff_weight_mult + static_cast<double>(r.total_state_bytes_per_seq);

    // Assume ~78% sustained memory bandwidth utilization for well-fused B=1 decode
    const double eff_bw_bytes_per_s = req.bandwidth_gbs * 1e9 * 0.78;
    r.est_b1_decode_tps = (r.est_weight_read_bytes_per_step > 0.0)
        ? (eff_bw_bytes_per_s / r.est_weight_read_bytes_per_step)
        : 0.0;
    return r;
}

} // namespace d2s
