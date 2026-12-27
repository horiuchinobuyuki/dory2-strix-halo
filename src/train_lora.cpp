#include "d2s/train_lora.hpp"

#if D2S_USE_HIP

#include "d2s/safetensors.hpp"
#include "d2s/train_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>

namespace d2s {

namespace {

static std::set<std::string> parse_lora_targets(const std::string& spec) {
    if (spec.empty() || spec == "all") {
        return {"in_proj", "out_proj", "qkv_proj", "o_proj", "up_proj", "down_proj"};
    }
    if (spec == "attn") return {"qkv_proj", "o_proj"};
    if (spec == "mlp" || spec == "ffn") return {"up_proj", "down_proj"};
    if (spec == "gdp" || spec == "linear") return {"in_proj", "out_proj"};

    std::set<std::string> s;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item.erase(std::remove_if(item.begin(), item.end(), ::isspace), item.end());
        if (item == "in" || item == "in_proj") s.insert("in_proj");
        else if (item == "out" || item == "out_proj") s.insert("out_proj");
        else if (item == "qkv" || item == "qkv_proj") s.insert("qkv_proj");
        else if (item == "o" || item == "o_proj") s.insert("o_proj");
        else if (item == "up" || item == "up_proj") s.insert("up_proj");
        else if (item == "down" || item == "down_proj") s.insert("down_proj");
        else if (!item.empty()) {
            throw std::runtime_error("Unknown LoRA target: " + item);
        }
    }
    return s;
}

static std::vector<bool> parse_lora_layers(const std::string& spec, int n_layers) {
    std::vector<bool> en(n_layers, false);
    if (spec.empty() || spec == "all") {
        std::fill(en.begin(), en.end(), true);
        return en;
    }
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item.erase(std::remove_if(item.begin(), item.end(), ::isspace), item.end());
        if (item.empty()) continue;
        auto dash = item.find('-');
        if (dash != std::string::npos) {
            int a = std::stoi(item.substr(0, dash));
            int b = std::stoi(item.substr(dash + 1));
            for (int l = std::max(0, a); l <= std::min(n_layers - 1, b); ++l) en[l] = true;
        } else {
            int l = std::stoi(item);
            if (l >= 0 && l < n_layers) en[l] = true;
        }
    }
    return en;
}

static inline float bf16_u16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline float fp16_u16_to_f32(uint16_t h) {
    uint32_t s = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x03ffu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float v = std::ldexp(static_cast<float>(m), -24);
            return s ? -v : v;
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static std::vector<float> tensor_view_to_f32(const TensorView& tv) {
    const size_t n = tv.numel();
    std::vector<float> out(n);
    if (tv.dtype == TensorDType::F32) {
        std::memcpy(out.data(), tv.data, n * sizeof(float));
    } else if (tv.dtype == TensorDType::BF16) {
        const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_u16_to_f32(p[i]);
    } else if (tv.dtype == TensorDType::F16) {
        const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < n; ++i) out[i] = fp16_u16_to_f32(p[i]);
    } else {
        throw std::runtime_error("Unsupported LoRA tensor dtype in " + tv.name);
    }
    return out;
}

} // namespace

void TrainLoraSet::destroy() {
    param_f32_.free();
    param_bf16_.free();
    grad_f32_.free();
    m_f32_.free();
    v_f32_.free();
    d_norm_sq_.free();
    layers_.clear();
    layer_grad_off_.clear();
    layer_grad_cnt_.clear();
    all_pairs_.clear();
    total_params_ = 0;
}

void TrainLoraSet::init(const Dory2Config& cfg, const TrainLoraConfig& lcfg, hipStream_t stream) {
    destroy();
    rank_ = lcfg.rank;
    alpha_ = lcfg.alpha;
    const float sc = alpha_ / static_cast<float>(std::max(1, rank_));

    auto target_set = parse_lora_targets(lcfg.targets);
    auto layer_en = parse_lora_layers(lcfg.layers, cfg.num_hidden_layers);
    active_target_names_.assign(target_set.begin(), target_set.end());

    const int H = cfg.hidden_size;
    const int in_proj_dim = cfg.gdp_in_proj_dim();
    const int qkv_dim = (cfg.num_attention_heads + 2 * cfg.num_key_value_heads) * cfg.head_dim;
    const int inter = cfg.intermediate_size;

    layers_.resize(cfg.num_hidden_layers);
    layer_grad_off_.assign(cfg.num_hidden_layers, 0);
    layer_grad_cnt_.assign(cfg.num_hidden_layers, 0);
    min_trainable_layer_ = cfg.num_hidden_layers;

    size_t offset = 0;
    auto reg = [&](TrainLoraPair& lp, int in_d, int out_d, const std::string& stem) {
        lp.in_dim = in_d;
        lp.out_dim = out_d;
        lp.rank = rank_;
        lp.scale = sc;
        lp.peft_stem = stem;
        all_pairs_.push_back(&lp);
        offset += static_cast<size_t>(rank_) * in_d + static_cast<size_t>(out_d) * rank_;
    };

    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        layer_grad_off_[i] = offset;
        if (!layer_en[i]) continue;
        std::string pfx = "model.layers." + std::to_string(i) + ".mixer.";
        LayerType lt = cfg.layer_types[i];
        if (lt == LayerType::LinearAttention) {
            if (target_set.count("in_proj")) reg(layers_[i].in_proj, H, in_proj_dim, pfx + "in_proj");
            if (target_set.count("out_proj")) reg(layers_[i].out_proj, H, H, pfx + "out_proj");
        } else if (lt == LayerType::FullAttention) {
            if (target_set.count("qkv_proj")) reg(layers_[i].qkv_proj, H, qkv_dim, pfx + "qkv_proj");
            if (target_set.count("o_proj")) reg(layers_[i].o_proj, H, H, pfx + "o_proj");
        } else {
            if (target_set.count("up_proj")) reg(layers_[i].up_proj, H, inter, pfx + "up_proj");
            if (target_set.count("down_proj")) reg(layers_[i].down_proj, inter, H, pfx + "down_proj");
        }
        layer_grad_cnt_[i] = offset - layer_grad_off_[i];
        if (layer_grad_cnt_[i] > 0 && i < min_trainable_layer_) {
            min_trainable_layer_ = i;
        }
    }

    total_params_ = offset;
    if (total_params_ == 0) {
        throw std::runtime_error("TrainLoraSet::init: zero trainable LoRA parameters selected!");
    }

    param_f32_.allocate(total_params_ * sizeof(float));
    param_bf16_.allocate(total_params_ * sizeof(hip_bfloat16));
    grad_f32_.allocate(total_params_ * sizeof(float));
    m_f32_.allocate(total_params_ * sizeof(float));
    v_f32_.allocate(total_params_ * sizeof(float));
    d_norm_sq_.allocate(sizeof(float));

    grad_f32_.zero(stream);
    m_f32_.zero(stream);
    v_f32_.zero(stream);

    // Kaiming-Uniform init for A, exact ZERO init for B (Step 0 == 100% frozen base model!)
    std::vector<float> h_params(total_params_, 0.0f);
    std::mt19937_64 rng(lcfg.seed);

    size_t cur = 0;
    for (auto* lp : all_pairs_) {
        const size_t nA = static_cast<size_t>(lp->rank) * lp->in_dim;
        const size_t nB = static_cast<size_t>(lp->out_dim) * lp->rank;

        lp->A_f32 = param_f32_.as<float>() + cur;
        lp->A_bf16 = param_bf16_.as<hip_bfloat16>() + cur;
        lp->dA_f32 = grad_f32_.as<float>() + cur;

        float bound = std::sqrt(3.0f / static_cast<float>(lp->in_dim)); // Kaiming uniform (a=sqrt(5) ~ 1/sqrt(K))
        std::uniform_real_distribution<float> dist(-bound, bound);
        for (size_t k = 0; k < nA; ++k) h_params[cur + k] = dist(rng);
        cur += nA;

        lp->B_f32 = param_f32_.as<float>() + cur;
        lp->B_bf16 = param_bf16_.as<hip_bfloat16>() + cur;
        lp->dB_f32 = grad_f32_.as<float>() + cur;
        // B stays 0.0f
        cur += nB;
    }

    param_f32_.upload(h_params.data(), total_params_ * sizeof(float), stream);
    launch_train_f32_to_bf16(param_f32_.as<float>(), param_bf16_.as<hip_bfloat16>(), total_params_, stream);
    D2S_HIP_CHECK(hipStreamSynchronize(stream));

    std::printf("[lora] Initialized %zu LoRA pairs: %.2fM trainable params (rank=%d, alpha=%.1f, VRAM=%.1f MiB, min_layer=%d)\n",
                all_pairs_.size(), static_cast<double>(total_params_) / 1e6,
                rank_, alpha_, static_cast<double>(vram_bytes()) / (1024.0 * 1024.0),
                min_trainable_layer_);
}

void TrainLoraSet::seed_nonzero_b_for_gradcheck(float std_val, uint64_t seed, hipStream_t stream) {
    std::vector<float> h_params(total_params_);
    param_f32_.download(h_params.data(), total_params_ * sizeof(float), stream);
    D2S_HIP_CHECK(hipStreamSynchronize(stream));

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-std_val, std_val);
    for (auto* lp : all_pairs_) {
        size_t off_b = static_cast<size_t>(lp->B_f32 - param_f32_.as<float>());
        size_t nB = static_cast<size_t>(lp->out_dim) * lp->rank;
        for (size_t k = 0; k < nB; ++k) h_params[off_b + k] = dist(rng);
    }
    param_f32_.upload(h_params.data(), total_params_ * sizeof(float), stream);
    launch_train_f32_to_bf16(param_f32_.as<float>(), param_bf16_.as<hip_bfloat16>(), total_params_, stream);
    D2S_HIP_CHECK(hipStreamSynchronize(stream));
}

void TrainLoraSet::zero_grad(hipStream_t stream) {
    grad_f32_.zero(stream);
}

float TrainLoraSet::compute_grad_norm(hipStream_t stream) const {
    launch_train_grad_norm_sq(grad_f32_.as<float>(), d_norm_sq_.as<float>(), total_params_, stream);
    float h_sq = 0.0f;
    d_norm_sq_.download(&h_sq, sizeof(float), stream);
    D2S_HIP_CHECK(hipStreamSynchronize(stream));
    return std::sqrt(std::max(0.0f, h_sq));
}

void TrainLoraSet::adamw_step(float lr, float beta1, float beta2, float eps, float weight_decay,
                              float grad_scale, int step, hipStream_t stream) {
    launch_train_adamw_step(param_f32_.as<float>(), param_bf16_.as<hip_bfloat16>(),
                            grad_f32_.as<float>(), m_f32_.as<float>(), v_f32_.as<float>(),
                            total_params_, lr, beta1, beta2, eps, weight_decay,
                            step, grad_scale, stream);
}

void TrainLoraSet::export_peft(const std::string& out_dir, hipStream_t stream) const {
    namespace fs = std::filesystem;
    fs::create_directories(out_dir);

    std::vector<float> h_params(total_params_);
    param_f32_.download(h_params.data(), total_params_ * sizeof(float), stream);
    D2S_HIP_CHECK(hipStreamSynchronize(stream));

    // Write standard PEFT adapter_model.safetensors (F32 for exact precision, directly loadable by d2s-server!)
    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{\"format\":\"pt\",\"engine\":\"d2s-train\"}";
    size_t data_off = 0;
    struct TensorBlob {
        size_t src_off;
        size_t n_elems;
    };
    std::vector<TensorBlob> blobs;
    blobs.reserve(all_pairs_.size() * 2);

    const float* base_ptr = param_f32_.as<float>();
    for (const auto* lp : all_pairs_) {
        std::string key_a = "base_model.model." + lp->peft_stem + ".lora_A.weight";
        std::string key_b = "base_model.model." + lp->peft_stem + ".lora_B.weight";
        size_t nA = static_cast<size_t>(lp->rank) * lp->in_dim;
        size_t nB = static_cast<size_t>(lp->out_dim) * lp->rank;
        size_t bA = nA * sizeof(float);
        size_t bB = nB * sizeof(float);

        hdr << ",\"" << key_a << "\":{\"dtype\":\"F32\",\"shape\":[" << lp->rank << "," << lp->in_dim
            << "],\"data_offsets\":[" << data_off << "," << (data_off + bA) << "]}";
        blobs.push_back({static_cast<size_t>(lp->A_f32 - base_ptr), nA});
        data_off += bA;

        hdr << ",\"" << key_b << "\":{\"dtype\":\"F32\",\"shape\":[" << lp->out_dim << "," << lp->rank
            << "],\"data_offsets\":[" << data_off << "," << (data_off + bB) << "]}";
        blobs.push_back({static_cast<size_t>(lp->B_f32 - base_ptr), nB});
        data_off += bB;
    }
    hdr << "}";
    std::string hstr = hdr.str();
    while ((hstr.size() & 7) != 0) hstr.push_back(' ');

    std::string st_path = (fs::path(out_dir) / "adapter_model.safetensors").string();
    std::ofstream ofs(st_path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot open for write: " + st_path);
    uint64_t hlen = hstr.size();
    ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto& bl : blobs) {
        ofs.write(reinterpret_cast<const char*>(h_params.data() + bl.src_off),
                  static_cast<std::streamsize>(bl.n_elems * sizeof(float)));
    }
    ofs.close();

    // Write PEFT adapter_config.json
    std::string cfg_path = (fs::path(out_dir) / "adapter_config.json").string();
    std::ofstream cfs(cfg_path, std::ios::trunc);
    cfs << "{\n"
        << "  \"peft_type\": \"LORA\",\n"
        << "  \"task_type\": \"CAUSAL_LM\",\n"
        << "  \"r\": " << rank_ << ",\n"
        << "  \"lora_alpha\": " << alpha_ << ",\n"
        << "  \"lora_dropout\": 0.0,\n"
        << "  \"bias\": \"none\",\n"
        << "  \"target_modules\": [";
    for (size_t i = 0; i < active_target_names_.size(); ++i) {
        if (i > 0) cfs << ", ";
        cfs << "\"" << active_target_names_[i] << "\"";
    }
    cfs << "]\n}\n";
    cfs.close();

    std::printf("[lora] Exported PEFT adapter (%zu pairs, %.1f MiB) -> %s\n",
                all_pairs_.size(), static_cast<double>(data_off) / (1024.0 * 1024.0),
                out_dir.c_str());
}

void TrainLoraSet::load_peft(const std::string& safetensors_path, hipStream_t stream) {
    namespace fs = std::filesystem;
    std::string path = safetensors_path;
    if (fs::is_directory(path)) {
        path = (fs::path(path) / "adapter_model.safetensors").string();
    }
    SafetensorsStore st;
    st.open(path);

    std::vector<float> h_params(total_params_);
    param_f32_.download(h_params.data(), total_params_ * sizeof(float), stream);
    D2S_HIP_CHECK(hipStreamSynchronize(stream));

    const float* base_ptr = param_f32_.as<float>();
    size_t loaded_pairs = 0;
    for (auto* lp : all_pairs_) {
        std::string ka, kb;
        for (const auto& pfx : {std::string("base_model.model."), std::string("")}) {
            std::string ca = pfx + lp->peft_stem + ".lora_A.weight";
            std::string cb = pfx + lp->peft_stem + ".lora_B.weight";
            if (st.has(ca) && st.has(cb)) {
                ka = ca;
                kb = cb;
                break;
            }
        }
        if (ka.empty()) continue;
        auto vA = tensor_view_to_f32(st.get(ka));
        auto vB = tensor_view_to_f32(st.get(kb));
        size_t nA = static_cast<size_t>(lp->rank) * lp->in_dim;
        size_t nB = static_cast<size_t>(lp->out_dim) * lp->rank;
        if (vA.size() != nA || vB.size() != nB) {
            throw std::runtime_error("LoRA shape mismatch when resuming " + lp->peft_stem);
        }
        std::memcpy(h_params.data() + static_cast<size_t>(lp->A_f32 - base_ptr), vA.data(), nA * sizeof(float));
        std::memcpy(h_params.data() + static_cast<size_t>(lp->B_f32 - base_ptr), vB.data(), nB * sizeof(float));
        ++loaded_pairs;
    }

    param_f32_.upload(h_params.data(), total_params_ * sizeof(float), stream);
    launch_train_f32_to_bf16(param_f32_.as<float>(), param_bf16_.as<hip_bfloat16>(), total_params_, stream);
    D2S_HIP_CHECK(hipStreamSynchronize(stream));
    std::printf("[lora] Resumed %zu / %zu LoRA pairs from %s\n",
                loaded_pairs, all_pairs_.size(), path.c_str());
}

} // namespace d2s

#endif // D2S_USE_HIP
