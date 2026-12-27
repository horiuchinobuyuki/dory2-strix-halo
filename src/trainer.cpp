#include "d2s/trainer.hpp"

#if D2S_USE_HIP

#include "d2s/engine.hpp"
#include "d2s/kernels_hip.hpp"
#include "d2s/safetensors.hpp"
#include "d2s/train_dist_tcp.hpp"
#include "d2s/train_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace d2s {

namespace {

static double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline hip_bfloat16 f32_to_bf16_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(float));
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        hip_bfloat16 r;
        r.data = static_cast<uint16_t>((u >> 16) | 0x0040U);
        return r;
    }
    uint32_t lsb = (u >> 16) & 1U;
    u += 0x7fffU + lsb;
    hip_bfloat16 r;
    r.data = static_cast<uint16_t>(u >> 16);
    return r;
}

static std::vector<float> tv_to_f32(const TensorView& tv) {
    size_t n = tv.numel();
    std::vector<float> out(n);
    if (tv.dtype == TensorDType::BF16) {
        const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_bits_to_f32(p[i]);
    } else if (tv.dtype == TensorDType::F32) {
        std::memcpy(out.data(), tv.data, n * sizeof(float));
    } else {
        throw std::runtime_error("tv_to_f32: unsupported dtype for " + tv.name);
    }
    return out;
}

static std::vector<float> host_lin_f32(const std::vector<float>& x,
                                       const TensorView& w_tv,
                                       const TensorView* b_tv) {
    int out_d = static_cast<int>(w_tv.shape[0]);
    int in_d = static_cast<int>(w_tv.shape[1]);
    auto w = tv_to_f32(w_tv);
    std::vector<float> b = b_tv ? tv_to_f32(*b_tv) : std::vector<float>{};
    std::vector<float> y(out_d, 0.0f);
    for (int o = 0; o < out_d; ++o) {
        double acc = b_tv ? b[o] : 0.0;
        const float* wr = w.data() + static_cast<size_t>(o) * in_d;
        for (int i = 0; i < in_d; ++i) acc += static_cast<double>(wr[i]) * x[i];
        y[o] = static_cast<float>(acc);
    }
    return y;
}

static std::vector<std::vector<float>> host_batch_lin_f32(
    const std::vector<std::vector<float>>& xs,
    const TensorView& w_tv,
    const TensorView* b_tv) {
    int n_rows = static_cast<int>(xs.size());
    int out_d = static_cast<int>(w_tv.shape[0]);
    int in_d = static_cast<int>(w_tv.shape[1]);
    std::vector<float> b = b_tv ? tv_to_f32(*b_tv) : std::vector<float>{};
    std::vector<std::vector<float>> ys(n_rows, std::vector<float>(out_d, 0.0f));
    const bool is_bf16 = (w_tv.dtype == TensorDType::BF16);
    const auto* w_u16 = is_bf16 ? reinterpret_cast<const uint16_t*>(w_tv.data) : nullptr;
    const auto* w_f32 = is_bf16 ? nullptr : reinterpret_cast<const float*>(w_tv.data);
    std::vector<float> row_w(in_d);
    for (int o = 0; o < out_d; ++o) {
        size_t off = static_cast<size_t>(o) * in_d;
        if (is_bf16) {
            for (int i = 0; i < in_d; ++i) row_w[i] = bf16_bits_to_f32(w_u16[off + i]);
        } else {
            std::memcpy(row_w.data(), w_f32 + off, static_cast<size_t>(in_d) * sizeof(float));
        }
        float bv = b_tv ? b[o] : 0.0f;
        for (int r = 0; r < n_rows; ++r) {
            float acc = bv;
            for (int i = 0; i < in_d; ++i) acc += row_w[i] * xs[r][i];
            ys[r][o] = acc;
        }
    }
    return ys;
}

} // namespace

void Dory2Trainer::destroy() {
    if (stream_) {
        (void)hipStreamSynchronize(stream_);
    }
    blas_.destroy();
    lora_.destroy();
    layers_.clear();
    embed_w_.free();
    norm_f_w_.free();
    lm_head_w_.free();
    seam_entry_norm_w_.free();
    seam_table_.free();
    state_proj_w_.free();
    state_proj_b_.free();
    state_base_alpha_.free();
    d_const_rows_.free();
    d_token_ids_.free();
    d_targets_.free();
    d_doc_ids_.free();
    d_tok_weights_.free();
    d_tok_logp_.free();
    d_tok_kl_.free();
    d_valid_idx_.free();
    d_h_final_.free();
    d_h_ref_.free();
    d_dh_final_.free();
    d_h_pre_normf_.free();
    d_logits_chunk_.free();
    d_ref_logits_chunk_.free();
    d_lm_compact_h_.free();
    d_lm_compact_dh_.free();
    d_lm_compact_ref_.free();
    ckpt_layer_h_in_.clear();
    ckpt_input_h_.free();
    ckpt_loop_state_in_.clear();
    ckpt_loop_input_.clear();
    ckpt_loop_x_after_rec_.clear();
    d_hidden_.free();
    d_state_.free();
    d_loop_input_.free();
    d_normed_.free();
    d_adapter_low_.free();
    d_mixer_out_.free();
    d_dh_cur_.free();
    d_dh_tmp_.free();
    d_dstate_in_.free();
    d_dinput_h_.free();
    d_dlg_.free();
    d_dloop_proj_.free();
    d_lora_mid_.free();
    d_lora_dmid_.free();
    d_mlp_pre_.free();
    d_mlp_act_.free();
    d_mlp_grad_.free();
    d_qkv_.free();
    d_dqkv_.free();
    d_attn_O_.free();
    d_attn_dO_.free();
    d_attn_LSE_.free();
    d_attn_Dvec_.free();
    d_gdp_in_proj_.free();
    d_gdp_din_proj_.free();
    d_gdp_conv_out_.free();
    d_gdp_dconv_out_.free();
    d_gdp_core_out_.free();
    d_gdp_dcore_.free();
    d_gdp_gnorm_out_.free();
    d_gdp_dgnorm_.free();
    d_gdp_s_ckpt_.free();
    d_gdp_s_chunk_.free();
    d_gdp_dkq_.free();

    if (stream_) {
        (void)hipStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

void Dory2Trainer::init(const std::string& model_dir,
                        const TrainLoraConfig& lora_cfg,
                        int max_batch_size,
                        int max_seq_len,
                        int num_loops,
                        int chunk_size) {
    destroy();
    cfg_ = Dory2Config::load_from_dir(model_dir);
    max_bs_ = max_batch_size;
    max_seq_ = max_seq_len;
    max_tokens_ = max_batch_size * max_seq_len;
    max_loops_ = std::clamp(num_loops, 1, cfg_.n_recurrent_loops);
    chunk_size_ = chunk_size;

    D2S_HIP_CHECK(hipStreamCreate(&stream_));
    prof_bwd_ = (std::getenv("D2S_TRAIN_PROF") != nullptr);
    blas_.init(stream_);

    auto t0 = std::chrono::steady_clock::now();
    load_base_weights(model_dir);
    double load_ms = elapsed_ms(t0);

    lora_.init(cfg_, lora_cfg, stream_);
    allocate_workspace();

    std::printf("[trainer] Ready in %.0f ms | Base=%.2f GiB | LoRA+Opt=%.2f GiB | Workspace+Ckpt=%.2f GiB | Total=%.2f GiB (max_bs=%d, max_seq=%d, K=%d)\n",
                load_ms,
                static_cast<double>(base_vram_bytes_) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(lora_.vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(ws_vram_bytes_) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(base_vram_bytes_ + lora_.vram_bytes() + ws_vram_bytes_) / (1024.0 * 1024.0 * 1024.0),
                max_bs_, max_seq_, max_loops_);
}

void Dory2Trainer::load_base_weights(const std::string& model_dir) {
    SafetensorsStore st;
    st.open(model_dir);
    base_vram_bytes_ = 0;

    auto upload_bf16 = [&](const std::string& name, DeviceBuffer& dst) {
        const auto& tv = st.get(name);
        if (tv.dtype == TensorDType::BF16) {
            dst.upload(tv.data, tv.nbytes, stream_);
        } else if (tv.dtype == TensorDType::F32) {
            auto f = tv_to_f32(tv);
            std::vector<hip_bfloat16> b(f.size());
            for (size_t i = 0; i < f.size(); ++i) b[i] = f32_to_bf16_host(f[i]);
            dst.upload(b.data(), b.size() * sizeof(hip_bfloat16), stream_);
        } else {
            throw std::runtime_error("Unsupported base weight dtype for " + name);
        }
        base_vram_bytes_ += dst.bytes;
    };

    auto upload_concat_bf16 = [&](const std::vector<std::string>& names, DeviceBuffer& dst) {
        size_t total_bytes = 0;
        for (const auto& n : names) total_bytes += st.get(n).numel() * sizeof(hip_bfloat16);
        std::vector<hip_bfloat16> hbuf(total_bytes / sizeof(hip_bfloat16));
        size_t off = 0;
        for (const auto& n : names) {
            const auto& tv = st.get(n);
            size_t elems = tv.numel();
            if (tv.dtype == TensorDType::BF16) {
                std::memcpy(hbuf.data() + off, tv.data, elems * sizeof(hip_bfloat16));
            } else {
                auto f = tv_to_f32(tv);
                for (size_t i = 0; i < elems; ++i) hbuf[off + i] = f32_to_bf16_host(f[i]);
            }
            off += elems;
        }
        dst.upload(hbuf.data(), total_bytes, stream_);
        base_vram_bytes_ += dst.bytes;
    };

    // 1. Precompute 14-row seam_table & 38 cond_tables (bit-identical to Dory2ModelHip::load!)
    const int max_l = cfg_.n_recurrent_loops;
    const int kmax = cfg_.loop_conditioning_max_loops;
    const int cond_dim = cfg_.loop_conditioning_hidden_size;
    const int H = cfg_.hidden_size;
    const int R = cfg_.loop_adapter_rank;
    const int total_rows = Dory2Config::total_loop_table_rows(max_l);

    const auto& lc_w0 = st.get("model.loop_conditioner.mlp.0.weight");
    const auto& lc_b0 = st.get("model.loop_conditioner.mlp.0.bias");
    const auto& lc_w2 = st.get("model.loop_conditioner.mlp.2.weight");
    const auto& lc_b2 = st.get("model.loop_conditioner.mlp.2.bias");

    std::vector<std::vector<float>> cond_vecs;
    std::vector<int> row_steps;
    for (int k = 1; k <= max_l; ++k) {
        float budget = static_cast<float>(std::min(k, kmax)) / static_cast<float>(kmax);
        for (int t = 0; t <= k; ++t) {
            float progress = (t < k) ? (static_cast<float>(t + 1) / static_cast<float>(k)) : 1.0f;
            auto emb_p = compute_sinusoidal_embedding(progress, cond_dim);
            auto emb_b = compute_sinusoidal_embedding(budget, cond_dim);
            std::vector<float> inp(2 * cond_dim);
            std::copy(emb_p.begin(), emb_p.end(), inp.begin());
            std::copy(emb_b.begin(), emb_b.end(), inp.begin() + cond_dim);
            auto h0 = host_lin_f32(inp, lc_w0, &lc_b0);
            for (float& v : h0) v = v / (1.0f + std::exp(-v)); // SiLU
            cond_vecs.push_back(host_lin_f32(h0, lc_w2, &lc_b2));
            row_steps.push_back(t);
        }
    }

    std::vector<float> seam_host(static_cast<size_t>(total_rows) * 4 * H, 0.0f);
    std::vector<std::vector<float>> layer_cond_hosts(cfg_.num_hidden_layers);
    const int n_cond_layers = cfg_.num_hidden_layers - cfg_.n_input_layers;
    const int n_threads = std::min(8, std::max(1, n_cond_layers));
    std::vector<std::thread> workers;
    for (int tid = 0; tid < n_threads; ++tid) {
        workers.emplace_back([&, tid]() {
            if (tid == 0) {
                auto es = host_batch_lin_f32(cond_vecs, st.get("model.loop_seam.entry_gamma.weight"),
                                             &st.get("model.loop_seam.entry_gamma.bias"));
                auto eb = host_batch_lin_f32(cond_vecs, st.get("model.loop_seam.entry_beta.weight"),
                                             &st.get("model.loop_seam.entry_beta.bias"));
                auto xg = host_batch_lin_f32(cond_vecs, st.get("model.loop_seam.exit_gate.weight"),
                                             &st.get("model.loop_seam.exit_gate.bias"));
                auto im = host_batch_lin_f32(cond_vecs, st.get("model.loop_seam.input_mix.weight"),
                                             &st.get("model.loop_seam.input_mix.bias"));
                for (int row = 0; row < total_rows; ++row) {
                    float prior = (row_steps[row] == 0) ? 1.0f : 0.0f;
                    float* dst = seam_host.data() + static_cast<size_t>(row) * 4 * H;
                    for (int d = 0; d < H; ++d) {
                        dst[d]         = 1.0f + es[row][d];
                        dst[H + d]     = eb[row][d];
                        dst[2 * H + d] = prior + xg[row][d];
                        dst[3 * H + d] = im[row][d];
                    }
                }
            }
            const int stride = 3 * H + R;
            for (int idx = tid; idx < n_cond_layers; idx += n_threads) {
                int i = cfg_.n_input_layers + idx;
                std::string lp = "model.layers." + std::to_string(i) + ".loop_conditioning.";
                auto sc = host_batch_lin_f32(cond_vecs, st.get(lp + "gamma_head.weight"), &st.get(lp + "gamma_head.bias"));
                auto sh = host_batch_lin_f32(cond_vecs, st.get(lp + "beta_head.weight"), &st.get(lp + "beta_head.bias"));
                auto gt = host_batch_lin_f32(cond_vecs, st.get(lp + "gate_head.weight"), &st.get(lp + "gate_head.bias"));
                auto ag = host_batch_lin_f32(cond_vecs, st.get(lp + "adapter_gate.weight"), &st.get(lp + "adapter_gate.bias"));
                auto& tbl = layer_cond_hosts[i];
                tbl.resize(static_cast<size_t>(total_rows) * stride, 0.0f);
                for (int row = 0; row < total_rows; ++row) {
                    float* dst = tbl.data() + static_cast<size_t>(row) * stride;
                    for (int d = 0; d < H; ++d) {
                        dst[d]         = 1.0f + sc[row][d];
                        dst[H + d]     = sh[row][d];
                        dst[2 * H + d] = 1.0f + gt[row][d];
                    }
                    for (int r = 0; r < R; ++r) dst[3 * H + r] = ag[row][r];
                }
            }
        });
    }

    // 2. Upload global weights (all native BF16!)
    upload_bf16("model.embed_tokens.weight", embed_w_);
    upload_bf16("model.norm_f.weight", norm_f_w_);
    upload_bf16("lm_head.weight", lm_head_w_);
    upload_bf16("model.loop_seam.entry_norm.weight", seam_entry_norm_w_);
    upload_bf16("model.state_update.proj.weight", state_proj_w_);
    upload_bf16("model.state_update.proj.bias", state_proj_b_);
    upload_bf16("model.state_update.base_alpha_raw", state_base_alpha_);

    // 3. Upload all 52 layers
    layers_.clear();
    layers_.resize(cfg_.num_hidden_layers);
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& lw = layers_[i];
        lw.type = cfg_.layer_types[i];
        std::string pfx = "model.layers." + std::to_string(i);
        upload_bf16(pfx + ".norm.weight", lw.norm_w);

        if (lw.type == LayerType::LinearAttention) {
            upload_concat_bf16({
                pfx + ".mixer.z_proj.weight",
                pfx + ".mixer.v_proj.weight",
                pfx + ".mixer.k_proj.weight",
                pfx + ".mixer.q_proj.weight",
                pfx + ".mixer.b_proj.weight",
                pfx + ".mixer.a_proj.weight",
            }, lw.in_proj_w);
            upload_bf16(pfx + ".mixer.conv1d.weight", lw.conv1d_w);
            upload_bf16(pfx + ".mixer.A_log", lw.A_log);
            upload_bf16(pfx + ".mixer.dt_bias", lw.dt_bias);
            upload_bf16(pfx + ".mixer.norm.weight", lw.gdp_norm_w);
            upload_bf16(pfx + ".mixer.out_proj.weight", lw.out_proj_w);
        } else if (lw.type == LayerType::FullAttention) {
            upload_concat_bf16({
                pfx + ".mixer.q_proj.weight",
                pfx + ".mixer.k_proj.weight",
                pfx + ".mixer.v_proj.weight",
            }, lw.qkv_proj_w);
            upload_bf16(pfx + ".mixer.o_proj.weight", lw.o_proj_w);
        } else {
            upload_bf16(pfx + ".mixer.up_proj.weight", lw.up_proj_w);
            upload_bf16(pfx + ".mixer.down_proj.weight", lw.down_proj_w);
        }

        if (i >= cfg_.n_input_layers) {
            lw.has_loop_cond = true;
            std::string lp = pfx + ".loop_conditioning.";
            upload_bf16(lp + "down_proj.weight", lw.cond_down_w);
            upload_bf16(lp + "up_proj.weight", lw.cond_up_w);
        }
    }

    for (auto& w : workers) w.join();
    seam_table_.upload(seam_host.data(), seam_host.size() * sizeof(float), stream_);
    base_vram_bytes_ += seam_table_.bytes;
    for (int i = cfg_.n_input_layers; i < cfg_.num_hidden_layers; ++i) {
        layers_[i].cond_table.upload(layer_cond_hosts[i].data(),
                                     layer_cond_hosts[i].size() * sizeof(float), stream_);
        base_vram_bytes_ += layers_[i].cond_table.bytes;
    }
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));
}

void Dory2Trainer::allocate_workspace() {
    ws_vram_bytes_ = 0;
    auto alloc = [&](DeviceBuffer& b, size_t nbytes) {
        b.allocate(nbytes);
        ws_vram_bytes_ += b.bytes;
    };

    const size_t M = static_cast<size_t>(max_tokens_);
    const size_t H = static_cast<size_t>(cfg_.hidden_size);
    const size_t R = static_cast<size_t>(cfg_.loop_adapter_rank);
    const size_t I = static_cast<size_t>(cfg_.intermediate_size);
    const size_t V = static_cast<size_t>(cfg_.vocab_size);
    const size_t qkv_dim = static_cast<size_t>((cfg_.num_attention_heads + 2 * cfg_.num_key_value_heads) * cfg_.head_dim);
    const size_t in_proj_dim = static_cast<size_t>(cfg_.gdp_in_proj_dim());
    const size_t conv_dim = static_cast<size_t>(cfg_.gdp_conv_dim());
    const size_t vdim = static_cast<size_t>(cfg_.gdp_value_dim());

    // Constant row_idx table [14, max_tokens]
    const int total_rows = Dory2Config::total_loop_table_rows(cfg_.n_recurrent_loops);
    std::vector<int32_t> h_crows(static_cast<size_t>(total_rows) * M);
    for (int r = 0; r < total_rows; ++r) {
        std::fill_n(h_crows.data() + static_cast<size_t>(r) * M, M, r);
    }
    d_const_rows_.upload(h_crows.data(), h_crows.size() * sizeof(int32_t), stream_);
    ws_vram_bytes_ += d_const_rows_.bytes;

    alloc(d_token_ids_, M * sizeof(int32_t));
    alloc(d_targets_, M * sizeof(int32_t));
    alloc(d_doc_ids_, M * sizeof(int32_t));
    alloc(d_tok_weights_, M * sizeof(float));
    alloc(d_tok_logp_, M * sizeof(float));
    alloc(d_tok_kl_, M * sizeof(float));
    alloc(d_valid_idx_, M * sizeof(int32_t));

    alloc(d_h_final_, M * H * sizeof(hip_bfloat16));
    alloc(d_h_ref_, M * H * sizeof(hip_bfloat16));
    alloc(d_dh_final_, M * H * sizeof(hip_bfloat16));
    alloc(d_h_pre_normf_, M * H * sizeof(hip_bfloat16));
    alloc(d_logits_chunk_, static_cast<size_t>(chunk_size_) * V * sizeof(hip_bfloat16));
    alloc(d_lm_compact_h_, M * H * sizeof(hip_bfloat16));
    alloc(d_lm_compact_dh_, M * H * sizeof(hip_bfloat16));
    alloc(d_lm_compact_ref_, M * H * sizeof(hip_bfloat16));

    // Layer-boundary checkpoints: 14 + max_loops * 24 + 14
    const int total_passes = cfg_.effective_layer_passes(max_loops_);
    ckpt_layer_h_in_.resize(total_passes);
    for (int p = 0; p < total_passes; ++p) alloc(ckpt_layer_h_in_[p], M * H * sizeof(hip_bfloat16));
    alloc(ckpt_input_h_, M * H * sizeof(hip_bfloat16));
    ckpt_loop_state_in_.resize(max_loops_);
    ckpt_loop_input_.resize(max_loops_);
    ckpt_loop_x_after_rec_.resize(max_loops_);
    for (int l = 0; l < max_loops_; ++l) {
        alloc(ckpt_loop_state_in_[l], M * H * sizeof(hip_bfloat16));
        alloc(ckpt_loop_input_[l], M * H * sizeof(hip_bfloat16));
        alloc(ckpt_loop_x_after_rec_[l], M * H * sizeof(hip_bfloat16));
    }

    // Shared per-layer scratch
    alloc(d_hidden_, M * H * sizeof(hip_bfloat16));
    alloc(d_state_, M * H * sizeof(hip_bfloat16));
    alloc(d_loop_input_, M * H * sizeof(hip_bfloat16));
    alloc(d_normed_, M * H * sizeof(hip_bfloat16));
    alloc(d_adapter_low_, M * R * sizeof(hip_bfloat16));
    alloc(d_mixer_out_, M * H * sizeof(hip_bfloat16));
    alloc(d_dh_cur_, M * H * sizeof(hip_bfloat16));
    alloc(d_dh_tmp_, M * H * sizeof(hip_bfloat16));
    alloc(d_dstate_in_, M * H * sizeof(hip_bfloat16));
    alloc(d_dinput_h_, M * H * sizeof(hip_bfloat16));
    alloc(d_dlg_, M * H * sizeof(hip_bfloat16));
    alloc(d_dloop_proj_, M * H * sizeof(hip_bfloat16));
    alloc(d_lora_mid_, M * static_cast<size_t>(std::max(1, lora_.rank())) * sizeof(hip_bfloat16));
    alloc(d_lora_dmid_, M * static_cast<size_t>(std::max(1, lora_.rank())) * sizeof(hip_bfloat16));

    // MLP scratch
    alloc(d_mlp_pre_, M * I * sizeof(hip_bfloat16));
    alloc(d_mlp_act_, M * I * sizeof(hip_bfloat16));
    alloc(d_mlp_grad_, M * I * sizeof(hip_bfloat16));

    // Full Attention scratch
    alloc(d_qkv_, M * qkv_dim * sizeof(hip_bfloat16));
    alloc(d_dqkv_, M * qkv_dim * sizeof(hip_bfloat16));
    alloc(d_attn_O_, M * H * sizeof(hip_bfloat16));
    alloc(d_attn_dO_, M * H * sizeof(hip_bfloat16));
    alloc(d_attn_LSE_, M * cfg_.num_attention_heads * sizeof(float));
    alloc(d_attn_Dvec_, M * cfg_.num_attention_heads * sizeof(float));

    // GDP scratch
    const size_t max_chunks = static_cast<size_t>((max_seq_ + kGdpBwdChunk - 1) / kGdpBwdChunk);
    alloc(d_gdp_in_proj_, M * in_proj_dim * sizeof(hip_bfloat16));
    alloc(d_gdp_din_proj_, M * in_proj_dim * sizeof(hip_bfloat16));
    alloc(d_gdp_conv_out_, M * conv_dim * sizeof(hip_bfloat16));
    alloc(d_gdp_dconv_out_, M * conv_dim * sizeof(hip_bfloat16));
    alloc(d_gdp_core_out_, M * vdim * sizeof(hip_bfloat16));
    alloc(d_gdp_dcore_, M * vdim * sizeof(hip_bfloat16));
    alloc(d_gdp_gnorm_out_, M * vdim * sizeof(hip_bfloat16));
    alloc(d_gdp_dgnorm_, M * vdim * sizeof(hip_bfloat16));
    alloc(d_gdp_s_ckpt_, static_cast<size_t>(max_bs_) * max_chunks * cfg_.linear_num_value_heads * 64 * 32 * sizeof(float));
    alloc(d_gdp_s_chunk_, static_cast<size_t>(max_bs_) * cfg_.linear_num_value_heads * kGdpBwdChunk * 64 * 32 * sizeof(float));
    alloc(d_gdp_dkq_, M * (cfg_.linear_num_householder + 1) * cfg_.linear_num_value_heads * 64 * sizeof(hip_bfloat16));

    D2S_HIP_CHECK(hipStreamSynchronize(stream_));
}

void Dory2Trainer::linear_lora_fwd(const hip_bfloat16* x, const hip_bfloat16* w_base,
                                   const TrainLoraPair& lp, bool enable_lora,
                                   hip_bfloat16* y, int M, int N, int K) {
    blas_.forward_tn(x, w_base, y, M, N, K, 1.0f, 0.0f, stream_);
    if (enable_lora && lp.valid()) {
        // mid[M, r] = x[M, K] @ A[r, K]^T
        blas_.forward_tn(x, lp.A_bf16, d_lora_mid_.as<hip_bfloat16>(), M, lp.rank, K, 1.0f, 0.0f, stream_);
        // y[M, N] += scale * mid[M, r] @ B[N, r]^T
        blas_.forward_tn(d_lora_mid_.as<hip_bfloat16>(), lp.B_bf16, y, M, N, lp.rank, lp.scale, 1.0f, stream_);
    }
}

void Dory2Trainer::linear_lora_bwd(const hip_bfloat16* dy, const hip_bfloat16* x,
                                   const hip_bfloat16* w_base, const TrainLoraPair& lp,
                                   hip_bfloat16* dx, int M, int N, int K, bool accum_dx) {
    // 1. Base dX = dy @ W_base (+ accum if requested)
    blas_.backward_dx(dy, w_base, dx, M, N, K, 1.0f, accum_dx ? 1.0f : 0.0f, stream_);

    if (lp.valid()) {
        // 2. Recompute mid[M, r] = x @ A^T
        blas_.forward_tn(x, lp.A_bf16, d_lora_mid_.as<hip_bfloat16>(), M, lp.rank, K, 1.0f, 0.0f, stream_);
        // 3. dB[N, r] += scale * dy^T @ mid
        blas_.backward_dw_f32(dy, d_lora_mid_.as<hip_bfloat16>(), lp.dB_f32, M, N, lp.rank, lp.scale, 1.0f, stream_);
        // 4. dMid[M, r] = scale * dy @ B
        blas_.backward_dx(dy, lp.B_bf16, d_lora_dmid_.as<hip_bfloat16>(), M, N, lp.rank, lp.scale, 0.0f, stream_);
        // 5. dA[r, K] += dMid^T @ x
        blas_.backward_dw_f32(d_lora_dmid_.as<hip_bfloat16>(), x, lp.dA_f32, M, lp.rank, K, 1.0f, 1.0f, stream_);
        // 6. dX += dMid @ A
        blas_.backward_dx(d_lora_dmid_.as<hip_bfloat16>(), lp.A_bf16, dx, M, lp.rank, K, 1.0f, 1.0f, stream_);
    }
}

void Dory2Trainer::forward_layer(int layer_idx, int row_idx, int B, int S,
                                 hip_bfloat16* hidden, bool enable_lora, bool has_doc_ids) {
    const auto& lw = layers_[layer_idx];
    const auto& ll = lora_.layer(layer_idx);
    const int M = B * S;
    const int H = cfg_.hidden_size;
    const int R = cfg_.loop_adapter_rank;
    const int table_stride = 3 * H + R;
    const int32_t* d_rows = lw.has_loop_cond
        ? (d_const_rows_.as<int32_t>() + static_cast<size_t>(row_idx) * max_tokens_)
        : nullptr;
    const int32_t* d_docs = has_doc_ids ? d_doc_ids_.as<int32_t>() : nullptr;

    // 1. Pre-norm (+ Loop FiLM + Low-Rank Adapter)
    if (lw.has_loop_cond) {
        launch_rmsnorm_film_bf16(hidden, lw.norm_w.as<hip_bfloat16>(),
                                 lw.cond_table.as<float>(), d_rows,
                                 d_normed_.as<hip_bfloat16>(),
                                 M, H, table_stride, cfg_.rms_norm_eps, stream_);
        if (R > 0) {
            blas_.forward_tn(d_normed_.as<hip_bfloat16>(), lw.cond_down_w.as<hip_bfloat16>(),
                             d_adapter_low_.as<hip_bfloat16>(), M, R, H, 1.0f, 0.0f, stream_);
            launch_train_adapter_gate_mul_uniform_bf16(d_adapter_low_.as<hip_bfloat16>(),
                                                       lw.cond_table.as<float>(), row_idx, table_stride, H,
                                                       M, R, stream_);
            blas_.forward_tn(d_adapter_low_.as<hip_bfloat16>(), lw.cond_up_w.as<hip_bfloat16>(),
                             d_normed_.as<hip_bfloat16>(), M, H, R, 1.0f, 1.0f, stream_);
        }
    } else {
        launch_rmsnorm_bf16(hidden, lw.norm_w.as<hip_bfloat16>(),
                            d_normed_.as<hip_bfloat16>(), M, H, cfg_.rms_norm_eps, stream_);
    }

    // 2. Mixer
    if (lw.type == LayerType::LinearAttention) {
        const int in_proj_dim = cfg_.gdp_in_proj_dim();
        const int vdim = cfg_.gdp_value_dim();
        const int conv_dim = cfg_.gdp_conv_dim();
        const int b_off = vdim + conv_dim;
        const int a_off = b_off + cfg_.linear_num_householder * cfg_.linear_num_value_heads;
        const int group_size = vdim / cfg_.linear_num_key_heads;

        linear_lora_fwd(d_normed_.as<hip_bfloat16>(), lw.in_proj_w.as<hip_bfloat16>(),
                        ll.in_proj, enable_lora, d_gdp_in_proj_.as<hip_bfloat16>(), M, in_proj_dim, H);
        launch_train_gdp_conv1d_silu_fwd_bf16(d_gdp_in_proj_.as<hip_bfloat16>(), in_proj_dim, vdim,
                                              lw.conv1d_w.as<hip_bfloat16>(),
                                              d_gdp_conv_out_.as<hip_bfloat16>(),
                                              d_docs, B, S, conv_dim, stream_);
        launch_train_gdp_core_fwd_bf16(d_gdp_conv_out_.as<hip_bfloat16>(),
                                       d_gdp_in_proj_.as<hip_bfloat16>(), in_proj_dim, b_off, a_off,
                                       lw.A_log.as<hip_bfloat16>(), lw.dt_bias.as<hip_bfloat16>(),
                                       d_gdp_core_out_.as<hip_bfloat16>(), nullptr,
                                       d_docs, B, S, cfg_.linear_num_value_heads,
                                       cfg_.linear_num_key_heads, cfg_.linear_num_householder, stream_);
        launch_gdp_gated_group_rmsnorm(d_gdp_core_out_.as<hip_bfloat16>(),
                                       d_gdp_in_proj_.as<hip_bfloat16>(), in_proj_dim,
                                       lw.gdp_norm_w.as<hip_bfloat16>(),
                                       d_gdp_gnorm_out_.as<hip_bfloat16>(),
                                       M, vdim, group_size, cfg_.rms_norm_eps, stream_);
        linear_lora_fwd(d_gdp_gnorm_out_.as<hip_bfloat16>(), lw.out_proj_w.as<hip_bfloat16>(),
                        ll.out_proj, enable_lora, d_mixer_out_.as<hip_bfloat16>(), M, H, vdim);
    } else if (lw.type == LayerType::FullAttention) {
        const int q_dim = cfg_.num_attention_heads * cfg_.head_dim;
        const int qkv_dim = q_dim + 2 * cfg_.num_key_value_heads * cfg_.head_dim;

        linear_lora_fwd(d_normed_.as<hip_bfloat16>(), lw.qkv_proj_w.as<hip_bfloat16>(),
                        ll.qkv_proj, enable_lora, d_qkv_.as<hip_bfloat16>(), M, qkv_dim, H);
        launch_train_nope_gqa_fa2_fwd_bf16(d_qkv_.as<hip_bfloat16>(), qkv_dim,
                                           d_attn_O_.as<hip_bfloat16>(), d_attn_LSE_.as<float>(),
                                           d_docs, B, S, cfg_.num_attention_heads,
                                           cfg_.num_key_value_heads, stream_);
        linear_lora_fwd(d_attn_O_.as<hip_bfloat16>(), lw.o_proj_w.as<hip_bfloat16>(),
                        ll.o_proj, enable_lora, d_mixer_out_.as<hip_bfloat16>(), M, H, q_dim);
    } else {
        const int inter = cfg_.intermediate_size;
        linear_lora_fwd(d_normed_.as<hip_bfloat16>(), lw.up_proj_w.as<hip_bfloat16>(),
                        ll.up_proj, enable_lora, d_mlp_pre_.as<hip_bfloat16>(), M, inter, H);
        launch_relu2_inplace_bf16(d_mlp_pre_.as<hip_bfloat16>(), static_cast<size_t>(M) * inter, stream_);
        linear_lora_fwd(d_mlp_pre_.as<hip_bfloat16>(), lw.down_proj_w.as<hip_bfloat16>(),
                        ll.down_proj, enable_lora, d_mixer_out_.as<hip_bfloat16>(), M, H, inter);
    }

    // 3. Residual add (+ optional branch gate)
    launch_residual_add_bf16(hidden, d_mixer_out_.as<hip_bfloat16>(),
                             lw.has_loop_cond ? lw.cond_table.as<float>() : nullptr,
                             d_rows, M, H, table_stride, stream_);
}

void Dory2Trainer::backward_layer(int layer_idx, int row_idx, int B, int S,
                                  const hip_bfloat16* h_in_ckpt, hip_bfloat16* d_h_cur,
                                  bool has_doc_ids) {
    const auto& lw = layers_[layer_idx];
    const auto& ll = lora_.layer(layer_idx);
    const int M = B * S;
    const int H = cfg_.hidden_size;
    const int R = cfg_.loop_adapter_rank;
    const int table_stride = 3 * H + R;
    const int32_t* d_rows = lw.has_loop_cond
        ? (d_const_rows_.as<int32_t>() + static_cast<size_t>(row_idx) * max_tokens_)
        : nullptr;
    const int32_t* d_docs = has_doc_ids ? d_doc_ids_.as<int32_t>() : nullptr;

    // 1. Recompute pre-norm (+ FiLM + Low-Rank Adapter) from h_in_ckpt -> d_normed_
    if (lw.has_loop_cond) {
        launch_rmsnorm_film_bf16(h_in_ckpt, lw.norm_w.as<hip_bfloat16>(),
                                 lw.cond_table.as<float>(), d_rows,
                                 d_normed_.as<hip_bfloat16>(),
                                 M, H, table_stride, cfg_.rms_norm_eps, stream_);
        if (R > 0) {
            blas_.forward_tn(d_normed_.as<hip_bfloat16>(), lw.cond_down_w.as<hip_bfloat16>(),
                             d_adapter_low_.as<hip_bfloat16>(), M, R, H, 1.0f, 0.0f, stream_);
            launch_train_adapter_gate_mul_uniform_bf16(d_adapter_low_.as<hip_bfloat16>(),
                                                       lw.cond_table.as<float>(), row_idx, table_stride, H,
                                                       M, R, stream_);
            blas_.forward_tn(d_adapter_low_.as<hip_bfloat16>(), lw.cond_up_w.as<hip_bfloat16>(),
                             d_normed_.as<hip_bfloat16>(), M, H, R, 1.0f, 1.0f, stream_);
        }
    } else {
        launch_rmsnorm_bf16(h_in_ckpt, lw.norm_w.as<hip_bfloat16>(),
                            d_normed_.as<hip_bfloat16>(), M, H, cfg_.rms_norm_eps, stream_);
    }

    // 2. Branch gate backward: d_mixer_out_ = d_h_cur * gate (d_h_cur stays as skip residual grad!)
    launch_train_branch_gate_bwd_bf16(d_h_cur, lw.has_loop_cond ? lw.cond_table.as<float>() : nullptr,
                                      row_idx, table_stride, d_mixer_out_.as<hip_bfloat16>(),
                                      M, H, stream_);

    // 3. Mixer Recompute + Exact Backward -> d_dh_tmp_ = dL/d(d_normed_)
    auto tick = [&]() {
        if (prof_bwd_) D2S_HIP_CHECK(hipStreamSynchronize(stream_));
        return std::chrono::steady_clock::now();
    };
    if (lw.type == LayerType::LinearAttention) {
        const int in_proj_dim = cfg_.gdp_in_proj_dim();
        const int vdim = cfg_.gdp_value_dim();
        const int conv_dim = cfg_.gdp_conv_dim();
        const int b_off = vdim + conv_dim;
        const int a_off = b_off + cfg_.linear_num_householder * cfg_.linear_num_value_heads;
        const int group_size = vdim / cfg_.linear_num_key_heads;

        auto t0 = tick();
        linear_lora_fwd(d_normed_.as<hip_bfloat16>(), lw.in_proj_w.as<hip_bfloat16>(),
                        ll.in_proj, true, d_gdp_in_proj_.as<hip_bfloat16>(), M, in_proj_dim, H);
        launch_train_gdp_conv1d_silu_fwd_bf16(d_gdp_in_proj_.as<hip_bfloat16>(), in_proj_dim, vdim,
                                              lw.conv1d_w.as<hip_bfloat16>(),
                                              d_gdp_conv_out_.as<hip_bfloat16>(),
                                              d_docs, B, S, conv_dim, stream_);
        launch_train_gdp_core_fwd_bf16(d_gdp_conv_out_.as<hip_bfloat16>(),
                                       d_gdp_in_proj_.as<hip_bfloat16>(), in_proj_dim, b_off, a_off,
                                       lw.A_log.as<hip_bfloat16>(), lw.dt_bias.as<hip_bfloat16>(),
                                       d_gdp_core_out_.as<hip_bfloat16>(), d_gdp_s_ckpt_.as<float>(),
                                       d_docs, B, S, cfg_.linear_num_value_heads,
                                       cfg_.linear_num_key_heads, cfg_.linear_num_householder, stream_);
        launch_gdp_gated_group_rmsnorm(d_gdp_core_out_.as<hip_bfloat16>(),
                                       d_gdp_in_proj_.as<hip_bfloat16>(), in_proj_dim,
                                       lw.gdp_norm_w.as<hip_bfloat16>(),
                                       d_gdp_gnorm_out_.as<hip_bfloat16>(),
                                       M, vdim, group_size, cfg_.rms_norm_eps, stream_);
        auto t1 = tick();
        if (prof_bwd_) prof_gdp_recomp_ms_ += elapsed_ms(t0);

        // out_proj bwd
        linear_lora_bwd(d_mixer_out_.as<hip_bfloat16>(), d_gdp_gnorm_out_.as<hip_bfloat16>(),
                        lw.out_proj_w.as<hip_bfloat16>(), ll.out_proj,
                        d_gdp_dgnorm_.as<hip_bfloat16>(), M, H, vdim, false);
        // gated group rmsnorm bwd (writes d_z to d_gdp_din_proj_[:, 0..3072))
        launch_train_gdp_gated_group_rmsnorm_bwd_bf16(
            d_gdp_dgnorm_.as<hip_bfloat16>(), d_gdp_core_out_.as<hip_bfloat16>(),
            d_gdp_in_proj_.as<hip_bfloat16>(), in_proj_dim, lw.gdp_norm_w.as<hip_bfloat16>(),
            d_gdp_dcore_.as<hip_bfloat16>(), d_gdp_din_proj_.as<hip_bfloat16>(),
            M, vdim, group_size, cfg_.rms_norm_eps, stream_);
        auto t2 = tick();
        if (prof_bwd_) prof_gdp_other_bwd_ms_ += elapsed_ms(t1);
        // GDP core exact reverse-time bwd (writes d_conv_out + d_b, d_a into d_gdp_din_proj_)
        launch_train_gdp_core_bwd_bf16(
            d_gdp_dcore_.as<hip_bfloat16>(), d_gdp_conv_out_.as<hip_bfloat16>(),
            d_gdp_in_proj_.as<hip_bfloat16>(), in_proj_dim, b_off, a_off,
            lw.A_log.as<hip_bfloat16>(), lw.dt_bias.as<hip_bfloat16>(),
            d_gdp_s_ckpt_.as<float>(), d_gdp_s_chunk_.as<float>(), d_gdp_dkq_.as<hip_bfloat16>(),
            d_gdp_dconv_out_.as<hip_bfloat16>(), d_gdp_din_proj_.as<hip_bfloat16>(),
            d_docs, B, S, cfg_.linear_num_value_heads,
            cfg_.linear_num_key_heads, cfg_.linear_num_householder, stream_);
        auto t3 = tick();
        if (prof_bwd_) prof_gdp_core_bwd_ms_ += elapsed_ms(t2);
        // conv1d + SiLU bwd (writes d_conv_in into d_gdp_din_proj_[:, 3072..14336))
        launch_train_gdp_conv1d_silu_bwd_bf16(
            d_gdp_dconv_out_.as<hip_bfloat16>(), d_gdp_in_proj_.as<hip_bfloat16>(),
            in_proj_dim, vdim, lw.conv1d_w.as<hip_bfloat16>(),
            d_gdp_din_proj_.as<hip_bfloat16>(), d_docs, B, S, conv_dim, stream_);
        // in_proj bwd
        linear_lora_bwd(d_gdp_din_proj_.as<hip_bfloat16>(), d_normed_.as<hip_bfloat16>(),
                        lw.in_proj_w.as<hip_bfloat16>(), ll.in_proj,
                        d_dh_tmp_.as<hip_bfloat16>(), M, in_proj_dim, H, false);
        if (prof_bwd_) {
            (void)tick();
            prof_gdp_other_bwd_ms_ += elapsed_ms(t3);
        }
    } else if (lw.type == LayerType::FullAttention) {
        auto t0 = tick();
        const int q_dim = cfg_.num_attention_heads * cfg_.head_dim;
        const int qkv_dim = q_dim + 2 * cfg_.num_key_value_heads * cfg_.head_dim;

        linear_lora_fwd(d_normed_.as<hip_bfloat16>(), lw.qkv_proj_w.as<hip_bfloat16>(),
                        ll.qkv_proj, true, d_qkv_.as<hip_bfloat16>(), M, qkv_dim, H);
        launch_train_nope_gqa_fa2_fwd_bf16(d_qkv_.as<hip_bfloat16>(), qkv_dim,
                                           d_attn_O_.as<hip_bfloat16>(), d_attn_LSE_.as<float>(),
                                           d_docs, B, S, cfg_.num_attention_heads,
                                           cfg_.num_key_value_heads, stream_);
        linear_lora_bwd(d_mixer_out_.as<hip_bfloat16>(), d_attn_O_.as<hip_bfloat16>(),
                        lw.o_proj_w.as<hip_bfloat16>(), ll.o_proj,
                        d_attn_dO_.as<hip_bfloat16>(), M, H, q_dim, false);
        launch_train_nope_gqa_fa2_bwd_bf16(d_qkv_.as<hip_bfloat16>(), qkv_dim,
                                           d_attn_O_.as<hip_bfloat16>(), d_attn_dO_.as<hip_bfloat16>(),
                                           d_attn_LSE_.as<float>(), d_attn_Dvec_.as<float>(),
                                           d_dqkv_.as<hip_bfloat16>(), d_docs,
                                           B, S, cfg_.num_attention_heads,
                                           cfg_.num_key_value_heads, stream_);
        linear_lora_bwd(d_dqkv_.as<hip_bfloat16>(), d_normed_.as<hip_bfloat16>(),
                        lw.qkv_proj_w.as<hip_bfloat16>(), ll.qkv_proj,
                        d_dh_tmp_.as<hip_bfloat16>(), M, qkv_dim, H, false);
        if (prof_bwd_) { (void)tick(); prof_attn_bwd_ms_ += elapsed_ms(t0); }
    } else {
        auto t0 = tick();
        const int inter = cfg_.intermediate_size;
        const size_t n_inter = static_cast<size_t>(M) * inter;
        linear_lora_fwd(d_normed_.as<hip_bfloat16>(), lw.up_proj_w.as<hip_bfloat16>(),
                        ll.up_proj, true, d_mlp_pre_.as<hip_bfloat16>(), M, inter, H);
        D2S_HIP_CHECK(hipMemcpyAsync(d_mlp_act_.ptr, d_mlp_pre_.ptr,
                                     n_inter * sizeof(hip_bfloat16), hipMemcpyDeviceToDevice, stream_));
        launch_relu2_inplace_bf16(d_mlp_act_.as<hip_bfloat16>(), n_inter, stream_);
        linear_lora_bwd(d_mixer_out_.as<hip_bfloat16>(), d_mlp_act_.as<hip_bfloat16>(),
                        lw.down_proj_w.as<hip_bfloat16>(), ll.down_proj,
                        d_mlp_grad_.as<hip_bfloat16>(), M, H, inter, false);
        launch_train_relu2_bwd_bf16(d_mlp_grad_.as<hip_bfloat16>(), d_mlp_pre_.as<hip_bfloat16>(),
                                    d_mlp_grad_.as<hip_bfloat16>(), n_inter, stream_);
        linear_lora_bwd(d_mlp_grad_.as<hip_bfloat16>(), d_normed_.as<hip_bfloat16>(),
                        lw.up_proj_w.as<hip_bfloat16>(), ll.up_proj,
                        d_dh_tmp_.as<hip_bfloat16>(), M, inter, H, false);
        if (prof_bwd_) { (void)tick(); prof_mlp_bwd_ms_ += elapsed_ms(t0); }
    }

    // 4. Loop Adapter + Pre-Norm backward, accumulating into d_h_cur!
    if (lw.has_loop_cond && R > 0) {
        blas_.backward_dx(d_dh_tmp_.as<hip_bfloat16>(), lw.cond_up_w.as<hip_bfloat16>(),
                          d_adapter_low_.as<hip_bfloat16>(), M, H, R, 1.0f, 0.0f, stream_);
        launch_train_adapter_gate_mul_uniform_bf16(d_adapter_low_.as<hip_bfloat16>(),
                                                   lw.cond_table.as<float>(), row_idx, table_stride, H,
                                                   M, R, stream_);
        blas_.backward_dx(d_adapter_low_.as<hip_bfloat16>(), lw.cond_down_w.as<hip_bfloat16>(),
                          d_dh_tmp_.as<hip_bfloat16>(), M, R, H, 1.0f, 1.0f, stream_);
    }

    launch_train_rmsnorm_film_bwd_bf16(d_dh_tmp_.as<hip_bfloat16>(), h_in_ckpt,
                                       lw.norm_w.as<hip_bfloat16>(),
                                       lw.has_loop_cond ? lw.cond_table.as<float>() : nullptr,
                                       row_idx, table_stride, d_h_cur,
                                       M, H, cfg_.rms_norm_eps, /*accum_dx=*/true, stream_);
}

void Dory2Trainer::forward(const int32_t* h_token_ids, int B, int S, int K,
                           bool enable_lora, bool save_ckpt,
                           hip_bfloat16* out_h_final_bf16,
                           const int32_t* h_doc_ids) {
    const int M = B * S;
    if (M > max_tokens_ || B > max_bs_ || S > max_seq_ || K > max_loops_) {
        throw std::runtime_error("Dory2Trainer::forward: exceeds allocated (max_bs, max_seq, max_loops)");
    }
    const int H = cfg_.hidden_size;
    const size_t h_bytes = static_cast<size_t>(M) * H * sizeof(hip_bfloat16);
    const bool has_doc_ids = (h_doc_ids != nullptr);

    d_token_ids_.upload(h_token_ids, static_cast<size_t>(M) * sizeof(int32_t), stream_);
    if (has_doc_ids) {
        d_doc_ids_.upload(h_doc_ids, static_cast<size_t>(M) * sizeof(int32_t), stream_);
    }

    // Embedding lookup
    launch_embed_lookup_bf16(embed_w_.as<hip_bfloat16>(), d_token_ids_.as<int32_t>(),
                             d_hidden_.as<hip_bfloat16>(), M, H, stream_);

    int pass_idx = 0;

    // Stage 1: Input Block (0..13)
    for (int i = 0; i < cfg_.n_input_layers; ++i) {
        if (save_ckpt) {
            D2S_HIP_CHECK(hipMemcpyAsync(ckpt_layer_h_in_[pass_idx].ptr, d_hidden_.ptr,
                                         h_bytes, hipMemcpyDeviceToDevice, stream_));
        }
        forward_layer(i, 0, B, S, d_hidden_.as<hip_bfloat16>(), enable_lora, has_doc_ids);
        ++pass_idx;
    }

    // input_h = hidden, state = hidden (exact match to Dory2ModelHip!)
    if (save_ckpt) {
        D2S_HIP_CHECK(hipMemcpyAsync(ckpt_input_h_.ptr, d_hidden_.ptr, h_bytes, hipMemcpyDeviceToDevice, stream_));
    }
    D2S_HIP_CHECK(hipMemcpyAsync(d_state_.ptr, d_hidden_.ptr, h_bytes, hipMemcpyDeviceToDevice, stream_));
    // Keep input_h in ckpt_input_h_ (even when save_ckpt==false, reuse ckpt_input_h_ as scratch!)
    if (!save_ckpt) {
        D2S_HIP_CHECK(hipMemcpyAsync(ckpt_input_h_.ptr, d_hidden_.ptr, h_bytes, hipMemcpyDeviceToDevice, stream_));
    }

    // Stage 2: Recurrent Block (14..37) x K
    const int rec_begin = cfg_.n_input_layers;
    const int rec_end = rec_begin + cfg_.n_recurrent_layers;
    for (int loop = 0; loop < K; ++loop) {
        const int row_idx = Dory2Config::loop_table_row(K, loop);
        if (save_ckpt) {
            D2S_HIP_CHECK(hipMemcpyAsync(ckpt_loop_state_in_[loop].ptr, d_state_.ptr,
                                         h_bytes, hipMemcpyDeviceToDevice, stream_));
        }
        launch_train_loop_entry_seam_fwd_bf16(d_state_.as<hip_bfloat16>(),
                                              ckpt_input_h_.as<hip_bfloat16>(),
                                              seam_entry_norm_w_.as<hip_bfloat16>(),
                                              seam_table_.as<float>(), row_idx,
                                              d_loop_input_.as<hip_bfloat16>(),
                                              d_hidden_.as<hip_bfloat16>(),
                                              M, H, cfg_.rms_norm_eps, loop, stream_);
        if (save_ckpt) {
            D2S_HIP_CHECK(hipMemcpyAsync(ckpt_loop_input_[loop].ptr, d_loop_input_.ptr,
                                         h_bytes, hipMemcpyDeviceToDevice, stream_));
        }

        for (int i = rec_begin; i < rec_end; ++i) {
            if (save_ckpt) {
                D2S_HIP_CHECK(hipMemcpyAsync(ckpt_layer_h_in_[pass_idx].ptr, d_hidden_.ptr,
                                             h_bytes, hipMemcpyDeviceToDevice, stream_));
            }
            forward_layer(i, row_idx, B, S, d_hidden_.as<hip_bfloat16>(), enable_lora, has_doc_ids);
            ++pass_idx;
        }

        if (save_ckpt) {
            D2S_HIP_CHECK(hipMemcpyAsync(ckpt_loop_x_after_rec_[loop].ptr, d_hidden_.ptr,
                                         h_bytes, hipMemcpyDeviceToDevice, stream_));
        }
        // state_update proj(loop_input) + bias
        blas_.forward_tn(d_loop_input_.as<hip_bfloat16>(), state_proj_w_.as<hip_bfloat16>(),
                         d_mixer_out_.as<hip_bfloat16>(), M, H, H, 1.0f, 0.0f, stream_);
        launch_add_bias_bf16(d_mixer_out_.as<hip_bfloat16>(), state_proj_b_.as<hip_bfloat16>(),
                             M, H, stream_);
        launch_train_state_update_exit_fwd_bf16(d_state_.as<hip_bfloat16>(),
                                                d_hidden_.as<hip_bfloat16>(),
                                                d_mixer_out_.as<hip_bfloat16>(),
                                                state_base_alpha_.as<hip_bfloat16>(),
                                                seam_table_.as<float>(), row_idx,
                                                d_state_.as<hip_bfloat16>(),
                                                M, H, stream_);
    }

    // Stage 3: Output Block (38..51)
    const int out_row = Dory2Config::loop_table_row(K, K);
    for (int i = rec_end; i < cfg_.num_hidden_layers; ++i) {
        if (save_ckpt) {
            D2S_HIP_CHECK(hipMemcpyAsync(ckpt_layer_h_in_[pass_idx].ptr, d_state_.ptr,
                                         h_bytes, hipMemcpyDeviceToDevice, stream_));
        }
        forward_layer(i, out_row, B, S, d_state_.as<hip_bfloat16>(), enable_lora, has_doc_ids);
        ++pass_idx;
    }

    if (save_ckpt) {
        D2S_HIP_CHECK(hipMemcpyAsync(d_h_pre_normf_.ptr, d_state_.ptr, h_bytes, hipMemcpyDeviceToDevice, stream_));
    }
    launch_rmsnorm_bf16(d_state_.as<hip_bfloat16>(), norm_f_w_.as<hip_bfloat16>(),
                        out_h_final_bf16, M, H, cfg_.rms_norm_eps, stream_);
}

void Dory2Trainer::backward_all_layers(int B, int S, int K, bool has_doc_ids, TrainTcpAllReduce* dp) {
    const int M = B * S;
    const int H = cfg_.hidden_size;
    const size_t h_bytes = static_cast<size_t>(M) * H * sizeof(hip_bfloat16);
    const int rec_begin = cfg_.n_input_layers;
    const int rec_end = rec_begin + cfg_.n_recurrent_layers;
    const int min_l = lora_.min_trainable_layer();
    if (prof_bwd_) {
        prof_gdp_recomp_ms_ = prof_gdp_core_bwd_ms_ = prof_gdp_other_bwd_ms_ = 0.0;
        prof_attn_bwd_ms_ = prof_mlp_bwd_ms_ = 0.0;
    }

    // 1. Final RMSNorm backward: d_dh_final_ -> d_dh_cur_
    launch_train_rmsnorm_film_bwd_bf16(d_dh_final_.as<hip_bfloat16>(),
                                       d_h_pre_normf_.as<hip_bfloat16>(),
                                       norm_f_w_.as<hip_bfloat16>(),
                                       nullptr, 0, 0,
                                       d_dh_cur_.as<hip_bfloat16>(),
                                       M, H, cfg_.rms_norm_eps, /*accum_dx=*/false, stream_);

    // 2. Output Block backward (layers 51 down to 38)
    const int out_row = Dory2Config::loop_table_row(K, K);
    int pass_idx = cfg_.effective_layer_passes(K) - 1;
    for (int i = cfg_.num_hidden_layers - 1; i >= rec_end; --i) {
        backward_layer(i, out_row, B, S, ckpt_layer_h_in_[pass_idx].as<hip_bfloat16>(),
                       d_dh_cur_.as<hip_bfloat16>(), has_doc_ids);
        --pass_idx;
        if (dp && dp->active() && lora_.layer_grad_count(i) > 0) {
            dp->enqueue_async_slice(lora_.grad_buf() + lora_.layer_grad_offset(i),
                                    lora_.layer_grad_count(i), stream_);
        }
    }

    if (min_l >= rec_end) return;

    // 3. Recurrent Block BPTT backward (loop = K-1 down to 0)
    //    d_dh_cur_ holds dL/d(state_out) at loop = K-1; d_dinput_h_ accumulates across all K loops!
    D2S_HIP_CHECK(hipMemsetAsync(d_dinput_h_.ptr, 0, h_bytes, stream_));

    for (int loop = K - 1; loop >= 0; --loop) {
        const int row_idx = Dory2Config::loop_table_row(K, loop);

        // (a) Recompute proj_logits = state_proj(ckpt_loop_input_[loop]) + bias
        blas_.forward_tn(ckpt_loop_input_[loop].as<hip_bfloat16>(), state_proj_w_.as<hip_bfloat16>(),
                         d_mixer_out_.as<hip_bfloat16>(), M, H, H, 1.0f, 0.0f, stream_);
        launch_add_bias_bf16(d_mixer_out_.as<hip_bfloat16>(), state_proj_b_.as<hip_bfloat16>(),
                             M, H, stream_);

        // (b) State Update + Exit Seam backward:
        //     d_dh_tmp_    = d_x (enters L37 backward!)
        //     d_dstate_in_ = d_state_in_direct
        //     d_dlg_       = d_proj_logits
        launch_train_state_update_exit_bwd_bf16(
            d_dh_cur_.as<hip_bfloat16>(),
            ckpt_loop_state_in_[loop].as<hip_bfloat16>(),
            ckpt_loop_x_after_rec_[loop].as<hip_bfloat16>(),
            d_mixer_out_.as<hip_bfloat16>(),
            state_base_alpha_.as<hip_bfloat16>(),
            seam_table_.as<float>(), row_idx,
            d_dh_tmp_.as<hip_bfloat16>(),
            d_dstate_in_.as<hip_bfloat16>(),
            d_dlg_.as<hip_bfloat16>(),
            M, H, stream_);

        // (c) d_loop_input_from_proj = d_dlg_ @ W_state_proj
        blas_.backward_dx(d_dlg_.as<hip_bfloat16>(), state_proj_w_.as<hip_bfloat16>(),
                          d_dloop_proj_.as<hip_bfloat16>(), M, H, H, 1.0f, 0.0f, stream_);

        // (d) Recurrent layers 37 down to 14 backward (d_dh_cur_ = d_x_after_rec)
        D2S_HIP_CHECK(hipMemcpyAsync(d_dh_cur_.ptr, d_dh_tmp_.ptr, h_bytes, hipMemcpyDeviceToDevice, stream_));
        for (int i = rec_end - 1; i >= rec_begin; --i) {
            backward_layer(i, row_idx, B, S, ckpt_layer_h_in_[pass_idx].as<hip_bfloat16>(),
                           d_dh_cur_.as<hip_bfloat16>(), has_doc_ids);
            --pass_idx;
            // For recurrent layers, grads accumulate across all K loops -> only AllReduce on final loop == 0!
            if (loop == 0 && dp && dp->active() && lora_.layer_grad_count(i) > 0) {
                dp->enqueue_async_slice(lora_.grad_buf() + lora_.layer_grad_offset(i),
                                        lora_.layer_grad_count(i), stream_);
            }
        }

        // (e) Loop Entry Seam backward:
        //     Accumulates into d_dstate_in_ and d_dinput_h_
        launch_train_loop_entry_seam_bwd_bf16(
            d_dh_cur_.as<hip_bfloat16>(),
            d_dloop_proj_.as<hip_bfloat16>(),
            ckpt_loop_input_[loop].as<hip_bfloat16>(),
            seam_entry_norm_w_.as<hip_bfloat16>(),
            seam_table_.as<float>(), row_idx,
            d_dstate_in_.as<hip_bfloat16>(),
            d_dinput_h_.as<hip_bfloat16>(),
            M, H, cfg_.rms_norm_eps, loop, stream_);

        // Next (earlier) loop receives d_dstate_in_ as its d_state_out!
        D2S_HIP_CHECK(hipMemcpyAsync(d_dh_cur_.ptr, d_dstate_in_.ptr, h_bytes, hipMemcpyDeviceToDevice, stream_));
    }

    if (min_l >= rec_begin) return;

    // 4. Merge d_state_0 + d_input_h -> d_hidden_after_L13!
    launch_train_add_bf16(d_dh_cur_.as<hip_bfloat16>(), d_dinput_h_.as<hip_bfloat16>(),
                          static_cast<size_t>(M) * H, 1.0f, stream_);

    // 5. Input Block backward (layers 13 down to min_trainable_layer)
    for (int i = rec_begin - 1; i >= min_l; --i) {
        backward_layer(i, 0, B, S, ckpt_layer_h_in_[pass_idx].as<hip_bfloat16>(),
                       d_dh_cur_.as<hip_bfloat16>(), has_doc_ids);
        --pass_idx;
        if (dp && dp->active() && lora_.layer_grad_count(i) > 0) {
            dp->enqueue_async_slice(lora_.grad_buf() + lora_.layer_grad_offset(i),
                                    lora_.layer_grad_count(i), stream_);
        }
    }
    if (prof_bwd_) {
        std::printf("  [BWD PROF] gdp_recomp=%.1fms gdp_core_bwd=%.1fms gdp_other=%.1fms attn=%.1fms mlp=%.1fms\n",
                    prof_gdp_recomp_ms_, prof_gdp_core_bwd_ms_, prof_gdp_other_bwd_ms_,
                    prof_attn_bwd_ms_, prof_mlp_bwd_ms_);
    }
}

std::vector<float> Dory2Trainer::compute_seq_sum_logp(const int32_t* h_token_ids,
                                                      const int32_t* h_targets,
                                                      int B, int S, int K,
                                                      bool enable_lora) {
    const int M = B * S;
    const int H = cfg_.hidden_size;
    const int V = cfg_.vocab_size;

    forward(h_token_ids, B, S, K, enable_lora, /*save_ckpt=*/false, d_h_ref_.as<hip_bfloat16>(), nullptr);
    d_targets_.upload(h_targets, static_cast<size_t>(M) * sizeof(int32_t), stream_);
    std::vector<float> h_zeros(M, 0.0f);
    d_tok_weights_.upload(h_zeros.data(), static_cast<size_t>(M) * sizeof(float), stream_);

    for (int off = 0; off < M; off += chunk_size_) {
        int C = std::min(chunk_size_, M - off);
        blas_.forward_tn(d_h_ref_.as<hip_bfloat16>() + static_cast<size_t>(off) * H,
                         lm_head_w_.as<hip_bfloat16>(), d_logits_chunk_.as<hip_bfloat16>(),
                         C, V, H, 1.0f, 0.0f, stream_);
        launch_train_ce_kl_bwd_bf16(d_logits_chunk_.as<hip_bfloat16>(), nullptr,
                                    d_targets_.as<int32_t>() + off,
                                    d_tok_weights_.as<float>() + off,
                                    d_tok_logp_.as<float>() + off,
                                    nullptr, C, V, 0.0f, /*write_grad=*/false, stream_);
    }

    std::vector<float> h_logp(M);
    d_tok_logp_.download(h_logp.data(), static_cast<size_t>(M) * sizeof(float), stream_);
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));

    std::vector<float> sums(B, 0.0f);
    for (int b = 0; b < B; ++b) {
        double s = 0.0;
        for (int t = 0; t < S; ++t) {
            if (h_targets[b * S + t] >= 0) s += static_cast<double>(h_logp[b * S + t]);
        }
        sums[b] = static_cast<float>(s);
    }
    return sums;
}

TrainStepMetrics Dory2Trainer::sft_forward_backward(const int32_t* h_token_ids,
                                                    const int32_t* h_targets,
                                                    int B, int S, int K,
                                                    float kl_beta,
                                                    bool zero_grads,
                                                    const int32_t* h_doc_ids,
                                                    TrainTcpAllReduce* dp) {
    const int M = B * S;
    const int H = cfg_.hidden_size;
    const int V = cfg_.vocab_size;
    TrainStepMetrics m{};

    auto t_start = std::chrono::steady_clock::now();
    if (zero_grads) lora_.zero_grad(stream_);

    int n_valid = 0;
    int n_non_pad = 0;
    for (int i = 0; i < M; ++i) {
        if (h_targets[i] >= 0) ++n_valid;
        if (h_token_ids[i] != cfg_.pad_token_id) ++n_non_pad;
    }
    m.valid_tokens = n_valid;
    m.non_pad_tokens = n_non_pad;
    if (n_valid == 0) return m;

    // Optional frozen Reference forward for KL-SFT (LoRA disabled, zero extra base VRAM!)
    if (kl_beta > 0.0f) {
        if (!d_ref_logits_chunk_.ptr) {
            d_ref_logits_chunk_.allocate(static_cast<size_t>(chunk_size_) * V * sizeof(hip_bfloat16));
        }
        forward(h_token_ids, B, S, K, /*enable_lora=*/false, /*save_ckpt=*/false,
                d_h_ref_.as<hip_bfloat16>(), h_doc_ids);
    }

    // Policy forward (LoRA enabled + layer-boundary checkpoints)
    forward(h_token_ids, B, S, K, /*enable_lora=*/true, /*save_ckpt=*/true,
            d_h_final_.as<hip_bfloat16>(), h_doc_ids);
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));
    m.ms_fwd = elapsed_ms(t_start);

    // Chunked 131K LM-Head with Bit-Exact Valid-Target Compaction!
    auto t_head = std::chrono::steady_clock::now();
    const float ce_w = 1.0f / static_cast<float>(n_valid);
    const float kl_w = (kl_beta > 0.0f) ? (kl_beta / static_cast<float>(n_valid)) : 0.0f;
    const bool compact_lm = (n_valid < (M * 3) / 4);
    int lm_rows = compact_lm ? n_valid : M;
    const hip_bfloat16* lm_h_src = d_h_final_.as<hip_bfloat16>();
    const hip_bfloat16* lm_ref_src = d_h_ref_.as<hip_bfloat16>();
    hip_bfloat16* lm_dh_dst = d_dh_final_.as<hip_bfloat16>();

    // Keep host upload buffers alive until post-LM-head stream sync (no async H2D use-after-free!)
    std::vector<int32_t> h_vidx, h_vtgt;
    std::vector<float> h_vtw, h_tw;
    if (compact_lm) {
        h_vidx.reserve(n_valid); h_vtgt.reserve(n_valid); h_vtw.reserve(n_valid);
        for (int i = 0; i < M; ++i) {
            if (h_targets[i] >= 0) {
                h_vidx.push_back(i);
                h_vtgt.push_back(h_targets[i]);
                h_vtw.push_back(ce_w);
            }
        }
        d_valid_idx_.upload(h_vidx.data(), static_cast<size_t>(n_valid) * sizeof(int32_t), stream_);
        d_targets_.upload(h_vtgt.data(), static_cast<size_t>(n_valid) * sizeof(int32_t), stream_);
        d_tok_weights_.upload(h_vtw.data(), static_cast<size_t>(n_valid) * sizeof(float), stream_);
        launch_train_gather_rows_bf16(d_h_final_.as<hip_bfloat16>(), d_lm_compact_h_.as<hip_bfloat16>(),
                                      d_valid_idx_.as<int32_t>(), n_valid, H, stream_);
        lm_h_src = d_lm_compact_h_.as<hip_bfloat16>();
        if (kl_beta > 0.0f) {
            launch_train_gather_rows_bf16(d_h_ref_.as<hip_bfloat16>(), d_lm_compact_ref_.as<hip_bfloat16>(),
                                          d_valid_idx_.as<int32_t>(), n_valid, H, stream_);
            lm_ref_src = d_lm_compact_ref_.as<hip_bfloat16>();
        }
        lm_dh_dst = d_lm_compact_dh_.as<hip_bfloat16>();
    } else {
        h_tw.assign(M, 0.0f);
        for (int i = 0; i < M; ++i) if (h_targets[i] >= 0) h_tw[i] = ce_w;
        d_targets_.upload(h_targets, static_cast<size_t>(M) * sizeof(int32_t), stream_);
        d_tok_weights_.upload(h_tw.data(), static_cast<size_t>(M) * sizeof(float), stream_);
    }

    for (int off = 0; off < lm_rows; off += chunk_size_) {
        int C = std::min(chunk_size_, lm_rows - off);
        blas_.forward_tn(lm_h_src + static_cast<size_t>(off) * H,
                         lm_head_w_.as<hip_bfloat16>(), d_logits_chunk_.as<hip_bfloat16>(),
                         C, V, H, 1.0f, 0.0f, stream_);
        if (kl_beta > 0.0f) {
            blas_.forward_tn(lm_ref_src + static_cast<size_t>(off) * H,
                             lm_head_w_.as<hip_bfloat16>(), d_ref_logits_chunk_.as<hip_bfloat16>(),
                             C, V, H, 1.0f, 0.0f, stream_);
        }
        launch_train_ce_kl_bwd_bf16(d_logits_chunk_.as<hip_bfloat16>(),
                                    kl_beta > 0.0f ? d_ref_logits_chunk_.as<hip_bfloat16>() : nullptr,
                                    d_targets_.as<int32_t>() + off,
                                    d_tok_weights_.as<float>() + off,
                                    d_tok_logp_.as<float>() + off,
                                    d_tok_kl_.as<float>() + off,
                                    C, V, kl_w, /*write_grad=*/true, stream_);
        blas_.backward_dx(d_logits_chunk_.as<hip_bfloat16>(), lm_head_w_.as<hip_bfloat16>(),
                          lm_dh_dst + static_cast<size_t>(off) * H, C, V, H, 1.0f, 0.0f, stream_);
    }

    if (compact_lm) {
        D2S_HIP_CHECK(hipMemsetAsync(d_dh_final_.ptr, 0, static_cast<size_t>(M) * H * sizeof(hip_bfloat16), stream_));
        launch_train_scatter_rows_bf16(d_lm_compact_dh_.as<hip_bfloat16>(), d_dh_final_.as<hip_bfloat16>(),
                                       d_valid_idx_.as<int32_t>(), n_valid, H, stream_);
    }

    std::vector<float> h_logp(lm_rows), h_kl(lm_rows);
    d_tok_logp_.download(h_logp.data(), static_cast<size_t>(lm_rows) * sizeof(float), stream_);
    d_tok_kl_.download(h_kl.data(), static_cast<size_t>(lm_rows) * sizeof(float), stream_);
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));
    m.ms_head = elapsed_ms(t_head);

    double ce_sum = 0.0, kl_sum = 0.0;
    for (int i = 0; i < lm_rows; ++i) {
        if (compact_lm || h_targets[i] >= 0) {
            ce_sum += -static_cast<double>(h_logp[i]);
            kl_sum += static_cast<double>(h_kl[i]);
        }
    }
    m.loss = static_cast<float>(ce_sum / n_valid);
    m.kl_loss = static_cast<float>(kl_sum / n_valid);

    // Full 52-layer BPTT Backward (overlapped with async TCP AllReduce when dp != nullptr!)
    auto t_bwd = std::chrono::steady_clock::now();
    backward_all_layers(B, S, K, h_doc_ids != nullptr, dp);
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));
    m.ms_bwd = elapsed_ms(t_bwd);

    if (dp && dp->active()) {
        auto t_comm = std::chrono::steady_clock::now();
        dp->wait_async_all();
        m.ms_comm = elapsed_ms(t_comm);
    }
    m.ms_total = elapsed_ms(t_start);
    return m;
}

TrainStepMetrics Dory2Trainer::dpo_forward_backward(const int32_t* h_token_ids,
                                                    const int32_t* h_targets,
                                                    int n_pairs, int S, int K,
                                                    float dpo_beta,
                                                    float label_smoothing,
                                                    float sft_weight,
                                                    bool zero_grads,
                                                    const float* h_precomputed_ref_sum_logp,
                                                    TrainTcpAllReduce* dp) {
    const int B = 2 * n_pairs;
    const int M = B * S;
    const int H = cfg_.hidden_size;
    const int V = cfg_.vocab_size;
    TrainStepMetrics m{};

    auto t_start = std::chrono::steady_clock::now();
    if (zero_grads) lora_.zero_grad(stream_);

    // 1. Reference sum log-probs (either precomputed -> 0ms, or toggle LoRA off -> 0 extra base VRAM!)
    std::vector<float> ref_sums(B, 0.0f);
    if (h_precomputed_ref_sum_logp != nullptr) {
        std::memcpy(ref_sums.data(), h_precomputed_ref_sum_logp, static_cast<size_t>(B) * sizeof(float));
    } else {
        ref_sums = compute_seq_sum_logp(h_token_ids, h_targets, B, S, K, /*enable_lora=*/false);
    }

    // 2. Policy Forward (LoRA enabled + checkpoints)
    forward(h_token_ids, B, S, K, /*enable_lora=*/true, /*save_ckpt=*/true,
            d_h_final_.as<hip_bfloat16>(), nullptr);
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));
    m.ms_fwd = elapsed_ms(t_start);

    // 3. Exact 1-Pass Policy Logprobs + Unit-Weighted Compacted LM-Head Backward!
    auto t_head = std::chrono::steady_clock::now();
    std::vector<int32_t> h_vidx, h_vtgt;
    std::vector<float> h_vtw;
    int n_non_pad = 0;
    for (int i = 0; i < M; ++i) {
        if (h_token_ids[i] != cfg_.pad_token_id) ++n_non_pad;
        if (h_targets[i] >= 0) {
            h_vidx.push_back(i);
            h_vtgt.push_back(h_targets[i]);
            h_vtw.push_back(1.0f); // unit weight -> scaled post-hoc by exact DPO w_c / w_r!
        }
    }
    const int n_valid = static_cast<int>(h_vidx.size());
    m.valid_tokens = n_valid;
    m.non_pad_tokens = n_non_pad;
    if (n_valid == 0) return m;

    d_valid_idx_.upload(h_vidx.data(), static_cast<size_t>(n_valid) * sizeof(int32_t), stream_);
    d_targets_.upload(h_vtgt.data(), static_cast<size_t>(n_valid) * sizeof(int32_t), stream_);
    d_tok_weights_.upload(h_vtw.data(), static_cast<size_t>(n_valid) * sizeof(float), stream_);
    launch_train_gather_rows_bf16(d_h_final_.as<hip_bfloat16>(), d_lm_compact_h_.as<hip_bfloat16>(),
                                  d_valid_idx_.as<int32_t>(), n_valid, H, stream_);

    for (int off = 0; off < n_valid; off += chunk_size_) {
        int C = std::min(chunk_size_, n_valid - off);
        blas_.forward_tn(d_lm_compact_h_.as<hip_bfloat16>() + static_cast<size_t>(off) * H,
                         lm_head_w_.as<hip_bfloat16>(), d_logits_chunk_.as<hip_bfloat16>(),
                         C, V, H, 1.0f, 0.0f, stream_);
        launch_train_ce_kl_bwd_bf16(d_logits_chunk_.as<hip_bfloat16>(), nullptr,
                                    d_targets_.as<int32_t>() + off,
                                    d_tok_weights_.as<float>() + off,
                                    d_tok_logp_.as<float>() + off,
                                    nullptr, C, V, 0.0f, /*write_grad=*/true, stream_);
        blas_.backward_dx(d_logits_chunk_.as<hip_bfloat16>(), lm_head_w_.as<hip_bfloat16>(),
                          d_lm_compact_dh_.as<hip_bfloat16>() + static_cast<size_t>(off) * H,
                          C, V, H, 1.0f, 0.0f, stream_);
    }

    std::vector<float> h_pol_valid_logp(n_valid);
    d_tok_logp_.download(h_pol_valid_logp.data(), static_cast<size_t>(n_valid) * sizeof(float), stream_);
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));

    // Sum policy logp per sequence
    std::vector<double> pol_sums(B, 0.0);
    std::vector<int> seq_valid_cnt(B, 0);
    for (int k = 0; k < n_valid; ++k) {
        int seq_id = h_vidx[k] / S;
        pol_sums[seq_id] += static_cast<double>(h_pol_valid_logp[k]);
        ++seq_valid_cnt[seq_id];
    }

    // Exact Bradley-Terry DPO loss (+ optional label smoothing & SFT auxiliary term)
    std::vector<float> seq_scale(B, 0.0f);
    double loss_sum = 0.0, rew_c_sum = 0.0, rew_r_sum = 0.0;
    for (int p = 0; p < n_pairs; ++p) {
        int ci = p;
        int ri = n_pairs + p;
        double rew_c = static_cast<double>(dpo_beta) * (pol_sums[ci] - static_cast<double>(ref_sums[ci]));
        double rew_r = static_cast<double>(dpo_beta) * (pol_sums[ri] - static_cast<double>(ref_sums[ri]));
        double margin = rew_c - rew_r;

        // -log(sigmoid(x)) = log1p(exp(-x)) for x>=0 else -x + log1p(exp(x))
        auto neg_log_sig = [](double x) {
            return (x >= 0.0) ? std::log1p(std::exp(-x)) : (-x + std::log1p(std::exp(x)));
        };
        double ls = static_cast<double>(label_smoothing);
        double pair_loss = (1.0 - ls) * neg_log_sig(margin) + ls * neg_log_sig(-margin);
        double sig_m = 1.0 / (1.0 + std::exp(-margin));
        double g_m = (1.0 - ls) - sig_m; // == 1 - sig(margin) when ls == 0

        double w_c = +static_cast<double>(dpo_beta) * g_m / static_cast<double>(n_pairs);
        double w_r = -static_cast<double>(dpo_beta) * g_m / static_cast<double>(n_pairs);
        if (sft_weight > 0.0f && seq_valid_cnt[ci] > 0) {
            double nll_c = -pol_sums[ci] / static_cast<double>(seq_valid_cnt[ci]);
            pair_loss += static_cast<double>(sft_weight) * nll_c;
            w_c += static_cast<double>(sft_weight) / static_cast<double>(n_pairs * seq_valid_cnt[ci]);
        }

        seq_scale[ci] = static_cast<float>(w_c);
        seq_scale[ri] = static_cast<float>(w_r);
        loss_sum += pair_loss;
        rew_c_sum += rew_c;
        rew_r_sum += rew_r;
    }
    m.loss = static_cast<float>(loss_sum / n_pairs);
    m.chosen_reward = static_cast<float>(rew_c_sum / n_pairs);
    m.rejected_reward = static_cast<float>(rew_r_sum / n_pairs);

    // Scale compact unit d_dh rows by exact per-sequence DPO weight and scatter back to [M, H]!
    std::vector<float> h_valid_scales(n_valid);
    for (int k = 0; k < n_valid; ++k) h_valid_scales[k] = seq_scale[h_vidx[k] / S];
    d_tok_weights_.upload(h_valid_scales.data(), static_cast<size_t>(n_valid) * sizeof(float), stream_);
    launch_train_scale_rows_bf16(d_lm_compact_dh_.as<hip_bfloat16>(), d_tok_weights_.as<float>(),
                                 n_valid, H, stream_);
    D2S_HIP_CHECK(hipMemsetAsync(d_dh_final_.ptr, 0, static_cast<size_t>(M) * H * sizeof(hip_bfloat16), stream_));
    launch_train_scatter_rows_bf16(d_lm_compact_dh_.as<hip_bfloat16>(), d_dh_final_.as<hip_bfloat16>(),
                                   d_valid_idx_.as<int32_t>(), n_valid, H, stream_);
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));
    m.ms_head = elapsed_ms(t_head);

    // 4. Full 52-layer BPTT Backward
    auto t_bwd = std::chrono::steady_clock::now();
    backward_all_layers(B, S, K, /*has_doc_ids=*/false, dp);
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));
    m.ms_bwd = elapsed_ms(t_bwd);

    if (dp && dp->active()) {
        auto t_comm = std::chrono::steady_clock::now();
        dp->wait_async_all();
        m.ms_comm = elapsed_ms(t_comm);
    }
    m.ms_total = elapsed_ms(t_start);
    return m;
}

float Dory2Trainer::eval_sft_loss(const int32_t* h_token_ids, const int32_t* h_targets, int B, int S, int K) {
    auto sums = compute_seq_sum_logp(h_token_ids, h_targets, B, S, K, /*enable_lora=*/true);
    int nv = 0;
    for (int i = 0; i < B * S; ++i) if (h_targets[i] >= 0) ++nv;
    double tot = 0.0;
    for (float s : sums) tot += -static_cast<double>(s);
    return nv > 0 ? static_cast<float>(tot / nv) : 0.0f;
}

float Dory2Trainer::optimizer_step(const TrainOptimConfig& opt, int step,
                                   float grad_scale, float max_grad_norm) {
    float gnorm = 0.0f;
    if (max_grad_norm > 0.0f) {
        gnorm = lora_.compute_grad_norm(stream_) * grad_scale;
        if (gnorm > max_grad_norm) {
            grad_scale *= (max_grad_norm / gnorm);
        }
    }
    lora_.adamw_step(opt.lr, opt.beta1, opt.beta2, opt.eps, opt.weight_decay, grad_scale, step, stream_);
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));
    return gnorm;
}

bool Dory2Trainer::gradcheck_e2e(const int32_t* h_token_ids, const int32_t* h_targets, int B, int S, int K) {
    std::printf("\n=== E2E 52-Layer Dory 2.0-4B Finite-Difference Gradcheck (B=%d, S=%d, K=%d) ===\n", B, S, K);
    // Give LoRA B small non-zero weights so BOTH A and B have non-zero analytical & numerical grads!
    lora_.seed_nonzero_b_for_gradcheck(0.02f, 20261227ULL + static_cast<uint64_t>(K), stream_);

    // 1. Run full analytical SFT forward + BPTT backward
    auto sm = sft_forward_backward(h_token_ids, h_targets, B, S, K, 0.0f, /*zero_grads=*/true);
    std::printf("  Base loss=%.6f (fwd=%.1f ms, head=%.1f ms, bwd=%.1f ms)\n",
                sm.loss, sm.ms_fwd, sm.ms_head, sm.ms_bwd);

    struct Probe {
        std::string name;
        const TrainLoraPair* lp;
        bool check_A;
    };

    // Find representative Input, Recurrent (BPTT!), and Output layers of all 3 layer types (GDP, Attn, MLP)
    auto find_layer = [&](int beg, int end, LayerType lt) -> int {
        for (int i = beg; i < end; ++i) {
            if (cfg_.layer_types[i] == lt) return i;
        }
        return -1;
    };
    const int rec_beg = cfg_.n_input_layers;
    const int rec_end = rec_beg + cfg_.n_recurrent_layers;
    int in_gdp = find_layer(0, rec_beg, LayerType::LinearAttention);
    int in_mlp = find_layer(0, rec_beg, LayerType::MLP);
    int in_att = find_layer(0, rec_beg, LayerType::FullAttention);
    int rec_gdp = find_layer(rec_beg, rec_end, LayerType::LinearAttention);
    int rec_mlp = find_layer(rec_beg, rec_end, LayerType::MLP);
    int rec_att = find_layer(rec_beg, rec_end, LayerType::FullAttention);
    int out_gdp = find_layer(rec_end, cfg_.num_hidden_layers, LayerType::LinearAttention);
    int out_att = find_layer(rec_end, cfg_.num_hidden_layers, LayerType::FullAttention);
    int out_mlp = find_layer(rec_end, cfg_.num_hidden_layers, LayerType::MLP);

    std::vector<Probe> probes;
    auto add_probe = [&](int l, const char* tag, const TrainLoraPair& lp) {
        if (l >= 0 && lp.valid()) {
            probes.push_back({"L" + std::to_string(l) + "." + tag + ".B", &lp, false});
            probes.push_back({"L" + std::to_string(l) + "." + tag + ".A", &lp, true});
        }
    };
    if (in_gdp >= 0) add_probe(in_gdp, "in_proj(in-GDP)", lora_.layer(in_gdp).in_proj);
    if (in_mlp >= 0) add_probe(in_mlp, "down_proj(in-MLP)", lora_.layer(in_mlp).down_proj);
    if (in_att >= 0) add_probe(in_att, "qkv_proj(in-Attn)", lora_.layer(in_att).qkv_proj);
    if (rec_gdp >= 0) add_probe(rec_gdp, "in_proj(rec-GDP)", lora_.layer(rec_gdp).in_proj);
    if (rec_att >= 0) add_probe(rec_att, "qkv_proj(rec-Attn)", lora_.layer(rec_att).qkv_proj);
    if (rec_mlp >= 0) add_probe(rec_mlp, "up_proj(rec-MLP)", lora_.layer(rec_mlp).up_proj);
    if (out_gdp >= 0) add_probe(out_gdp, "out_proj(out-GDP)", lora_.layer(out_gdp).out_proj);
    if (out_att >= 0) add_probe(out_att, "o_proj(out-Attn)", lora_.layer(out_att).o_proj);
    if (out_mlp >= 0) add_probe(out_mlp, "down_proj(out-MLP)", lora_.layer(out_mlp).down_proj);

    // Download analytical grads for probed indices and perform directional finite-difference check!
    // Directional finite-difference along a unit random vector u in the LoRA tensor gives high SNR even in BF16!
    bool all_ok = true;

    for (const auto& pr : probes) {
        const TrainLoraPair* lp = pr.lp;
        const size_t n = pr.check_A
            ? (static_cast<size_t>(lp->rank) * lp->in_dim)
            : (static_cast<size_t>(lp->out_dim) * lp->rank);
        const float* d_grad = pr.check_A ? lp->dA_f32 : lp->dB_f32;
        hip_bfloat16* d_wbf = pr.check_A ? lp->A_bf16 : lp->B_bf16;

        std::vector<float> h_grad(n);
        std::vector<hip_bfloat16> h_w0(n);
        D2S_HIP_CHECK(hipMemcpyAsync(h_grad.data(), d_grad, n * sizeof(float), hipMemcpyDeviceToHost, stream_));
        D2S_HIP_CHECK(hipMemcpyAsync(h_w0.data(), d_wbf, n * sizeof(hip_bfloat16), hipMemcpyDeviceToHost, stream_));
        D2S_HIP_CHECK(hipStreamSynchronize(stream_));

        double gnorm = 0.0;
        for (float g : h_grad) gnorm += static_cast<double>(g) * g;
        gnorm = std::sqrt(gnorm);
        if (gnorm < 1e-12) {
            std::printf("  [%-24s] ZERO GRAD (gnorm=%.2e) FAIL\n", pr.name.c_str(), gnorm);
            all_ok = false;
            continue;
        }

        // Sweet spot for 52-layer BF16 finite-diff: |ana_df| ~ 0.20 (well above ~0.005 BF16 ULP noise,
        // well below ~1.0 3rd-order curvature) over top-1024 dominant coordinates!
        std::vector<size_t> top_idx(n);
        for (size_t i = 0; i < n; ++i) top_idx[i] = i;
        size_t k_sub = std::min<size_t>(n, 1024);
        std::nth_element(top_idx.begin(), top_idx.begin() + static_cast<ptrdiff_t>(k_sub), top_idx.end(),
                         [&](size_t a, size_t b) { return std::abs(h_grad[a]) > std::abs(h_grad[b]); });
        top_idx.resize(k_sub);
        double sub_gnorm = 0.0;
        for (size_t idx : top_idx) sub_gnorm += static_cast<double>(h_grad[idx]) * h_grad[idx];
        sub_gnorm = std::sqrt(sub_gnorm);

        const double target_df = 0.15;
        const double step_norm = std::min(0.25, (0.5 * target_df) / std::max(1e-9, sub_gnorm));
        std::vector<hip_bfloat16> h_wp = h_w0;
        std::vector<hip_bfloat16> h_wm = h_w0;
        double ana_dot = 0.0;
        for (size_t idx : top_idx) {
            float w0 = bf16_bits_to_f32(h_w0[idx].data);
            float dir = static_cast<float>(static_cast<double>(h_grad[idx]) / sub_gnorm);
            float step = static_cast<float>(step_norm) * dir;
            h_wp[idx] = f32_to_bf16_host(w0 + step);
            h_wm[idx] = f32_to_bf16_host(w0 - step);
            double dw = static_cast<double>(bf16_bits_to_f32(h_wp[idx].data)) -
                        static_cast<double>(bf16_bits_to_f32(h_wm[idx].data));
            ana_dot += static_cast<double>(h_grad[idx]) * dw;
        }

        D2S_HIP_CHECK(hipMemcpyAsync(d_wbf, h_wp.data(), n * sizeof(hip_bfloat16), hipMemcpyHostToDevice, stream_));
        double lp_loss = eval_sft_loss(h_token_ids, h_targets, B, S, K);
        D2S_HIP_CHECK(hipMemcpyAsync(d_wbf, h_wm.data(), n * sizeof(hip_bfloat16), hipMemcpyHostToDevice, stream_));
        double lm_loss = eval_sft_loss(h_token_ids, h_targets, B, S, K);
        D2S_HIP_CHECK(hipMemcpyAsync(d_wbf, h_w0.data(), n * sizeof(hip_bfloat16), hipMemcpyHostToDevice, stream_));
        D2S_HIP_CHECK(hipStreamSynchronize(stream_));

        double num_diff = lp_loss - lm_loss;
        double rel_err = std::abs(ana_dot - num_diff) / std::max(1e-9, std::max(std::abs(ana_dot), std::abs(num_diff)));
        // 76-layer BF16 forward pass has ~0.007 ULP noise floor on scalar loss -> tol accounts for abs noise + 8% rel
        bool pass = (ana_dot * num_diff > 0.0) && (std::abs(ana_dot - num_diff) <= 0.015 + 0.08 * std::abs(ana_dot));
        std::printf("  [%-24s] ana_df=%+.6f  num_df=%+.6f  rel_err=%.4f  gnorm=%.4f  %s\n",
                    pr.name.c_str(), ana_dot, num_diff, rel_err, gnorm, pass ? "PASS" : "FAIL");
        all_ok &= pass;
    }

    std::printf("=== E2E Gradcheck (K=%d): %s ===\n", K, all_ok ? "ALL PASSED" : "FAILED");
    return all_ok;
}

bool Dory2Trainer::gradcheck_dpo_e2e(const int32_t* h_token_ids, const int32_t* h_targets,
                                     int n_pairs, int S, int K) {
    std::printf("\n=== E2E 52-Layer Reference-Shared DPO Finite-Difference Gradcheck (pairs=%d, S=%d, K=%d) ===\n",
                n_pairs, S, K);
    lora_.seed_nonzero_b_for_gradcheck(0.02f, 99887766ULL, stream_);
    const float beta = 0.1f;
    const float ls = 0.05f;
    const float sft_w = 0.1f;
    const int B = 2 * n_pairs;

    // Precompute frozen ref sums once
    auto ref_sums = compute_seq_sum_logp(h_token_ids, h_targets, B, S, K, /*enable_lora=*/false);

    // Analytical DPO gradients
    auto dm = dpo_forward_backward(h_token_ids, h_targets, n_pairs, S, K, beta, ls, sft_w,
                                   /*zero_grads=*/true, ref_sums.data(), nullptr);
    std::printf("  Base DPO loss=%.6f (rew_c=%+.4f, rew_r=%+.4f, fwd=%.1fms, head=%.1fms, bwd=%.1fms)\n",
                dm.loss, dm.chosen_reward, dm.rejected_reward, dm.ms_fwd, dm.ms_head, dm.ms_bwd);

    auto eval_dpo_loss = [&]() -> double {
        auto pol = compute_seq_sum_logp(h_token_ids, h_targets, B, S, K, /*enable_lora=*/true);
        double loss_sum = 0.0;
        for (int p = 0; p < n_pairs; ++p) {
            int ci = p, ri = n_pairs + p;
            double rc = beta * (static_cast<double>(pol[ci]) - static_cast<double>(ref_sums[ci]));
            double rr = beta * (static_cast<double>(pol[ri]) - static_cast<double>(ref_sums[ri]));
            double margin = rc - rr;
            auto nls = [](double x) { return (x >= 0.0) ? std::log1p(std::exp(-x)) : (-x + std::log1p(std::exp(x))); };
            double pl = (1.0 - ls) * nls(margin) + ls * nls(-margin);
            int c_valid = 0;
            for (int t = 0; t < S; ++t) if (h_targets[ci * S + t] >= 0) ++c_valid;
            if (sft_w > 0.0f && c_valid > 0) pl += sft_w * (-static_cast<double>(pol[ci]) / c_valid);
            loss_sum += pl;
        }
        return loss_sum / n_pairs;
    };

    struct Probe { std::string name; const TrainLoraPair* lp; };
    std::vector<Probe> probes = {
        {"L0.in_proj.B",    &lora_.layer(0).in_proj},
        {"L14.in_proj.B",   &lora_.layer(14).in_proj},
        {"L19.qkv_proj.B",  &lora_.layer(19).qkv_proj},
        {"L38.down_proj.B", &lora_.layer(38).down_proj},
    };

    bool all_ok = true;
    for (const auto& pr : probes) {
        if (!pr.lp->valid()) continue;
        const size_t n = static_cast<size_t>(pr.lp->out_dim) * pr.lp->rank;
        std::vector<float> h_grad(n);
        std::vector<hip_bfloat16> h_w0(n);
        D2S_HIP_CHECK(hipMemcpyAsync(h_grad.data(), pr.lp->dB_f32, n * sizeof(float), hipMemcpyDeviceToHost, stream_));
        D2S_HIP_CHECK(hipMemcpyAsync(h_w0.data(), pr.lp->B_bf16, n * sizeof(hip_bfloat16), hipMemcpyDeviceToHost, stream_));
        D2S_HIP_CHECK(hipStreamSynchronize(stream_));

        std::vector<size_t> top_idx(n);
        for (size_t i = 0; i < n; ++i) top_idx[i] = i;
        size_t k_sub = std::min<size_t>(n, 1024);
        std::nth_element(top_idx.begin(), top_idx.begin() + static_cast<ptrdiff_t>(k_sub), top_idx.end(),
                         [&](size_t a, size_t b) { return std::abs(h_grad[a]) > std::abs(h_grad[b]); });
        top_idx.resize(k_sub);
        double sub_gnorm = 0.0;
        for (size_t idx : top_idx) sub_gnorm += static_cast<double>(h_grad[idx]) * h_grad[idx];
        sub_gnorm = std::sqrt(sub_gnorm);

        const double target_df = 0.25;
        const double step_norm = std::min(0.25, (0.5 * target_df) / std::max(1e-9, sub_gnorm));
        auto h_wp = h_w0, h_wm = h_w0;
        double ana_dot = 0.0;
        for (size_t idx : top_idx) {
            float w0 = bf16_bits_to_f32(h_w0[idx].data);
            float step = static_cast<float>(step_norm) * static_cast<float>(h_grad[idx] / sub_gnorm);
            h_wp[idx] = f32_to_bf16_host(w0 + step);
            h_wm[idx] = f32_to_bf16_host(w0 - step);
            double dw = static_cast<double>(bf16_bits_to_f32(h_wp[idx].data)) -
                        static_cast<double>(bf16_bits_to_f32(h_wm[idx].data));
            ana_dot += static_cast<double>(h_grad[idx]) * dw;
        }

        D2S_HIP_CHECK(hipMemcpyAsync(pr.lp->B_bf16, h_wp.data(), n * sizeof(hip_bfloat16), hipMemcpyHostToDevice, stream_));
        double lp_loss = eval_dpo_loss();
        D2S_HIP_CHECK(hipMemcpyAsync(pr.lp->B_bf16, h_wm.data(), n * sizeof(hip_bfloat16), hipMemcpyHostToDevice, stream_));
        double lm_loss = eval_dpo_loss();
        D2S_HIP_CHECK(hipMemcpyAsync(pr.lp->B_bf16, h_w0.data(), n * sizeof(hip_bfloat16), hipMemcpyHostToDevice, stream_));
        D2S_HIP_CHECK(hipStreamSynchronize(stream_));

        double num_diff = lp_loss - lm_loss;
        double rel_err = std::abs(ana_dot - num_diff) / std::max(1e-9, std::max(std::abs(ana_dot), std::abs(num_diff)));
        // DPO loss sums across 63 tokens x beta=0.1 -> BF16 2-seq difference noise floor ~0.055
        bool pass = (ana_dot * num_diff > 0.0) && (std::abs(ana_dot - num_diff) <= 0.065 + 0.08 * std::abs(ana_dot));
        std::printf("  [DPO %-20s] ana_df=%+.6f  num_df=%+.6f  rel_err=%.4f  %s\n",
                    pr.name.c_str(), ana_dot, num_diff, rel_err, pass ? "PASS" : "FAIL");
        all_ok &= pass;
    }
    std::printf("=== E2E DPO Gradcheck (K=%d): %s ===\n", K, all_ok ? "ALL PASSED" : "FAILED");
    return all_ok;
}

bool Dory2Trainer::gradcheck_packed_parity(int S, int K) {
    std::printf("\n=== E2E 52-Layer Packed (doc_ids) vs Unpacked Parity Check (S=%d, K=%d) ===\n", S, K);
    if (S < 48) {
        std::printf("  Skipped: requires S >= 48\n");
        return true;
    }
    lora_.seed_nonzero_b_for_gradcheck(0.02f, 991234ULL + static_cast<uint64_t>(K), stream_);

    // Build two independent documents of non-multiple-of-16 lengths so doc boundaries fall inside
    // FA2 (16) and GDP (16) tiles, plus trailing pad tokens (doc_id = -1)!
    const int L0 = 23;
    const int L1 = 23;
    const int32_t pad = cfg_.pad_token_id;
    std::vector<int32_t> doc0_ids(S, pad), doc0_tgts(S, -100);
    std::vector<int32_t> doc1_ids(S, pad), doc1_tgts(S, -100);
    std::vector<int32_t> pack_ids(S, pad), pack_tgts(S, -100), pack_docs(S, -1);

    std::mt19937 rng(424242U);
    std::uniform_int_distribution<int32_t> dist(100, 50000);
    for (int t = 0; t < L0; ++t) {
        int32_t tok = dist(rng);
        doc0_ids[t] = tok;
        pack_ids[t] = tok;
        pack_docs[t] = 0;
    }
    for (int t = 0; t < L1; ++t) {
        int32_t tok = dist(rng);
        doc1_ids[t] = tok;
        pack_ids[L0 + t] = tok;
        pack_docs[L0 + t] = 1;
    }
    // Place valid targets up to L0 - 1 (including exact boundary predecessor t = L0 - 1!)
    // so both doc-boundary forward isolation AND backward S_col restoration are rigorously tested!
    for (int t = 8; t < L0; ++t) {
        int32_t tgt = (t + 1 < L0) ? doc0_ids[t + 1] : 11;
        doc0_tgts[t] = tgt;
        pack_tgts[t] = tgt;
    }
    for (int t = 8; t < L1; ++t) {
        int32_t tgt = (t + 1 < L1) ? doc1_ids[t + 1] : 11;
        doc1_tgts[t] = tgt;
        pack_tgts[L0 + t] = tgt;
    }

    // 1. Unpacked reference: separate passes on doc0 and doc1 (same valid token count -> exact 0.5 average!)
    auto m0 = sft_forward_backward(doc0_ids.data(), doc0_tgts.data(), 1, S, K, 0.0f, /*zero_grads=*/true, nullptr);
    auto m1 = sft_forward_backward(doc1_ids.data(), doc1_tgts.data(), 1, S, K, 0.0f, /*zero_grads=*/false, nullptr);
    std::vector<float> g_unpacked(lora_.total_params());
    D2S_HIP_CHECK(hipMemcpyAsync(g_unpacked.data(), lora_.grad_buf(),
                                 g_unpacked.size() * sizeof(float), hipMemcpyDeviceToHost, stream_));
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));
    for (float& g : g_unpacked) g *= 0.5f;
    double loss_unpacked = 0.5 * (static_cast<double>(m0.loss) + static_cast<double>(m1.loss));

    // 2. Packed pass with doc_ids
    auto mp = sft_forward_backward(pack_ids.data(), pack_tgts.data(), 1, S, K, 0.0f, /*zero_grads=*/true, pack_docs.data());
    std::vector<float> g_packed(lora_.total_params());
    D2S_HIP_CHECK(hipMemcpyAsync(g_packed.data(), lora_.grad_buf(),
                                 g_packed.size() * sizeof(float), hipMemcpyDeviceToHost, stream_));
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));

    double dot = 0.0, nu = 0.0, np = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < g_unpacked.size(); ++i) {
        double a = g_unpacked[i], b = g_packed[i];
        dot += a * b;
        nu += a * a;
        np += b * b;
        diff2 += (a - b) * (a - b);
    }
    double cos_sim = dot / std::max(1e-18, std::sqrt(nu) * std::sqrt(np));
    double rel_l2 = std::sqrt(diff2) / std::max(1e-18, std::sqrt(nu));
    double loss_diff = std::abs(static_cast<double>(mp.loss) - loss_unpacked);
    bool pass = (loss_diff < 1e-2) && (cos_sim > 0.999) && (rel_l2 < 0.05);
    std::printf("  loss_unpacked=%.6f  loss_packed=%.6f  |diff|=%.6f\n"
                "  grad (21.5M params): cos=%.6f  rel_l2=%.5f  %s\n",
                loss_unpacked, mp.loss, loss_diff, cos_sim, rel_l2, pass ? "PASS" : "FAIL");
    return pass;
}

} // namespace d2s

#endif // D2S_USE_HIP
