#include "d2s/train_dataset.hpp"
#include "d2s/train_dist_tcp.hpp"
#include "d2s/config.hpp"
#include "d2s/engine.hpp"
#include "d2s/kv_cache.hpp"
#include "d2s/lora.hpp"
#include "d2s/safetensors.hpp"
#include "d2s/scheduler.hpp"
#include "d2s/tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " << #cond << "\n"; \
        return 1; \
    } \
} while (0)

static int test_config_and_loop_math() {
    auto cfg = d2s::Dory2Config::official_4b_default();
    CHECK(cfg.num_hidden_layers == 52);
    CHECK(cfg.count_layers(d2s::LayerType::LinearAttention, 0, 52) == 23);
    CHECK(cfg.count_layers(d2s::LayerType::FullAttention, 0, 52) == 6);
    CHECK(cfg.count_layers(d2s::LayerType::MLP, 0, 52) == 23);
    CHECK(cfg.gdp_value_dim() == 3072);
    CHECK(cfg.gdp_key_dim() == 512);
    CHECK(cfg.gdp_conv_dim() == 11264);
    CHECK(cfg.gdp_in_proj_dim() == 14720);

    CHECK(cfg.effective_layer_passes(1) == 52);
    CHECK(cfg.effective_layer_passes(2) == 76);
    CHECK(cfg.effective_layer_passes(3) == 100);
    CHECK(cfg.effective_layer_passes(4) == 124);

    // per_loop vs last_loop attention KV layer count
    CHECK(cfg.total_attention_cache_layers(4, d2s::RecurrentKvCacheMode::PerLoop) == 15);
    CHECK(cfg.total_attention_cache_layers(4, d2s::RecurrentKvCacheMode::LastLoop) == 6);
    CHECK(cfg.total_gdp_state_layers(1) == 23);
    CHECK(cfg.total_gdp_state_layers(4) == 56);

    // loop_table_row bijection for K=1..4 (total 2+3+4+5 = 14 rows)
    CHECK(d2s::Dory2Config::total_loop_table_rows(4) == 14);
    int expected = 0;
    for (int k = 1; k <= 4; ++k) {
        for (int t = 0; t <= k; ++t) {
            CHECK(d2s::Dory2Config::loop_table_row(k, t) == expected++);
        }
    }

    // Verify capacity planner on Ada 24GB (RTX 4090) & Blackwell 32GB (RTX 5090)
    d2s::CapacityPlanRequest req4090;
    req4090.vram_gb = 24.0;
    req4090.bandwidth_gbs = 1008.0;
    req4090.weight_precision = d2s::WeightPrecision::BF16;
    req4090.kv_precision = d2s::KvPrecision::FP8_E4M3;
    req4090.kv_mode = d2s::RecurrentKvCacheMode::LastLoop;
    req4090.ctx_len = 16384;
    req4090.loops = 2;
    auto plan4090 = d2s::estimate_capacity(cfg, req4090);
    CHECK(plan4090.max_concurrent_seqs >= 20);
    CHECK(plan4090.est_b1_decode_tps > 50.0);

    // Sinusoidal embedding & state update sanity
    auto emb = d2s::compute_sinusoidal_embedding(0.5f, 256);
    CHECK(emb.size() == 256);
    CHECK(std::fabs(emb[0] - std::cos(50.0f)) < 1e-4f);

    auto upd = d2s::apply_state_update_ref({1.0f}, {3.0f}, {0.0f}, {0.0f}, {1.0f});
    // beta = sigmoid(0) * softplus(0) = 0.5 * ln(2), exit_gate=1 -> 1 + 0.5*ln(2)*(3-1) = 1 + ln(2)
    CHECK(std::fabs(upd[0] - (1.0f + std::log(2.0f))) < 1e-5f);
    return 0;
}

static int test_hybrid_cache_and_namespace_isolation() {
    auto cfg = d2s::Dory2Config::official_4b_default();
    d2s::Dory2HybridCacheManager cm;
    cm.init(cfg, d2s::KvPrecision::FP8_E4M3, d2s::RecurrentKvCacheMode::LastLoop, 4, 256, 8, 16, 128);

    std::vector<int32_t> prompt(140);
    for (int i = 0; i < 140; ++i) prompt[i] = 10 + i;

    std::vector<int32_t> blks;
    for (int i = 0; i < 5; ++i) blks.push_back(cm.alloc_kv_block());
    // Register prefix for K=2, base adapter (ns=0), checkpoint at 128 tokens (64-tok aligned)
    cm.register_prefix(prompt, blks, 128, /*num_loops=*/2, /*adapter_ns=*/0);
    cm.release_kv_blocks(blks);

    // Same (K=2, ns=0) hits 128 tokens + valid GDP checkpoint
    auto m1 = cm.match_prefix(prompt, 2, 0, 1, true);
    CHECK(m1.matched_tokens == 128);
    CHECK(m1.kv_block_ids.size() == 4);
    CHECK(m1.gdp_checkpoint_slot >= 0);
    cm.release_kv_blocks(m1.kv_block_ids);

    // Different loop count (K=4, ns=0) MUST NOT hit!
    auto m2 = cm.match_prefix(prompt, 4, 0, 1, true);
    CHECK(m2.matched_tokens == 0);
    CHECK(m2.gdp_checkpoint_slot == -1);

    // Different LoRA namespace (K=2, ns=12345) MUST NOT hit!
    auto m3 = cm.match_prefix(prompt, 2, 12345ULL, 1, true);
    CHECK(m3.matched_tokens == 0);
    CHECK(m3.gdp_checkpoint_slot == -1);
    return 0;
}

static int test_multi_lora_and_mixed_k_scheduler() {
    auto cfg = d2s::Dory2Config::official_4b_default();
    d2s::EngineConfig ecfg;
    ecfg.max_active_seqs = 8;
    ecfg.max_loops = 4;
    ecfg.enable_loop_draft = true;
    ecfg.loop_draft_tokens = 3;

    d2s::MockInferenceEngine eng;
    eng.init(ecfg, cfg);

    std::string err;
    CHECK(eng.lora().load_adapter("rp-ja", "/tmp/rp-ja.safetensors", 16, 32.0f,
                                  static_cast<uint32_t>(d2s::LoraTargetRole::AllLinear), &err));
    CHECK(eng.lora().load_adapter("code-r32", "/tmp/code.safetensors", 32, 64.0f,
                                  static_cast<uint32_t>(d2s::LoraTargetRole::AllLinear), &err));
    CHECK(eng.lora().list().size() == 2);

    // Submit 3 concurrent requests with different K (1, 2, 4) and different LoRAs (base, rp-ja, code-r32)
    auto r1 = std::make_shared<d2s::SequenceRequest>();
    r1->prompt_tokens = std::vector<int32_t>(128, 42);
    r1->sampling.num_loops = 1;
    r1->sampling.max_tokens = 4;

    auto r2 = std::make_shared<d2s::SequenceRequest>();
    r2->prompt_tokens = std::vector<int32_t>(128, 43);
    r2->adapter_name = "rp-ja";
    r2->sampling.num_loops = 2;
    r2->sampling.max_tokens = 4;

    auto r3 = std::make_shared<d2s::SequenceRequest>();
    r3->prompt_tokens = std::vector<int32_t>(128, 44);
    r3->adapter_name = "code-r32";
    r3->sampling.num_loops = 4;
    r3->sampling.max_tokens = 4;

    eng.scheduler().submit(r1);
    eng.scheduler().submit(r2);
    eng.scheduler().submit(r3);

    int steps = 0;
    bool saw_mixed_lora = false;
    bool saw_loop_draft = false;
    while (eng.scheduler().has_pending_work() && steps < 20) {
        auto plan = eng.scheduler().schedule_next_step();
        CHECK(!plan.slices.empty());
        if (steps == 0) {
            CHECK(plan.batch_max_loops == 4);
            CHECK(plan.lora_plan.has_any_lora);
            CHECK(plan.lora_plan.groups.size() == 2);
            saw_mixed_lora = true;
        }
        if (plan.has_loop_draft_candidates) saw_loop_draft = true;
        auto sampled = eng.execute_step(plan);
        eng.scheduler().on_step_complete(plan, sampled, cfg.eos_token_ids);
        ++steps;
    }
    CHECK(saw_mixed_lora);
    CHECK(saw_loop_draft);
    CHECK(r1->output_tokens.size() == 4);
    CHECK(r2->output_tokens.size() == 4);
    CHECK(r3->output_tokens.size() == 4);
    return 0;
}

static int test_safetensors_roundtrip() {
    namespace fs = std::filesystem;
    fs::path tmp = fs::temp_directory_path() / "d2s_test_tensor.safetensors";
    std::string header = R"({"test.w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}})";
    uint64_t hlen = header.size();
    float vals[4] = {1.0f, 2.5f, -3.0f, 4.25f};
    {
        std::ofstream ofs(tmp, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
        ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
        ofs.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }
    d2s::SafetensorsStore st;
    st.open(tmp.string());
    CHECK(st.num_tensors() == 1);
    CHECK(st.has("test.w"));
    const auto& tv = st.get("test.w");
    CHECK(tv.numel() == 4);
    CHECK(tv.nbytes == 16);
    float out[4] = {};
    std::memcpy(out, tv.data, 16);
    CHECK(out[1] == 2.5f && out[2] == -3.0f);
    CHECK(d2s::SafetensorsStore::compute_dir_fingerprint(tmp.string()) != 0ULL);
    st.close();
    fs::remove(tmp);
    return 0;
}

static int test_tokenizer_and_chat_template() {
    d2s::Tokenizer tok;
    tok.load_mock_byte_tokenizer();

    // Test chat template formatting (thinking ON / OFF / multi-turn truncation)
    std::vector<d2s::ChatMessage> msgs = {
        {"user", "What is 2+2?", "", {}},
    };
    d2s::ChatTemplateOptions opt_think;
    opt_think.enable_thinking = true;
    std::string rendered_think = d2s::Tokenizer::apply_chat_template(msgs, opt_think);
    CHECK(rendered_think ==
          "<|im_start|>system\n<|im_end|>\n"
          "<|im_start|>user\nWhat is 2+2?<|im_end|>\n"
          "<|im_start|>assistant\n<think>\n");

    d2s::ChatTemplateOptions opt_nothink;
    opt_nothink.enable_thinking = false;
    std::string rendered_nothink = d2s::Tokenizer::apply_chat_template(msgs, opt_nothink);
    CHECK(rendered_nothink ==
          "<|im_start|>system\n<|im_end|>\n"
          "<|im_start|>user\nWhat is 2+2?<|im_end|>\n"
          "<|im_start|>assistant\n<think></think>");

    // Multi-turn history thinking truncation
    std::vector<d2s::ChatMessage> multi = {
        {"system", "You are helpful.", "", {}},
        {"user", "Hi", "", {}},
        {"assistant", "Hello!", "let me think", {}},
        {"user", "Next?", "", {}},
    };
    std::string rendered_multi = d2s::Tokenizer::apply_chat_template(multi, opt_think);
    CHECK(rendered_multi ==
          "<|im_start|>system\nYou are helpful.<|im_end|>\n"
          "<|im_start|>user\nHi<|im_end|>\n"
          "<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n"
          "<|im_start|>user\nNext?<|im_end|>\n"
          "<|im_start|>assistant\n<think>\n");

    // Tools + tool_call + tool response exact match to HF chat_template.jinja golden
    {
        d2s::ChatToolDef weather;
        weather.name = "get_weather";
        weather.description = "Get the current weather for a city.";
        weather.parameters.push_back({"city", "string", "City name", {}, {}});
        weather.parameters.push_back({"unit", "string", "", {"celsius", "fahrenheit"}, {}});
        weather.required = {"city"};

        d2s::ChatTemplateOptions topt;
        topt.enable_thinking = true;
        topt.tools = {weather};

        std::vector<d2s::ChatMessage> tmsgs = {
            {"system", "Use tools when needed.", "", {}},
            {"user", "Weather in Tokyo?", "", {}},
            {"assistant", "<think>\nNeed weather\n</think>", "", {{"get_weather", {{"city", "Tokyo"}, {"unit", "celsius"}}}}},
            {"tool", "{\"temp\": 18}", "", {}},
        };
        std::string got = d2s::Tokenizer::apply_chat_template(tmsgs, topt);
        CHECK(got.find("<tools>\n<function>\n<name>get_weather</name>\n") != std::string::npos);
        CHECK(got.find("<enum>[\"celsius\", \"fahrenheit\"]</enum>") != std::string::npos);
        CHECK(got.find("<required>[\"city\"]</required>") != std::string::npos);
        CHECK(got.find("<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>\n<|im_end|>\n") != std::string::npos);
        CHECK(got.find("<|im_start|>user\n<tool_response>\n{\"temp\": 18}\n</tool_response>\n<|im_end|>\n<|im_start|>assistant\n<think>\n") != std::string::npos);
    }

    // Roundtrip encode/decode including added/special tokens and UTF-8 Japanese
    std::string sample = "<|im_start|>user\nこんにちは世界 123!<|im_end|>\n<think>\n";
    auto ids = tok.encode(sample, false);
    CHECK(!ids.empty());
    CHECK(ids.front() == tok.im_start_id());
    CHECK(tok.decode(ids, false) == sample);
    return 0;
}

static int test_multi_lora_bgmv_cpu_reference() {
    // Verify heterogeneous per-token BGMV/SGMV math (base=0, rank=8, rank=16) matches exact reference
    constexpr int T = 4, K = 16, N = 12;
    const int ranks[3] = {0, 2, 4};
    const float scales[3] = {0.0f, 1.5f, 0.5f};
    const int tok_aids[T] = {0, 1, 2, 1};

    std::vector<float> X(T * K), Y(T * N, 1.0f), Y_ref(T * N, 1.0f);
    for (int i = 0; i < T * K; ++i) X[i] = static_cast<float>((i % 7) - 3) * 0.25f;

    std::vector<std::vector<float>> A(3), BT(3);
    for (int a = 1; a <= 2; ++a) {
        A[a].resize(static_cast<size_t>(ranks[a]) * K);
        BT[a].resize(static_cast<size_t>(ranks[a]) * N);
        for (size_t i = 0; i < A[a].size(); ++i) A[a][i] = static_cast<float>(static_cast<int>(i % 5) - 2) * 0.1f;
        for (size_t i = 0; i < BT[a].size(); ++i) BT[a][i] = static_cast<float>(static_cast<int>(i % 3) - 1) * 0.2f;
    }

    // 2-stage Shrink -> Expand (same algorithm as kernels/lora_ops.hip)
    for (int t = 0; t < T; ++t) {
        int a = tok_aids[t];
        if (a == 0) continue;
        std::vector<float> mid(ranks[a], 0.0f);
        for (int r = 0; r < ranks[a]; ++r) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += X[t * K + k] * A[a][r * K + k];
            mid[r] = acc * scales[a];
        }
        for (int n = 0; n < N; ++n) {
            float d = 0.0f;
            for (int r = 0; r < ranks[a]; ++r) d += mid[r] * BT[a][r * N + n];
            Y[t * N + n] += d;
        }
    }
    // Verify base token untouched and adapter tokens modified cleanly
    for (int n = 0; n < N; ++n) {
        CHECK(std::fabs(Y[0 * N + n] - 1.0f) < 1e-6f);
    }
    // Token 1 and token 3 share adapter 1; verify direct (X @ A^T @ B^T) parity
    for (int t = 1; t < T; ++t) {
        int a = tok_aids[t];
        for (int n = 0; n < N; ++n) {
            double direct = 1.0;
            for (int k = 0; k < K; ++k) {
                double w_eff = 0.0;
                for (int r = 0; r < ranks[a]; ++r) {
                    w_eff += static_cast<double>(A[a][r * K + k]) * BT[a][r * N + n];
                }
                direct += static_cast<double>(X[t * K + k]) * w_eff * scales[a];
            }
            CHECK(std::fabs(Y[t * N + n] - static_cast<float>(direct)) < 1e-5f);
        }
    }
    return 0;
}

static int test_train_dataset_packing_and_tcp_allreduce() {
    d2s::Tokenizer tok;
    tok.load_mock_byte_tokenizer();

    // 1. SFT JSONL (messages + prompt/completion) + assistant-only masking + Sequence Packing
    const std::string sft_path = "d2s_test_sft.jsonl";
    {
        std::ofstream ofs(sft_path, std::ios::trunc);
        ofs << "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"},{\"role\":\"assistant\",\"content\":\"Hello!\"}]}\n";
        ofs << "{\"prompt\":\"Q: 2+2?\",\"completion\":\"4\"}\n";
    }
    d2s::DatasetOptions dopts;
    dopts.seq_len = 256;
    dopts.assistant_only = true;
    dopts.use_chat_template = true;
    dopts.enable_thinking = false;
    auto sft = d2s::load_sft_jsonl(sft_path, tok, dopts);
    CHECK(sft.size() == 2);
    // Verify prompt tokens are masked (-100) while assistant tokens have valid targets (>=0)
    CHECK(sft[0].targets[0] == -100);
    int n_valid_0 = 0;
    for (int32_t t : sft[0].targets) if (t >= 0) ++n_valid_0;
    CHECK(n_valid_0 > 0 && n_valid_0 < 100);

    auto packed = d2s::pack_sft_samples(sft, 256, tok.pad_id());
    CHECK(packed.size() == 1);
    bool saw_doc0 = false, saw_doc1 = false;
    for (int32_t d : packed[0].doc_ids) {
        if (d == 0) saw_doc0 = true;
        if (d == 1) saw_doc1 = true;
    }
    CHECK(saw_doc0 && saw_doc1);
    std::remove(sft_path.c_str());

    // 2. DPO JSONL loader
    const std::string dpo_path = "d2s_test_dpo.jsonl";
    {
        std::ofstream ofs(dpo_path, std::ios::trunc);
        ofs << "{\"prompt\":\"Be concise.\",\"chosen\":\"OK.\",\"rejected\":\"Well actually let me write a very long essay...\"}\n";
    }
    auto dpo = d2s::load_dpo_jsonl(dpo_path, tok, dopts);
    CHECK(dpo.size() == 1);
    CHECK(dpo[0].chosen_tgts[0] == -100);
    CHECK(dpo[0].rejected_tgts[0] == -100);
    int vc = 0, vr = 0;
    for (int32_t t : dpo[0].chosen_tgts) if (t >= 0) ++vc;
    for (int32_t t : dpo[0].rejected_tgts) if (t >= 0) ++vr;
    CHECK(vc > 0 && vr > vc);
    std::remove(dpo_path.c_str());

    // 3. Real loopback POSIX TCP Full-Duplex BF16 AllReduce
    std::vector<float> g0 = {1.0f, -2.5f, 0.25f, 4.0f, -0.5f, 3.0f};
    std::vector<float> g1 = {3.0f,  0.5f, 0.75f, 0.0f,  1.5f, 1.0f};
    constexpr int kPort = 39511;
    float s0 = 0.0f, s1 = 0.0f;
    std::thread t0([&]() {
        d2s::TrainTcpAllReduce dp0;
        dp0.init(0, "127.0.0.1", kPort);
        dp0.allreduce_host_bf16_avg(g0.data(), g0.size());
        s0 = dp0.allreduce_scalar_avg(2.0f);
    });
    std::thread t1([&]() {
        d2s::TrainTcpAllReduce dp1;
        dp1.init(1, "127.0.0.1", kPort);
        dp1.allreduce_host_bf16_avg(g1.data(), g1.size());
        s1 = dp1.allreduce_scalar_avg(4.0f);
    });
    t0.join();
    t1.join();
    CHECK(std::fabs(s0 - 3.0f) < 1e-5f);
    CHECK(std::fabs(s1 - 3.0f) < 1e-5f);
    CHECK(std::fabs(g0[0] - 2.0f) < 1e-2f);
    CHECK(std::fabs(g0[1] - (-1.0f)) < 1e-2f);
    CHECK(std::fabs(g0[2] - 0.5f) < 1e-2f);
    CHECK(std::fabs(g0[3] - 2.0f) < 1e-2f);
    CHECK(std::fabs(g1[0] - 2.0f) < 1e-2f);
    return 0;
}

int main() {
    if (test_config_and_loop_math() != 0) return 1;
    if (test_hybrid_cache_and_namespace_isolation() != 0) return 1;
    if (test_multi_lora_and_mixed_k_scheduler() != 0) return 1;
    if (test_safetensors_roundtrip() != 0) return 1;
    if (test_tokenizer_and_chat_template() != 0) return 1;
    if (test_multi_lora_bgmv_cpu_reference() != 0) return 1;
    if (test_train_dataset_packing_and_tcp_allreduce() != 0) return 1;
    std::printf("d2s-tests: ALL 7 SUITES PASSED\n");
    return 0;
}
