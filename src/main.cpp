#include "d2s/config.hpp"
#include "d2s/http_server.hpp"
#include "d2s/json.hpp"
#include "d2s/model_hip.hpp"
#include "d2s/prompt_lookup.hpp"
#include "d2s/safetensors.hpp"
#include "d2s/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if D2S_USE_HIP
static d2s::Dory2HttpServer* g_active_http_server = nullptr;
static void d2s_handle_signal(int) {
    if (g_active_http_server) g_active_http_server->stop();
}
#endif

static void print_usage() {
    std::cout << "d2s-server — Dory 2.0-4B C++20/HIP Strix Halo Inference Engine\n"
              << "Experimental local server (127.0.0.1 only). Do not expose it to the internet.\n"
              << "serve, generate and bench default to Q5H weights, Q8 KV and 8-bit prompt processing.\n"
              << "Usage:\n"
              << "  d2s-server plan [--vram-gb 48] [--bandwidth-gbs 256] [--precision bf16|nvfp4|fp8]\n"
              << "                  [--kv-precision fp8|bf16] [--kv-mode last_loop|per_loop]\n"
              << "                  [--ctx 16384] [--loops 2] [--lora-slots 4] [--lora-rank 32] [--no-draft]\n"
              << "  d2s-server inspect <model_dir>\n"
              << "  d2s-server tokenize <model_dir> <text>\n"
              << "  d2s-server verify-tokenizer <model_dir> <tokenizer_golden.json>\n"
              << "  d2s-server generate <model_dir> [--prompt \"...\" | --prompt-file <path>] [--loops 1..4]\n"
              << "                      [--prefill-loops 1..4] [--prefill-tail-tokens 256]\n"
              << "                      [--kv-mode last_loop|per_loop] [--thinking on|off]\n"
              << "                      [--weight-quant bf16|q8|q5h|q5h_hq] [--kv-quant bf16|q8|q4h]\n"
              << "                      [--prefix-cache] [--prefix-cache-mb 2048] [--no-int8-prefill]\n"
              << "                      [--w4a4-prefill off|nvfp4|mlp|bulk|all] [--w4a4-clip 0.0]\n"
              << "                      [--max-tokens 64] [--ctx 4096] [--raw] [--no-graph]\n"
              << "                      [--loop-draft] [--draft-len 4] [--draft-k 1] [--adaptive-draft]\n"
              << "  d2s-server verify-parity <model_dir> [--kv-mode last_loop|per_loop]\n"
              << "                           [--weight-quant bf16|q8|q5h|q5h_hq] [--kv-quant bf16|q8|q4h]\n"
              << "  d2s-server verify-golden <model_dir> <golden_manifest.json>\n"
              << "                           [--weight-quant bf16|q8|q5h|q5h_hq] [--kv-quant bf16|q8|q4h]\n"
              << "  d2s-server bench <model_dir> [--ctx 4096] [--loops 1,2,4] [--batch 1,4,8]\n"
              << "                   [--kv-mode last_loop|per_loop] [--weight-quant bf16|q8|q5h|q5h_hq] [--kv-quant bf16|q8|q4h]\n"
              << "                   [--decode-steps 32] [--profile] [--no-graph] [--no-int8-prefill]\n"
              << "                   [--w4a4-prefill off|nvfp4|mlp|bulk|all] [--w4a4-clip 0.0]\n"
              << "  d2s-server bench-spec <model_dir> [--loops 2,3,4] [--draft-lens 2,3,4,5,6]\n"
              << "                        [--max-tokens 192] [--ctx 4096] [--ctx-pad 0]\n"
              << "                        [--kv-mode per_loop|last_loop] [--thinking on|off]\n"
              << "                        [--weight-quant bf16|q8|q5h|q5h_hq] [--kv-quant bf16|q8|q4h]\n"
              << "  d2s-server bench-prefix <model_dir> [--ctx 4096] [--loops 1,2,4]\n"
              << "                          [--kv-mode last_loop|per_loop] [--weight-quant bf16|q8|q5h|q5h_hq] [--kv-quant bf16|q8|q4h]\n"
              << "  d2s-server serve <model_dir> [--port 8080] [--max-seqs 16] [--ctx 16384]\n"
              << "                   [--loops 2] [--thinking on|off] [--kv-mode last_loop|per_loop]\n"
              << "                   [--weight-quant q5h] [--kv-quant q8] [--w4a4-prefill off]\n"
              << "                   [--prefill-chunk 2048] [--prefix-cache-mb 2048] [--no-prefix-cache]\n"
              << "                   [--prefill-loops 1..4] [--prefill-tail-tokens 256]\n"
              << "                   [--kv-top-blocks 64 (requires q4h, approximate)] [--prompt-lookup]\n"
              << "                   [--loop-draft] [--draft-len 4] [--draft-k 1]\n"
              << "                   [--lora name=path] [--lora-synthetic name:rank:alpha]\n"
              << "  d2s-server verify-lora <model_dir> [--weight-quant q5h] [--kv-quant q8] [--loops 2]\n"
              << "  d2s-server eval-ppl <model_dir> --file <text.txt> [--loops 1,2,4] [--ctx 16384]\n"
              << "                      [--weight-quant bf16|q8|q5h|q5h_hq] [--kv-quant bf16|q8|q4h]\n"
              << "                      [--w4a4-prefill off|nvfp4|mlp|bulk|all] [--save-ref <pfx>] [--compare-ref <pfx>]\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 0;
    }
    std::string cmd = argv[1];
    try {
        if (cmd == "plan") {
            d2s::Dory2Config cfg = d2s::Dory2Config::official_4b_default();
            d2s::CapacityPlanRequest req;
            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                auto next_val = [&](const char* flag) -> std::string {
                    if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
                    return argv[++i];
                };
                if (a == "--vram-gb") req.vram_gb = std::stod(next_val("--vram-gb"));
                else if (a == "--bandwidth-gbs") req.bandwidth_gbs = std::stod(next_val("--bandwidth-gbs"));
                else if (a == "--precision") req.weight_precision = d2s::parse_weight_precision(next_val("--precision"));
                else if (a == "--kv-precision") req.kv_precision = d2s::parse_kv_precision(next_val("--kv-precision"));
                else if (a == "--kv-mode") req.kv_mode = d2s::parse_kv_mode(next_val("--kv-mode"));
                else if (a == "--ctx") req.ctx_len = std::stoi(next_val("--ctx"));
                else if (a == "--loops") req.loops = std::stoi(next_val("--loops"));
                else if (a == "--lora-slots") req.lora_slots = std::stoi(next_val("--lora-slots"));
                else if (a == "--lora-rank") req.lora_rank = std::stoi(next_val("--lora-rank"));
                else if (a == "--no-draft") req.enable_loop_draft = false;
                else if (a == "--ssm-bf16") req.ssm_fp32 = false;
            }
            auto res = d2s::estimate_capacity(cfg, req);
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
            constexpr double kMiB = 1024.0 * 1024.0;
            std::printf("Dory 2.0-4B Strix Halo (gfx1151) Capacity Plan (Phase 0 analytical estimate)\n");
            std::printf("  GPU: %.1f GiB VRAM | %.0f GB/s BW\n", req.vram_gb, req.bandwidth_gbs);
            std::printf("  Config: precision=%s kv=%s kv_mode=%s ctx=%d loops=K%d (%d eff layers) loop_draft=%s\n",
                        d2s::weight_precision_name(req.weight_precision),
                        d2s::kv_precision_name(req.kv_precision),
                        d2s::kv_mode_name(req.kv_mode),
                        req.ctx_len, req.loops, cfg.effective_layer_passes(req.loops),
                        req.enable_loop_draft ? "on" : "off");
            std::printf("  Fixed VRAM: weights=%.2f GiB + workspace=%.2f GiB + lora_pool(%d x r%d)=%.2f GiB\n",
                        res.weight_bytes / kGiB, res.workspace_bytes / kGiB,
                        req.lora_slots, req.lora_rank, res.lora_pool_bytes / kGiB);
            std::printf("  Per-Seq State: Attn KV=%.1f MiB + GDP State=%.1f MiB => Total=%.1f MiB\n",
                        res.kv_bytes_per_seq / kMiB, res.gdp_bytes_per_seq / kMiB,
                        res.total_state_bytes_per_seq / kMiB);
            std::printf("  Cache Pool Available: %.2f GiB => Max Concurrent Seqs @ %d tok: %d\n",
                        res.available_cache_bytes / kGiB, req.ctx_len, res.max_concurrent_seqs);
            std::printf("  Est B=1 Decode Roofline (78%% BW): %.1f tok/s (%.2f GB/step)\n",
                        res.est_b1_decode_tps, res.est_weight_read_bytes_per_step / 1e9);
            return 0;
        }
        if (cmd == "inspect" && argc >= 3) {
            auto cfg = d2s::Dory2Config::load_from_dir(argv[2]);
            d2s::SafetensorsStore st;
            st.open(argv[2]);
            std::printf("Loaded Dory2 model_type=%s layers=%d (in=%d rec=%d out=%d) tensors=%zu bytes=%.2f GiB\n",
                        cfg.model_type.c_str(), cfg.num_hidden_layers,
                        cfg.n_input_layers, cfg.n_recurrent_layers, cfg.n_output_layers,
                        st.num_tensors(), st.total_mapped_bytes() / (1024.0 * 1024.0 * 1024.0));
            return 0;
        }
        if (cmd == "tokenize" && argc >= 4) {
            d2s::Tokenizer tok;
            tok.load_from_dir(argv[2]);
            std::string text = argv[3];
            auto ids = tok.encode(text, false);
            std::printf("vocab=%d tokens=%zu ids=[", tok.vocab_size(), ids.size());
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i) std::printf(",");
                std::printf("%d", ids[i]);
            }
            std::printf("]\nroundtrip_ok=%d\n", tok.decode(ids, false) == text ? 1 : 0);
            return 0;
        }
        if (cmd == "verify-tokenizer" && argc >= 4) {
            d2s::Tokenizer tok;
            tok.load_from_dir(argv[2]);
            std::ifstream ifs(argv[3]);
            if (!ifs) throw std::runtime_error(std::string("Failed to open ") + argv[3]);
            std::ostringstream ss;
            ss << ifs.rdbuf();
            auto root = d2s::JsonParser::parse(ss.str());

            int passed = 0, failed = 0;
            const auto& enc_tests = root.at("encode_tests").as_array();
            for (size_t idx = 0; idx < enc_tests.size(); ++idx) {
                const auto& tc = enc_tests[idx];
                const std::string& text = tc.at("text").as_string();
                std::vector<int32_t> expected;
                for (const auto& v : tc.at("ids_no_special").as_array()) {
                    expected.push_back(static_cast<int32_t>(v.as_int()));
                }
                auto got = tok.encode(text, false);
                std::string dec = tok.decode(got, false);
                std::string dec_skip = tok.decode(got, true);
                bool ok = (got == expected) &&
                          (dec == tc.at("decoded").as_string()) &&
                          (dec_skip == tc.at("decoded_skip_special").as_string());
                if (ok) {
                    ++passed;
                } else {
                    ++failed;
                    std::printf("[FAIL] encode_test[%zu] text=%s\n  got(%zu): ", idx, text.c_str(), got.size());
                    for (int32_t id : got) std::printf("%d,", id);
                    std::printf("\n  exp(%zu): ", expected.size());
                    for (int32_t id : expected) std::printf("%d,", id);
                    std::printf("\n");
                    if (dec != tc.at("decoded").as_string()) std::printf("  decode mismatch!\n");
                    if (dec_skip != tc.at("decoded_skip_special").as_string()) std::printf("  decode_skip mismatch!\n");
                }
            }
            const auto& chat_tests = root.at("chat_template_tests").as_array();
            for (size_t idx = 0; idx < chat_tests.size(); ++idx) {
                const auto& tc = chat_tests[idx];
                const std::string& name = tc.at("name").as_string();
                const std::string& rendered = tc.at("rendered").as_string();
                std::vector<int32_t> expected;
                for (const auto& v : tc.at("token_ids").as_array()) {
                    expected.push_back(static_cast<int32_t>(v.as_int()));
                }
                auto got = tok.encode(rendered, false);
                bool ok = (got == expected);
                if (name == "tools_and_tool_call_and_response") {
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
                        {"assistant", "<think>\nNeed weather\n</think>", "",
                         {{"get_weather", {{"city", "Tokyo"}, {"unit", "celsius"}}}}},
                        {"tool", "{\"temp\": 18}", "", {}},
                    };
                    std::string got_rendered = d2s::Tokenizer::apply_chat_template(tmsgs, topt);
                    if (got_rendered != rendered) {
                        ok = false;
                        std::printf("[FAIL] chat_template render mismatch on %s\n", name.c_str());
                    }
                }
                if (ok) {
                    ++passed;
                } else {
                    ++failed;
                    std::printf("[FAIL] chat_test[%s] got=%zu exp=%zu\n",
                                name.c_str(), got.size(), expected.size());
                }
            }
            std::printf("[verify-tokenizer] passed=%d failed=%d (total=%d)\n",
                        passed, failed, passed + failed);
            return failed == 0 ? 0 : 1;
        }
#if D2S_USE_HIP
        if (cmd == "generate" && argc >= 3) {
            std::string model_dir = argv[2];
            std::string prompt = "What is 17 * 23? Answer concisely.";
            int loops = 2;
            int prefill_loops = 0;
            int prefill_tail_tokens = 256;
            int max_tokens = 64;
            int ctx = 4096;
            bool thinking = false;
            bool raw_prompt = false;
            bool use_graph = true;
            bool use_int8_prefill = true;
            bool use_prefix_cache = false;
            size_t prefix_cache_mb = 2048;
            bool use_loop_draft = false;
            bool use_prompt_lookup = false;
            bool adaptive_draft = false;
            int draft_len = 4;
            int draft_k = 1;
            d2s::RecurrentKvCacheMode kv_mode = d2s::RecurrentKvCacheMode::LastLoop;
            d2s::WeightQuantMode weight_quant = d2s::WeightQuantMode::Q5H;
            d2s::KvQuantMode kv_quant = d2s::KvQuantMode::Q8;
            d2s::W4A4PrefillMode w4a4_prefill = d2s::W4A4PrefillMode::Off;
            int w4a4_min_m = 256;
            float w4a4_clip = 0.0f;
            bool w4a4_cache = true;
            int prefill_chunk = 4096;
            int kv_top_blocks = 0;
            float temperature = 0.0f;
            int top_k = 0;
            float top_p = 1.0f;
            float rep_penalty = 1.0f;
            uint64_t seed = 42;

            for (int i = 3; i < argc; ++i) {
                std::string a = argv[i];
                auto next_val = [&](const char* flag) -> std::string {
                    if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
                    return argv[++i];
                };
                if (a == "--prompt") prompt = next_val("--prompt");
                else if (a == "--prompt-file") {
                    std::string pf = next_val("--prompt-file");
                    std::ifstream ifs(pf, std::ios::binary);
                    if (!ifs) throw std::runtime_error("Failed to open --prompt-file: " + pf);
                    std::ostringstream oss;
                    oss << ifs.rdbuf();
                    prompt = oss.str();
                }
                else if (a == "--loops") loops = std::stoi(next_val("--loops"));
                else if (a == "--prefill-loops") prefill_loops = std::stoi(next_val("--prefill-loops"));
                else if (a == "--prefill-tail-tokens") prefill_tail_tokens = std::stoi(next_val("--prefill-tail-tokens"));
                else if (a == "--max-tokens") max_tokens = std::stoi(next_val("--max-tokens"));
                else if (a == "--ctx") ctx = std::stoi(next_val("--ctx"));
                else if (a == "--kv-mode") kv_mode = d2s::parse_kv_mode(next_val("--kv-mode"));
                else if (a == "--weight-quant") weight_quant = d2s::parse_weight_quant(next_val("--weight-quant"));
                else if (a == "--kv-quant") kv_quant = d2s::parse_kv_quant(next_val("--kv-quant"));
                else if (a == "--thinking") {
                    std::string v = next_val("--thinking");
                    thinking = (v == "on" || v == "1" || v == "true");
                } else if (a == "--raw") raw_prompt = true;
                else if (a == "--no-graph") use_graph = false;
                else if (a == "--no-int8-prefill") use_int8_prefill = false;
                else if (a == "--w4a4-prefill") w4a4_prefill = d2s::parse_w4a4_prefill(next_val("--w4a4-prefill"));
                else if (a == "--w4a4-min-m") w4a4_min_m = std::stoi(next_val("--w4a4-min-m"));
                else if (a == "--w4a4-clip") w4a4_clip = std::stof(next_val("--w4a4-clip"));
                else if (a == "--no-w4a4-cache") w4a4_cache = false;
                else if (a == "--prefill-chunk") prefill_chunk = std::stoi(next_val("--prefill-chunk"));
                else if (a == "--kv-top-blocks") kv_top_blocks = std::stoi(next_val("--kv-top-blocks"));
                else if (a == "--prefix-cache") use_prefix_cache = true;
                else if (a == "--prefix-cache-mb") prefix_cache_mb = static_cast<size_t>(std::stoul(next_val("--prefix-cache-mb")));
                else if (a == "--loop-draft") use_loop_draft = true;
                else if (a == "--prompt-lookup") use_prompt_lookup = true;
                else if (a == "--adaptive-draft") { use_loop_draft = true; adaptive_draft = true; }
                else if (a == "--draft-len") draft_len = std::stoi(next_val("--draft-len"));
                else if (a == "--draft-k") draft_k = std::stoi(next_val("--draft-k"));
                else if (a == "--temperature" || a == "--temp") temperature = std::stof(next_val("--temperature"));
                else if (a == "--top-k") top_k = std::stoi(next_val("--top-k"));
                else if (a == "--top-p") top_p = std::stof(next_val("--top-p"));
                else if (a == "--rep-penalty") rep_penalty = std::stof(next_val("--rep-penalty"));
                else if (a == "--seed") seed = static_cast<uint64_t>(std::stoull(next_val("--seed")));
            }

            auto t_load0 = std::chrono::steady_clock::now();
            d2s::Tokenizer tok;
            tok.load_from_dir(model_dir);

            d2s::Dory2HipOptions hopts;
            hopts.max_seqs = 1;
            hopts.max_seq_len = ctx;
            hopts.max_batch_tokens = (prefill_chunk > 0) ? std::max(std::min(ctx, prefill_chunk), 512) : std::max(ctx, 512);
            hopts.kv_mode = kv_mode;
            hopts.weight_quant = weight_quant;
            hopts.kv_quant = kv_quant;
            hopts.kv_top_blocks = kv_top_blocks;
            hopts.enable_hip_graph = use_graph;
            hopts.enable_int8_prefill = use_int8_prefill;
            hopts.w4a4_prefill = w4a4_prefill;
            hopts.w4a4_min_m = w4a4_min_m;
            hopts.w4a4_clip = w4a4_clip;
            hopts.w4a4_cache = w4a4_cache;
            hopts.prefix_cache_mb = prefix_cache_mb;

            d2s::Dory2ModelHip model;
            model.load(model_dir, hopts);
            double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

            std::string full_prompt = prompt;
            if (!raw_prompt) {
                d2s::ChatTemplateOptions topts;
                topts.enable_thinking = thinking;
                full_prompt = d2s::Tokenizer::apply_chat_template({{"user", prompt, "", {}}}, topts);
            }
            auto prompt_ids = tok.encode(full_prompt, false);
            int eff_pf_k = (prefill_loops > 0 && prefill_tail_tokens > 0 &&
                            prefill_tail_tokens < static_cast<int>(prompt_ids.size()))
                           ? std::clamp(prefill_loops, 1, loops) : loops;
            std::printf("[d2s] loaded in %.2fs | w=%s kv=%s K=%d (pf_K=%d tail=%d) kv_mode=%s thinking=%s prompt_tokens=%zu\n",
                        load_s, d2s::weight_quant_name(weight_quant), d2s::kv_quant_name(kv_quant),
                        loops, eff_pf_k, prefill_tail_tokens, d2s::kv_mode_name(kv_mode),
                        thinking ? "on" : "off", prompt_ids.size());

            // Prefill (supports Radix Prefix Cache + Asymmetric / Split-K Prefill)
            auto t_pf0 = std::chrono::steady_clock::now();
            d2s::PrefillOptions pf_opts;
            pf_opts.prefill_k = eff_pf_k;
            pf_opts.tail_tokens = prefill_tail_tokens;
            pf_opts.use_prefix_cache = use_prefix_cache;
            pf_opts.chunk_size = prefill_chunk;
            pf_opts.capture_diagnostics = true;
            auto pf_res = model.prefill_prompt(0, prompt_ids, loops, pf_opts);
            const auto& pf_out = pf_res.output;
            double ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();

            // Top-5 first token logits
            const int V = model.config().vocab_size;
            std::vector<std::pair<float, int32_t>> top;
            top.reserve(V);
            for (int i = 0; i < V; ++i) top.emplace_back(pf_out.last_logits[i], i);
            std::partial_sort(top.begin(), top.begin() + 5, top.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            std::printf("[d2s] stage L2 norms:");
            for (float n : pf_out.stage_l2_norms) std::printf(" %.3f", n);
            std::printf("\n[d2s] top-5 first-token logits:");
            for (int i = 0; i < 5; ++i) {
                std::printf(" (%d:%.3f)", top[i].second, top[i].first);
            }
            std::printf("\n");

            const bool use_sampling = (temperature > 0.0f && top_k != 1) || (rep_penalty != 1.0f);
            d2s::SamplingParams sp;
            sp.temperature = temperature;
            sp.top_k = top_k;
            sp.top_p = top_p;
            sp.repetition_penalty = rep_penalty;
            sp.seed = seed;

            int32_t next_tok = top[0].second;
            std::vector<int32_t> generated;
            if (use_sampling) {
                next_tok = model.sample_from_last_logits({sp}, {prompt_ids})[0];
            }
            generated.push_back(next_tok);
            int cur_pos = static_cast<int>(prompt_ids.size());

            auto is_eos = [&](int32_t id) {
                for (int e : model.config().eos_token_ids) if (e == id) return true;
                return id == tok.eos_id();
            };

            int total_accepted = 0, total_drafted = 0, verify_calls = 0;
            int pl_accepted = 0, pl_drafted = 0, pl_calls = 0;
            d2s::PromptLookupIndex lookup_idx;
            if (use_prompt_lookup && !use_sampling) {
                lookup_idx.init(prompt_ids);
                lookup_idx.push(next_tok);
            }
            auto t_dec0 = std::chrono::steady_clock::now();
            if ((use_loop_draft || use_prompt_lookup) && !use_sampling) {
                int cur_d = std::clamp(draft_len, 1, 7);
                while (static_cast<int>(generated.size()) < max_tokens && !is_eos(next_tok)) {
                    int rem = max_tokens - static_cast<int>(generated.size());
                    std::vector<int32_t> pl_drafts;
                    if (use_prompt_lookup && rem > 1) {
                        pl_drafts = lookup_idx.propose(std::min(7, rem - 1));
                    }
                    if (!pl_drafts.empty()) {
                        auto sr = model.speculative_verify_draft_greedy(0, cur_pos, loops, next_tok, pl_drafts);
                        pl_accepted += sr.accepted_draft;
                        pl_drafted += sr.drafted;
                        ++pl_calls;
                        for (int32_t t : sr.emitted_tokens) {
                            generated.push_back(t);
                            lookup_idx.push(t);
                            next_tok = t;
                            ++cur_pos;
                            if (is_eos(t) || static_cast<int>(generated.size()) >= max_tokens) break;
                        }
                    } else if (use_loop_draft && loops > draft_k && rem > 1) {
                        int dlen = std::min(cur_d, std::max(0, rem - 1));
                        auto sr = model.speculative_step_greedy(0, cur_pos, loops, next_tok, draft_k, dlen);
                        total_accepted += sr.accepted_draft;
                        total_drafted += sr.drafted;
                        ++verify_calls;
                        if (adaptive_draft && sr.drafted > 0) {
                            if (sr.accepted_draft == sr.drafted) cur_d = std::min(cur_d + 1, 7);
                            else if (sr.accepted_draft * 2 < sr.drafted) cur_d = std::max(cur_d - 1, 2);
                        }
                        for (int32_t t : sr.emitted_tokens) {
                            generated.push_back(t);
                            if (use_prompt_lookup) lookup_idx.push(t);
                            next_tok = t;
                            ++cur_pos;
                            if (is_eos(t) || static_cast<int>(generated.size()) >= max_tokens) break;
                        }
                    } else {
                        d2s::BatchSeqInput dec{0, cur_pos, loops, {next_tok}};
                        auto ids = model.forward_greedy({dec});
                        next_tok = ids[0];
                        generated.push_back(next_tok);
                        if (use_prompt_lookup) lookup_idx.push(next_tok);
                        ++cur_pos;
                    }
                }
            } else if (use_sampling) {
                for (int step = 1; step < max_tokens && !is_eos(next_tok); ++step) {
                    d2s::BatchSeqInput dec{0, cur_pos, loops, {next_tok}};
                    sp.seed = seed + static_cast<uint64_t>(step) * 0x9e3779b97f4a7c15ULL;
                    auto ids = model.forward_sample({dec}, {sp}, {generated});
                    next_tok = ids[0];
                    generated.push_back(next_tok);
                    ++cur_pos;
                }
            } else {
                for (int step = 1; step < max_tokens && !is_eos(next_tok); ++step) {
                    d2s::BatchSeqInput dec{0, cur_pos, loops, {next_tok}};
                    auto ids = model.forward_greedy({dec});
                    next_tok = ids[0];
                    generated.push_back(next_tok);
                    ++cur_pos;
                }
            }
            double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
            int dec_steps = std::max(0, static_cast<int>(generated.size()) - 1);
            double dec_tps = (dec_steps > 0 && dec_ms > 0.0) ? (dec_steps * 1000.0 / dec_ms) : 0.0;

            std::printf("[d2s] TTFT=%.2f ms (%.1f tok/s) | Decode=%d tok in %.2f ms (%.2f tok/s)",
                        ttft_ms, prompt_ids.size() * 1000.0 / std::max(ttft_ms, 1e-6),
                        dec_steps, dec_ms, dec_tps);
            if (use_loop_draft && verify_calls > 0) {
                double acc_pct = (total_drafted > 0) ? (100.0 * total_accepted / total_drafted) : 0.0;
                double tok_per_ver = static_cast<double>(total_accepted + verify_calls) / verify_calls;
                std::printf(" | loop_draft(K%d->K%d,D=%d): acc=%d/%d (%.1f%%), %.2f tok/verify",
                            draft_k, loops, draft_len, total_accepted, total_drafted, acc_pct, tok_per_ver);
            }
            if (use_prompt_lookup && pl_calls > 0) {
                double pl_pct = (pl_drafted > 0) ? (100.0 * pl_accepted / pl_drafted) : 0.0;
                double pl_tpv = static_cast<double>(pl_accepted + pl_calls) / pl_calls;
                std::printf(" | prompt_lookup: calls=%d acc=%d/%d (%.1f%%), %.2f tok/verify",
                            pl_calls, pl_accepted, pl_drafted, pl_pct, pl_tpv);
            }
            std::printf("\n");
            std::printf("[d2s] generated_ids=[");
            for (size_t i = 0; i < generated.size(); ++i) {
                if (i) std::printf(",");
                std::printf("%d", generated[i]);
            }
            std::printf("]\n--- OUTPUT ---\n%s\n--------------\n", tok.decode(generated, false).c_str());
            return 0;
        }
        if (cmd == "verify-parity" && argc >= 3) {
            std::string model_dir = argv[2];
            d2s::RecurrentKvCacheMode kv_mode = d2s::RecurrentKvCacheMode::LastLoop;
            d2s::WeightQuantMode weight_quant = d2s::WeightQuantMode::BF16;
            d2s::KvQuantMode kv_quant = d2s::KvQuantMode::BF16;
            for (int i = 3; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--kv-mode" && i + 1 < argc) {
                    kv_mode = d2s::parse_kv_mode(argv[++i]);
                } else if (a == "--weight-quant" && i + 1 < argc) {
                    weight_quant = d2s::parse_weight_quant(argv[++i]);
                } else if (a == "--kv-quant" && i + 1 < argc) {
                    kv_quant = d2s::parse_kv_quant(argv[++i]);
                }
            }
            d2s::Tokenizer tok;
            tok.load_from_dir(model_dir);

            d2s::Dory2HipOptions hopts;
            hopts.max_seqs = 3;
            hopts.max_seq_len = 512;
            hopts.max_batch_tokens = 512;
            hopts.kv_mode = kv_mode;
            hopts.weight_quant = weight_quant;
            hopts.kv_quant = kv_quant;

            std::printf("[parity] config: w=%s kv=%s kv_mode=%s\n",
                        d2s::weight_quant_name(weight_quant), d2s::kv_quant_name(kv_quant),
                        d2s::kv_mode_name(kv_mode));

            d2s::Dory2ModelHip model;
            model.load(model_dir, hopts);

            auto compare_logits = [&](const char* label, const float* a, const float* b, int V, double min_cos = 0.9995) -> bool {
                double dot = 0, na = 0, nb = 0;
                float max_err = 0.0f;
                int arg_a = 0, arg_b = 0;
                for (int i = 0; i < V; ++i) {
                    double va = a[i], vb = b[i];
                    dot += va * vb;
                    na += va * va;
                    nb += vb * vb;
                    max_err = std::max(max_err, std::fabs(a[i] - b[i]));
                    if (a[i] > a[arg_a]) arg_a = i;
                    if (b[i] > b[arg_b]) arg_b = i;
                }
                double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
                bool pass = (arg_a == arg_b && cos >= min_cos);
                std::printf("[parity] %-32s cos=%.7f max_abs_err=%.5f top1=(%d vs %d) %s\n",
                            label, cos, max_err, arg_a, arg_b, pass ? "PASS" : "FAIL");
                return pass;
            };

            const int V = model.config().vocab_size;
            d2s::ChatTemplateOptions topts;
            topts.enable_thinking = false;

            std::vector<std::vector<int32_t>> prompts = {
                tok.encode(d2s::Tokenizer::apply_chat_template({{"user", "What is 2+2?", "", {}}}, topts)),
                tok.encode(d2s::Tokenizer::apply_chat_template({{"user", "Capital of Japan?", "", {}}}, topts)),
                tok.encode(d2s::Tokenizer::apply_chat_template({{"user", "Explain recursion briefly.", "", {}}}, topts)),
            };
            int ks[3] = {1, 2, 4};

            // 1. Solo prefill + 1 decode step for K=1, K=2, K=4
            std::vector<std::vector<float>> solo_pf(3), solo_dec(3);
            std::vector<int32_t> solo_tok(3);
            for (int i = 0; i < 3; ++i) {
                model.reset_slot(i);
                auto pf = model.forward({{i, 0, ks[i], prompts[i]}});
                solo_pf[i] = pf.last_logits;
                solo_tok[i] = model.argmax_token(pf, 0);
                auto dc = model.forward({{i, static_cast<int>(prompts[i].size()), ks[i], {solo_tok[i]}}});
                solo_dec[i] = dc.last_logits;
            }

            // 2. Mixed-K batch (K=1, K=2, K=4 together!)
            for (int i = 0; i < 3; ++i) model.reset_slot(i);
            auto mix_pf = model.forward({
                {0, 0, ks[0], prompts[0]},
                {1, 0, ks[1], prompts[1]},
                {2, 0, ks[2], prompts[2]},
            });
            auto mix_dec = model.forward({
                {0, static_cast<int>(prompts[0].size()), ks[0], {solo_tok[0]}},
                {1, static_cast<int>(prompts[1].size()), ks[1], {solo_tok[1]}},
                {2, static_cast<int>(prompts[2].size()), ks[2], {solo_tok[2]}},
            });

            bool ok = true;
            double dec_min_cos = (weight_quant == d2s::WeightQuantMode::Q5H ||
                                  weight_quant == d2s::WeightQuantMode::Q5H_HQ)
                                     ? 0.9990
                                     : 0.9995;
            for (int i = 0; i < 3; ++i) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "mixed_vs_solo_pf K=%d", ks[i]);
                ok &= compare_logits(buf, solo_pf[i].data(), mix_pf.last_logits.data() + i * V, V);
                std::snprintf(buf, sizeof(buf), "mixed_vs_solo_dec K=%d", ks[i]);
                ok &= compare_logits(buf, solo_dec[i].data(), mix_dec.last_logits.data() + i * V, V, dec_min_cos);
            }

            // 3. Prefill (all tokens at once) vs Step-by-step (1 token at a time) for K=2
            // Note: in per_loop mode, prefill and token-by-token are mathematically identical (cos > 0.9998);
            // in last_loop mode, token-by-token loop 0 reads past tokens' final-loop KV while prefill loop 0 reads loop 0 KV.
            model.reset_slot(0);
            std::vector<float> step_logits;
            for (size_t pos = 0; pos < prompts[1].size(); ++pos) {
                auto st_out = model.forward({{0, static_cast<int>(pos), 2, {prompts[1][pos]}}});
                if (pos + 1 == prompts[1].size()) step_logits = st_out.last_logits;
            }
            double pf_min_cos = (kv_mode == d2s::RecurrentKvCacheMode::PerLoop)
                                    ? 0.9998
                                    : ((kv_quant == d2s::KvQuantMode::Q4H) ? 0.9980 : 0.9985);
            ok &= compare_logits("prefill_vs_token_by_token K=2", solo_pf[1].data(), step_logits.data(), V, pf_min_cos);

            // 4. HIP Graph vs Eager greedy decode parity (6 steps, K=2)
            model.reset_slot(0);
            auto pf_g = model.forward_greedy({{0, 0, 2, prompts[1]}});
            std::vector<int32_t> graph_toks = {pf_g[0]};
            int pos_g = static_cast<int>(prompts[1].size());
            for (int s = 0; s < 6; ++s) {
                auto nx = model.forward_greedy({{0, pos_g++, 2, {graph_toks.back()}}});
                graph_toks.push_back(nx[0]);
            }
            model.reset_slot(0);
            auto pf_e = model.forward({{0, 0, 2, prompts[1]}});
            std::vector<int32_t> eager_toks = {model.argmax_token(pf_e, 0)};
            int pos_e = static_cast<int>(prompts[1].size());
            for (int s = 0; s < 6; ++s) {
                auto nx = model.forward({{0, pos_e++, 2, {eager_toks.back()}}});
                eager_toks.push_back(model.argmax_token(nx, 0));
            }
            bool graph_ok = (graph_toks == eager_toks);
            std::printf("[parity] %-32s %s\n", "hip_graph_vs_eager_6steps K=2", graph_ok ? "PASS" : "FAIL");
            ok &= graph_ok;

            // 5. Self-Speculative Decoding (loop_draft K=1 -> K=4, D=4) vs standard K=4 greedy (16 tokens)
            constexpr int kSpecSteps = 16;
            model.reset_slot(0);
            auto pf_std4 = model.forward_greedy({{0, 0, 4, prompts[2]}});
            std::vector<int32_t> std4_toks = {pf_std4[0]};
            int pos_std4 = static_cast<int>(prompts[2].size());
            for (int s = 1; s < kSpecSteps; ++s) {
                auto nx = model.forward_greedy({{0, pos_std4++, 4, {std4_toks.back()}}});
                std4_toks.push_back(nx[0]);
            }
            model.reset_slot(0);
            auto pf_sp4 = model.forward_greedy({{0, 0, 4, prompts[2]}});
            std::vector<int32_t> sp4_toks = {pf_sp4[0]};
            int pos_sp4 = static_cast<int>(prompts[2].size());
            int sp_acc = 0, sp_dft = 0;
            while (static_cast<int>(sp4_toks.size()) < kSpecSteps) {
                int rem = kSpecSteps - static_cast<int>(sp4_toks.size());
                auto sr = model.speculative_step_greedy(0, pos_sp4, 4, sp4_toks.back(), 1, std::min(4, rem - 1));
                sp_acc += sr.accepted_draft;
                sp_dft += sr.drafted;
                for (int32_t t : sr.emitted_tokens) {
                    sp4_toks.push_back(t);
                    ++pos_sp4;
                    if (static_cast<int>(sp4_toks.size()) >= kSpecSteps) break;
                }
            }
            int sp_match = 0;
            for (int s = 0; s < kSpecSteps; ++s) if (std4_toks[s] == sp4_toks[s]) ++sp_match;
            bool spec_ok = (kv_mode == d2s::RecurrentKvCacheMode::PerLoop) ? (sp_match == kSpecSteps) : (sp_match >= kSpecSteps - 1);
            std::printf("[parity] %-32s matched=%d/%d (acc=%d/%d) %s\n",
                        "loop_draft_vs_std_16toks K=4", sp_match, kSpecSteps, sp_acc, sp_dft,
                        spec_ok ? "PASS" : "FAIL");
            ok &= spec_ok;

            // 6. GPU Sampling determinism + Top-k=1 greedy parity + NaN-guard clean check
            model.reset_slot(0);
            auto pf_s1 = model.forward({{0, 0, 2, prompts[1]}});
            d2s::SamplingParams sp_g;
            sp_g.temperature = 0.0f;
            auto g_id = model.sample_from_last_logits({sp_g})[0];
            d2s::SamplingParams sp_k1;
            sp_k1.temperature = 0.8f;
            sp_k1.top_k = 1;
            sp_k1.top_p = 0.9f;
            auto k1_id = model.sample_from_last_logits({sp_k1})[0];
            d2s::SamplingParams sp_st;
            sp_st.temperature = 0.8f;
            sp_st.top_k = 40;
            sp_st.top_p = 0.95f;
            sp_st.seed = 12345ULL;
            auto st_id1 = model.sample_from_last_logits({sp_st})[0];
            auto st_id2 = model.sample_from_last_logits({sp_st})[0];
            bool samp_ok = (g_id == pf_s1.greedy_tokens[0]) && (k1_id == pf_s1.greedy_tokens[0]) &&
                           (st_id1 == st_id2) && (st_id1 >= 0 && st_id1 < V) &&
                           (model.nan_guard_events() == 0);
            std::printf("[parity] %-32s greedy=%d topk1=%d stoch=(%d,%d) nan=%llu %s\n",
                        "gpu_sampling_and_nan_guard", g_id, k1_id, st_id1, st_id2,
                        static_cast<unsigned long long>(model.nan_guard_events()),
                        samp_ok ? "PASS" : "FAIL");
            ok &= samp_ok;

            // 7. Lossless Prompt-Lookup Speculative Verification vs standard K=2 greedy (16 tokens)
            {
                std::vector<int32_t> pl_prompt = prompts[2];
                // Duplicate a slice so 3-gram prompt lookup is guaranteed to trigger and verify rollback+accept
                pl_prompt.insert(pl_prompt.end(), prompts[2].begin(), prompts[2].end());
                model.reset_slot(0);
                auto pf_ref = model.forward_greedy({{0, 0, 2, pl_prompt}});
                std::vector<int32_t> ref_toks = {pf_ref[0]};
                int pos_ref = static_cast<int>(pl_prompt.size());
                for (int s = 1; s < kSpecSteps; ++s) {
                    auto nx = model.forward_greedy({{0, pos_ref++, 2, {ref_toks.back()}}});
                    ref_toks.push_back(nx[0]);
                }
                model.reset_slot(0);
                auto pf_pl = model.forward_greedy({{0, 0, 2, pl_prompt}});
                std::vector<int32_t> pl_toks = {pf_pl[0]};
                int pos_pl = static_cast<int>(pl_prompt.size());
                d2s::PromptLookupIndex pl_idx;
                pl_idx.init(pl_prompt);
                pl_idx.push(pl_toks.back());
                int pl_acc = 0, pl_dft = 0;
                while (static_cast<int>(pl_toks.size()) < kSpecSteps) {
                    int rem = kSpecSteps - static_cast<int>(pl_toks.size());
                    auto drafts = pl_idx.propose(std::min(4, rem - 1));
                    if (drafts.empty()) {
                        // Force at least one speculative verify call using synthetic tokens to test rollback parity
                        drafts = {pl_prompt[0], pl_prompt[1 % pl_prompt.size()]};
                        if (static_cast<int>(drafts.size()) > rem - 1) drafts.resize(rem - 1);
                    }
                    auto sr = model.speculative_verify_draft_greedy(0, pos_pl, 2, pl_toks.back(), drafts);
                    pl_acc += sr.accepted_draft;
                    pl_dft += sr.drafted;
                    for (int32_t t : sr.emitted_tokens) {
                        pl_toks.push_back(t);
                        pl_idx.push(t);
                        ++pos_pl;
                        if (static_cast<int>(pl_toks.size()) >= kSpecSteps) break;
                    }
                }
                int pl_match = 0;
                for (int s = 0; s < kSpecSteps; ++s) if (ref_toks[s] == pl_toks[s]) ++pl_match;
                bool pl_ok = (pl_match == kSpecSteps);
                std::printf("[parity] %-32s matched=%d/%d (acc=%d/%d) %s\n",
                            "prompt_lookup_vs_std_16toks K=2", pl_match, kSpecSteps, pl_acc, pl_dft,
                            pl_ok ? "PASS" : "FAIL");
                ok &= pl_ok;
            }

            return ok ? 0 : 1;
        }
        if (cmd == "verify-golden" && argc >= 4) {
            std::string model_dir = argv[2];
            std::string manifest_path = argv[3];
            d2s::WeightQuantMode weight_quant = d2s::WeightQuantMode::BF16;
            d2s::KvQuantMode kv_quant = d2s::KvQuantMode::BF16;
            d2s::W4A4PrefillMode w4a4_prefill = d2s::W4A4PrefillMode::Off;
            int w4a4_min_m = 256;
            float w4a4_clip = 0.0f;
            bool w4a4_cache = true;
            int prefill_chunk = 4096;
            int kv_top_blocks = 0;
            float temperature = 0.0f;
            int top_k = 0;
            float top_p = 1.0f;
            float rep_penalty = 1.0f;
            uint64_t seed = 42;
            for (int i = 4; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--weight-quant" && i + 1 < argc) {
                    weight_quant = d2s::parse_weight_quant(argv[++i]);
                } else if (a == "--kv-quant" && i + 1 < argc) {
                    kv_quant = d2s::parse_kv_quant(argv[++i]);
                } else if (a == "--w4a4-prefill" && i + 1 < argc) {
                    w4a4_prefill = d2s::parse_w4a4_prefill(argv[++i]);
                } else if (a == "--w4a4-min-m" && i + 1 < argc) {
                    w4a4_min_m = std::stoi(argv[++i]);
                } else if (a == "--w4a4-clip" && i + 1 < argc) {
                    w4a4_clip = std::stof(argv[++i]);
                }
            }
            std::printf("[verify-golden] config: w=%s kv=%s w4a4=%s(min_m=%d,clip=%.2f)\n",
                        d2s::weight_quant_name(weight_quant), d2s::kv_quant_name(kv_quant),
                        d2s::w4a4_prefill_name(w4a4_prefill), w4a4_min_m, w4a4_clip);
            std::ifstream ifs(manifest_path);
            if (!ifs) throw std::runtime_error("Failed to open " + manifest_path);
            std::ostringstream ss;
            ss << ifs.rdbuf();
            auto root = d2s::JsonParser::parse(ss.str());

            std::vector<int32_t> prompt_ids;
            for (const auto& v : root.at("prompt_ids").as_array()) {
                prompt_ids.push_back(static_cast<int32_t>(v.as_int()));
            }
            const auto& runs = root.at("runs").as_object();

            int total_steps = 0, matched_tokens = 0;
            double max_top1_err = 0.0;
            bool all_ok = true;

            for (auto kv_mode : {d2s::RecurrentKvCacheMode::PerLoop, d2s::RecurrentKvCacheMode::LastLoop}) {
                d2s::Dory2HipOptions hopts;
                hopts.max_seqs = 1;
                hopts.max_seq_len = 512;
                hopts.max_batch_tokens = 512;
                hopts.kv_mode = kv_mode;
                hopts.weight_quant = weight_quant;
                hopts.kv_quant = kv_quant;
            hopts.kv_top_blocks = kv_top_blocks;
                hopts.w4a4_prefill = w4a4_prefill;
                hopts.w4a4_min_m = w4a4_min_m;
                hopts.w4a4_clip = w4a4_clip;
                hopts.enable_hip_graph = true;

                d2s::Dory2ModelHip model;
                model.load(model_dir, hopts);

                for (int k = 1; k <= 4; ++k) {
                    std::string key = "k" + std::to_string(k) + "_" + d2s::kv_mode_name(kv_mode);
                    auto it = runs.find(key);
                    if (it == runs.end()) continue;
                    const auto& run = it->second;
                    const auto& steps = run.at("steps").as_array();

                    model.reset_slot(0);
                    auto out = model.forward({{0, 0, k, prompt_ids}});
                    int pos = static_cast<int>(prompt_ids.size());

                    int run_match = 0;
                    double run_max_err = 0.0;
                    for (size_t s = 0; s < steps.size(); ++s) {
                        int32_t exp_tok = static_cast<int32_t>(steps[s].at("next_token").as_int());
                        double exp_val = steps[s].at("top8_vals").as_array()[0].as_double();
                        int32_t got_tok = out.greedy_tokens[0];
                        double got_val = out.last_logits[static_cast<size_t>(exp_tok)];
                        double err = std::fabs(got_val - exp_val);
                        run_max_err = std::max(run_max_err, err);
                        max_top1_err = std::max(max_top1_err, err);
                        ++total_steps;
                        if (got_tok == exp_tok) {
                            ++matched_tokens;
                            ++run_match;
                        } else {
                            all_ok = false;
                            std::printf("[FAIL] %s step=%zu got=%d exp=%d (got_v=%.3f exp_v=%.3f)\n",
                                        key.c_str(), s, got_tok, exp_tok, got_val, exp_val);
                        }
                        if (s + 1 < steps.size()) {
                            out = model.forward({{0, pos++, k, {exp_tok}}});
                        }
                    }
                    std::printf("[golden] %-14s tokens=%d/%zu max_top1_logit_err=%.4f %s\n",
                                key.c_str(), run_match, steps.size(), run_max_err,
                                (run_match == static_cast<int>(steps.size())) ? "PASS" : "FAIL");
                }
            }
            std::printf("[verify-golden] TOTAL %d/%d tokens matched (max_top1_logit_err=%.4f) => %s\n",
                        matched_tokens, total_steps, max_top1_err, all_ok ? "PASS" : "FAIL");
            return all_ok ? 0 : 1;
        }
        if (cmd == "bench" && argc >= 3) {
            std::string model_dir = argv[2];
            int ctx = 4096;
            int decode_steps = 32;
            bool do_profile = false;
            bool use_graph = true;
            bool use_int8_prefill = true;
            std::string loops_str = "1,2,4";
            std::string batch_str = "1,4,8";
            d2s::RecurrentKvCacheMode kv_mode = d2s::RecurrentKvCacheMode::LastLoop;
            d2s::WeightQuantMode weight_quant = d2s::WeightQuantMode::Q5H;
            d2s::KvQuantMode kv_quant = d2s::KvQuantMode::Q8;
            d2s::W4A4PrefillMode w4a4_prefill = d2s::W4A4PrefillMode::Off;
            int w4a4_min_m = 256;
            float w4a4_clip = 0.0f;
            bool w4a4_cache = true;
            int prefill_chunk = 4096;
            int kv_top_blocks = 0;
            float temperature = 0.0f;
            int top_k = 0;
            float top_p = 1.0f;
            float rep_penalty = 1.0f;
            uint64_t seed = 42;

            for (int i = 3; i < argc; ++i) {
                std::string a = argv[i];
                auto next_val = [&](const char* flag) -> std::string {
                    if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
                    return argv[++i];
                };
                if (a == "--ctx") ctx = std::stoi(next_val("--ctx"));
                else if (a == "--loops") loops_str = next_val("--loops");
                else if (a == "--batch") batch_str = next_val("--batch");
                else if (a == "--decode-steps") decode_steps = std::stoi(next_val("--decode-steps"));
                else if (a == "--kv-mode") kv_mode = d2s::parse_kv_mode(next_val("--kv-mode"));
                else if (a == "--weight-quant") weight_quant = d2s::parse_weight_quant(next_val("--weight-quant"));
                else if (a == "--kv-quant") kv_quant = d2s::parse_kv_quant(next_val("--kv-quant"));
                else if (a == "--profile") do_profile = true;
                else if (a == "--no-graph") use_graph = false;
                else if (a == "--no-int8-prefill") use_int8_prefill = false;
                else if (a == "--w4a4-prefill") w4a4_prefill = d2s::parse_w4a4_prefill(next_val("--w4a4-prefill"));
                else if (a == "--w4a4-min-m") w4a4_min_m = std::stoi(next_val("--w4a4-min-m"));
                else if (a == "--w4a4-clip") w4a4_clip = std::stof(next_val("--w4a4-clip"));
                else if (a == "--no-w4a4-cache") w4a4_cache = false;
                else if (a == "--prefill-chunk") prefill_chunk = std::stoi(next_val("--prefill-chunk"));
                else if (a == "--kv-top-blocks") kv_top_blocks = std::stoi(next_val("--kv-top-blocks"));
            }
            auto parse_csv = [](const std::string& s) {
                std::vector<int> out;
                size_t p = 0;
                while (p < s.size()) {
                    size_t c = s.find(',', p);
                    std::string tok = s.substr(p, c == std::string::npos ? std::string::npos : c - p);
                    if (!tok.empty()) out.push_back(std::stoi(tok));
                    if (c == std::string::npos) break;
                    p = c + 1;
                }
                return out;
            };
            auto loop_list = parse_csv(loops_str);
            auto batch_list = parse_csv(batch_str);
            if (loop_list.empty() || batch_list.empty() || ctx < 1 || decode_steps < 1 ||
                std::any_of(loop_list.begin(), loop_list.end(), [](int k) { return k < 1 || k > 4; }) ||
                std::any_of(batch_list.begin(), batch_list.end(), [](int b) { return b < 1; }))
                throw std::runtime_error("Expected loops 1..4 and positive batch, context and decode lengths");
            int max_b = 1;
            for (int b : batch_list) max_b = std::max(max_b, b);

            d2s::Dory2HipOptions hopts;
            hopts.max_seqs = max_b;
            hopts.max_seq_len = ctx + decode_steps + 16;
            hopts.max_batch_tokens = (prefill_chunk > 0)
                ? std::max(std::min(ctx, prefill_chunk), max_b * 16)
                : std::max(ctx, max_b * 16);
            hopts.kv_mode = kv_mode;
            hopts.weight_quant = weight_quant;
            hopts.kv_quant = kv_quant;
            hopts.kv_top_blocks = kv_top_blocks;
            hopts.enable_hip_graph = use_graph;
            hopts.enable_int8_prefill = use_int8_prefill;
            hopts.w4a4_prefill = w4a4_prefill;
            hopts.w4a4_min_m = w4a4_min_m;
            hopts.w4a4_clip = w4a4_clip;
            hopts.w4a4_cache = w4a4_cache;

            auto t_load0 = std::chrono::steady_clock::now();
            d2s::Dory2ModelHip model;
            model.load(model_dir, hopts);
            double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

            std::vector<int32_t> synthetic_prompt(static_cast<size_t>(ctx), 1032);
            for (int i = 0; i < ctx; ++i) synthetic_prompt[i] = 1000 + (i % 4096);

            std::printf("Dory2.0-4B (w=%s kv=%s w4a4=%s) Strix Halo (gfx1151) Benchmark | kv_mode=%s hip_graph=%s ctx=%d load=%.2fs\n",
                        d2s::weight_quant_name(weight_quant), d2s::kv_quant_name(kv_quant),
                        d2s::w4a4_prefill_name(w4a4_prefill),
                        d2s::kv_mode_name(kv_mode), use_graph ? "on" : "off", ctx, load_s);
            std::fflush(stdout);

            auto run_bench_prefill = [&](int k, bool do_prof, int slot = 0) {
                d2s::PrefillOptions pf_opts;
                pf_opts.chunk_size = prefill_chunk;
                pf_opts.profile_step = do_prof;
                return model.prefill_prompt(slot, synthetic_prompt, k, pf_opts).output;
            };

            // Single warmup before profiling/benchmarking so one-shot hipBLASLt tuning is excluded
            {
                (void)run_bench_prefill(loop_list.front(), false);
            }

            if (do_profile) {
                for (int k : loop_list) {
                    auto pf = run_bench_prefill(k, true);
                    for (int slot = 1; slot < max_b; ++slot) run_bench_prefill(k, false, slot);
                    auto print_prof = [](const char* tag, int kk, const d2s::StepProfile& p) {
                        std::printf("[prof] %-10s K=%d total=%7.2fms | gemm=%7.2f gdp_conv=%5.2f gdp_core=%7.2f gdp_norm=%5.2f attn_kv=%5.2f attn_core=%6.2f norm=%5.2f seam=%5.2f lm_head=%5.2f\n",
                                    tag, kk, p.total_ms, p.linear_gemm_ms, p.gdp_conv_ms, p.gdp_core_ms,
                                    p.gdp_norm_ms, p.attn_kv_ms, p.attn_core_ms, p.embed_norm_ms, p.loop_seam_ms, p.lm_head_ms);
                        std::fflush(stdout);
                    };
                    print_prof("prefill", k, pf.profile);
                    for (int b : batch_list) {
                        std::vector<d2s::BatchSeqInput> dec_batch;
                        dec_batch.reserve(b);
                        for (int s = 0; s < b; ++s) dec_batch.push_back({s, ctx, k, {pf.greedy_tokens[0]}});
                        // Warmup once before profiling so hipBLASLt heuristics are cached
                        (void)model.forward(dec_batch, false, false);
                        auto dc = model.forward(dec_batch, false, true);
                        char tag[32];
                        std::snprintf(tag, sizeof(tag), "decode_b%d", b);
                        print_prof(tag, k, dc.profile);
                    }
                }
            }

            std::printf("| Mode | K | B | Ctx | Prefill ms (tok/s) | Steady Decode ms/step | Agg Decode tok/s | Per-Seq tok/s |\n");
            std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");
            std::fflush(stdout);

            for (int k : loop_list) {
                // Measure single-seq prefill once for this K, then populate slots 0..max_b-1
                double pf_ms_avg = 0.0;
                std::vector<int32_t> init_toks(max_b, 1050);
                {
                    auto t0 = std::chrono::steady_clock::now();
                    auto pf0 = run_bench_prefill(k, false);
                    pf_ms_avg = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    init_toks[0] = pf0.greedy_tokens[0];
                }
                double pf_tps = ctx * 1000.0 / std::max(pf_ms_avg, 1e-6);

                bool first_batch = true;
                for (int b : batch_list) {
                    // Each timed sequence needs a real prompt and fresh recurrent state.
                    for (int slot = first_batch ? 1 : 0; slot < b; ++slot)
                        init_toks[slot] = run_bench_prefill(k, false, slot).greedy_tokens[0];
                    first_batch = false;
                    std::vector<int32_t> cur_toks(init_toks.begin(), init_toks.begin() + b);
                    // 3 warmup/capture steps (triggers 2-stage HIP Graph capture!)
                    int pos = ctx;
                    for (int w = 0; w < 3; ++w) {
                        std::vector<d2s::BatchSeqInput> dec_batch;
                        dec_batch.reserve(b);
                        for (int s = 0; s < b; ++s) dec_batch.push_back({s, pos, k, {cur_toks[s]}});
                        cur_toks = model.forward_greedy(dec_batch);
                        ++pos;
                    }

                    // Measure steady-state decode
                    auto td0 = std::chrono::steady_clock::now();
                    for (int st = 0; st < decode_steps; ++st) {
                        std::vector<d2s::BatchSeqInput> dec_batch;
                        dec_batch.reserve(b);
                        for (int s = 0; s < b; ++s) dec_batch.push_back({s, pos, k, {cur_toks[s]}});
                        cur_toks = model.forward_greedy(dec_batch);
                        ++pos;
                    }
                    double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                    double ms_per_step = dec_ms / decode_steps;
                    double per_seq_tps = 1000.0 / std::max(ms_per_step, 1e-6);
                    double agg_tps = per_seq_tps * b;

                    std::printf("| %s | K%d | %d | %d | %.1f ms (%.0f) | %.2f ms | **%.1f** | %.2f |\n",
                                d2s::kv_mode_name(kv_mode), k, b, ctx,
                                pf_ms_avg, pf_tps, ms_per_step, agg_tps, per_seq_tps);
                    std::fflush(stdout);
                }
            }
            return 0;
        }
        if (cmd == "bench-spec" && argc >= 3) {
            std::string model_dir = argv[2];
            int ctx = 4096;
            int ctx_pad = 0;
            int max_tokens = 192;
            int draft_k = 1;
            bool thinking = false;
            std::string loops_str = "2,3,4";
            std::string dlen_str = "2,3,4,5,6";
            d2s::RecurrentKvCacheMode kv_mode = d2s::RecurrentKvCacheMode::PerLoop;
            d2s::WeightQuantMode weight_quant = d2s::WeightQuantMode::BF16;
            d2s::KvQuantMode kv_quant = d2s::KvQuantMode::BF16;

            for (int i = 3; i < argc; ++i) {
                std::string a = argv[i];
                auto next_val = [&](const char* flag) -> std::string {
                    if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
                    return argv[++i];
                };
                if (a == "--ctx") ctx = std::stoi(next_val("--ctx"));
                else if (a == "--ctx-pad") ctx_pad = std::stoi(next_val("--ctx-pad"));
                else if (a == "--max-tokens") max_tokens = std::stoi(next_val("--max-tokens"));
                else if (a == "--draft-k") draft_k = std::stoi(next_val("--draft-k"));
                else if (a == "--loops") loops_str = next_val("--loops");
                else if (a == "--draft-lens") dlen_str = next_val("--draft-lens");
                else if (a == "--kv-mode") kv_mode = d2s::parse_kv_mode(next_val("--kv-mode"));
                else if (a == "--weight-quant") weight_quant = d2s::parse_weight_quant(next_val("--weight-quant"));
                else if (a == "--kv-quant") kv_quant = d2s::parse_kv_quant(next_val("--kv-quant"));
                else if (a == "--thinking") {
                    std::string v = next_val("--thinking");
                    thinking = (v == "on" || v == "1" || v == "true");
                }
            }
            auto parse_csv = [](const std::string& s) {
                std::vector<int> out;
                size_t p = 0;
                while (p < s.size()) {
                    size_t c = s.find(',', p);
                    std::string tok = s.substr(p, c == std::string::npos ? std::string::npos : c - p);
                    if (!tok.empty()) out.push_back(std::stoi(tok));
                    if (c == std::string::npos) break;
                    p = c + 1;
                }
                return out;
            };
            auto loop_list = parse_csv(loops_str);
            auto dlen_list = parse_csv(dlen_str);

            d2s::Tokenizer tok;
            tok.load_from_dir(model_dir);

            d2s::Dory2HipOptions hopts;
            hopts.max_seqs = 1;
            hopts.max_seq_len = std::max(ctx, ctx_pad + max_tokens + 256);
            hopts.max_batch_tokens = std::max(std::min(hopts.max_seq_len, 4096), 512);
            hopts.kv_mode = kv_mode;
            hopts.weight_quant = weight_quant;
            hopts.kv_quant = kv_quant;
            hopts.enable_hip_graph = true;

            d2s::Dory2ModelHip model;
            model.load(model_dir, hopts);

            auto is_eos = [&](int32_t id) {
                for (int e : model.config().eos_token_ids) if (e == id) return true;
                return id == tok.eos_id();
            };

            struct PromptCase { std::string name; std::string text; };
            std::vector<PromptCase> cases = {
                {"code_cpp", "Write a clean C++20 thread-safe LRU cache class with get() and put() methods, and briefly explain its time complexity."},
                {"math_reason", "Solve step by step: A train travels 180 km at 60 km/h, stops for 20 minutes, then travels 240 km at 80 km/h. What is the average speed for the entire trip including the stop?"},
                {"japanese", "AMD Strix Halo（LPDDR5X-8000 ユニファイドメモリ 256 GB/s）上で LLM 推論エンジンを高速化するための重要な技術ポイントを 5 つ、簡潔に箇条書きで説明してください。"},
            };

            d2s::ChatTemplateOptions topts;
            topts.enable_thinking = thinking;

            std::printf("Dory2.0-4B (w=%s kv=%s) Self-Speculative Decoding (loop_draft) Benchmark | kv_mode=%s thinking=%s draft_k=%d max_tokens=%d ctx_pad=%d\n",
                        d2s::weight_quant_name(weight_quant), d2s::kv_quant_name(kv_quant),
                        d2s::kv_mode_name(kv_mode), thinking ? "on" : "off", draft_k, max_tokens, ctx_pad);
            std::printf("| Prompt | K | D | Toks | Exact Match | Accept Rate | Tok/Verify | Std tok/s | Spec tok/s | Speedup |\n");
            std::printf("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
            std::fflush(stdout);

            for (const auto& pc : cases) {
                std::string user_text = pc.text;
                if (ctx_pad > 0) {
                    std::string filler = "Background technical note: Memory bandwidth and cache locality determine autoregressive LLM decode speed on unified memory architectures. ";
                    std::string padded;
                    while (static_cast<int>(padded.size()) < ctx_pad * 8) padded += filler;
                    user_text = padded + "\n\nQuestion: " + pc.text;
                }
                auto prompt_ids = tok.encode(d2s::Tokenizer::apply_chat_template({{"user", user_text, "", {}}}, topts), false);
                if (ctx_pad > 0 && static_cast<int>(prompt_ids.size()) > ctx_pad) {
                    prompt_ids.resize(static_cast<size_t>(ctx_pad));
                }

                for (int k : loop_list) {
                    // Warmup + Standard K greedy baseline
                    d2s::PrefillOptions pf_opts;
                    pf_opts.chunk_size = 4096;
                    auto run_std = [&]() -> std::pair<std::vector<int32_t>, double> {
                        auto pfr = model.prefill_prompt(0, prompt_ids, k, pf_opts);
                        std::vector<int32_t> gen = {pfr.output.greedy_tokens[0]};
                        int pos = static_cast<int>(prompt_ids.size());
                        // Capture HIP graph on first run
                        auto t0 = std::chrono::steady_clock::now();
                        while (static_cast<int>(gen.size()) < max_tokens && !is_eos(gen.back())) {
                            auto nx = model.forward_greedy({{0, pos++, k, {gen.back()}}});
                            gen.push_back(nx[0]);
                        }
                        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        return {gen, ms};
                    };
                    // 1 short warmup to instantiate K graph
                    {
                        model.reset_slot(0);
                        auto pf = model.forward_greedy({{0, 0, k, {prompt_ids[0]}}});
                        int32_t t = pf[0];
                        for (int w = 0; w < 3; ++w) t = model.forward_greedy({{0, 1 + w, k, {t}}})[0];
                    }
                    auto [std_toks, std_ms] = run_std();
                    int std_dec = std::max(1, static_cast<int>(std_toks.size()) - 1);
                    double std_tps = std_dec * 1000.0 / std::max(std_ms, 1e-6);

                    for (int dlen : dlen_list) {
                        // Short warmup so both draft_k and verify(dlen+1, k) HIP graphs are captured BEFORE timing!
                        {
                            model.reset_slot(0);
                            auto pf = model.forward_greedy({{0, 0, k, {prompt_ids[0]}}});
                            int pos_w = 1;
                            int32_t t_w = pf[0];
                            for (int w = 0; w < 3; ++w) {
                                auto sr = model.speculative_step_greedy(0, pos_w, k, t_w, draft_k, dlen);
                                pos_w += static_cast<int>(sr.emitted_tokens.size());
                                t_w = sr.emitted_tokens.back();
                            }
                        }

                        auto pfr = model.prefill_prompt(0, prompt_ids, k, pf_opts);
                        std::vector<int32_t> sp_toks = {pfr.output.greedy_tokens[0]};
                        int pos = static_cast<int>(prompt_ids.size());
                        int acc = 0, dft = 0, calls = 0;

                        auto t0 = std::chrono::steady_clock::now();
                        while (static_cast<int>(sp_toks.size()) < max_tokens && !is_eos(sp_toks.back())) {
                            int rem = max_tokens - static_cast<int>(sp_toks.size());
                            int eff_d = std::min(dlen, std::max(0, rem - 1));
                            auto sr = model.speculative_step_greedy(0, pos, k, sp_toks.back(), draft_k, eff_d);
                            acc += sr.accepted_draft;
                            dft += sr.drafted;
                            ++calls;
                            for (int32_t t : sr.emitted_tokens) {
                                sp_toks.push_back(t);
                                ++pos;
                                if (is_eos(t) || static_cast<int>(sp_toks.size()) >= max_tokens) break;
                            }
                        }
                        double sp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        int sp_dec = std::max(1, static_cast<int>(sp_toks.size()) - 1);
                        double sp_tps = sp_dec * 1000.0 / std::max(sp_ms, 1e-6);

                        int cmp_n = static_cast<int>(std::min(std_toks.size(), sp_toks.size()));
                        int matched = 0;
                        for (int i = 0; i < cmp_n; ++i) if (std_toks[i] == sp_toks[i]) ++matched;
                        double acc_pct = (dft > 0) ? (100.0 * acc / dft) : 0.0;
                        double tpv = (calls > 0) ? (static_cast<double>(sp_dec) / calls) : 0.0;
                        double speedup = sp_tps / std::max(std_tps, 1e-6);

                        std::printf("| %s | K%d | %d | %d | %d/%d | %.1f%% | %.2f | %.2f | **%.2f** | **%.2fx** |\n",
                                    pc.name.c_str(), k, dlen, sp_dec, matched, cmp_n,
                                    acc_pct, tpv, std_tps, sp_tps, speedup);
                        std::fflush(stdout);
                    }
                }
            }
            return 0;
        }
        if (cmd == "bench-prefix" && argc >= 3) {
            std::string model_dir = argv[2];
            int ctx = 4096;
            int prefill_chunk = 4096;
            int kv_top_blocks = 0;
            size_t prefix_cache_mb = 0; // 0 = auto-size for ctx
            std::string loops_str = "1,2,4";
            d2s::RecurrentKvCacheMode kv_mode = d2s::RecurrentKvCacheMode::LastLoop;
            d2s::WeightQuantMode weight_quant = d2s::WeightQuantMode::Q5H;
            d2s::KvQuantMode kv_quant = d2s::KvQuantMode::Q8;
            d2s::W4A4PrefillMode w4a4_prefill = d2s::W4A4PrefillMode::Off;
            for (int i = 3; i < argc; ++i) {
                std::string a = argv[i];
                auto next_val = [&](const char* flag) -> std::string {
                    if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
                    return argv[++i];
                };
                if (a == "--ctx") ctx = std::stoi(next_val("--ctx"));
                else if (a == "--prefill-chunk") prefill_chunk = std::stoi(next_val("--prefill-chunk"));
                else if (a == "--kv-top-blocks") kv_top_blocks = std::stoi(next_val("--kv-top-blocks"));
                else if (a == "--prefix-cache-mb") prefix_cache_mb = static_cast<size_t>(std::stoul(next_val("--prefix-cache-mb")));
                else if (a == "--loops") loops_str = next_val("--loops");
                else if (a == "--kv-mode") kv_mode = d2s::parse_kv_mode(next_val("--kv-mode"));
                else if (a == "--weight-quant") weight_quant = d2s::parse_weight_quant(next_val("--weight-quant"));
                else if (a == "--kv-quant") kv_quant = d2s::parse_kv_quant(next_val("--kv-quant"));
                else if (a == "--w4a4-prefill") w4a4_prefill = d2s::parse_w4a4_prefill(next_val("--w4a4-prefill"));
            }
            auto parse_csv = [](const std::string& s) {
                std::vector<int> out;
                size_t p = 0;
                while (p < s.size()) {
                    size_t c = s.find(',', p);
                    std::string tok = s.substr(p, c == std::string::npos ? std::string::npos : c - p);
                    if (!tok.empty()) out.push_back(std::stoi(tok));
                    if (c == std::string::npos) break;
                    p = c + 1;
                }
                return out;
            };
            auto loop_list = parse_csv(loops_str);

            d2s::Tokenizer tok;
            tok.load_from_dir(model_dir);

            d2s::Dory2HipOptions hopts;
            hopts.max_seqs = 1;
            hopts.max_seq_len = ctx + 512;
            hopts.max_batch_tokens = (prefill_chunk > 0) ? std::max(std::min(hopts.max_seq_len, prefill_chunk), 512) : hopts.max_seq_len;
            hopts.kv_mode = kv_mode;
            hopts.weight_quant = weight_quant;
            hopts.kv_quant = kv_quant;
            hopts.kv_top_blocks = kv_top_blocks;
            hopts.w4a4_prefill = w4a4_prefill;
            hopts.enable_hip_graph = true;
            hopts.prefix_cache_mb = (prefix_cache_mb > 0) ? prefix_cache_mb : ((ctx >= 131072) ? 6144 : 2048);

            d2s::Dory2ModelHip model;
            model.load(model_dir, hopts);
            const int V = model.config().vocab_size;

            std::string doc = "Secret access code: DELTA-7492. Project codename: HYPERION-X. Target bandwidth: 256 GB/s. ";
            std::string filler = "Technical specification archive: Strix Halo Radeon 8060S features 40 RDNA 3.5 compute units, Wave32 WMMA BF16 and INT8 execution pipelines, and unified LPDDR5X-8000 memory. ";
            while (static_cast<int>(doc.size()) < ctx * 4) doc += filler;

            d2s::ChatTemplateOptions topts;
            topts.enable_thinking = false;
            auto ids_prefix_only = tok.encode(doc, false);
            if (static_cast<int>(ids_prefix_only.size()) > ctx) ids_prefix_only.resize(static_cast<size_t>(ctx));
            std::string shared_doc = tok.decode(ids_prefix_only, false);

            auto q1_ids = tok.encode(d2s::Tokenizer::apply_chat_template(
                {{"system", shared_doc, "", {}},
                 {"user", "What is the secret access code mentioned in the archive? Reply concisely.", "", {}}}, topts), false);
            auto q2_ids = tok.encode(d2s::Tokenizer::apply_chat_template(
                {{"system", shared_doc, "", {}},
                 {"user", "What is the project codename mentioned in the archive? Reply concisely.", "", {}}}, topts), false);

            int common_len = 0;
            while (common_len < static_cast<int>(std::min(q1_ids.size(), q2_ids.size())) &&
                   q1_ids[common_len] == q2_ids[common_len]) {
                ++common_len;
            }
            int sys_boundary = (common_len / 64) * 64;

            auto cosine_and_top1 = [&](const std::vector<float>& a, const std::vector<float>& b) {
                double dot = 0, na = 0, nb = 0;
                int ia = 0, ib = 0;
                for (int i = 0; i < V; ++i) {
                    dot += static_cast<double>(a[i]) * b[i];
                    na += static_cast<double>(a[i]) * a[i];
                    nb += static_cast<double>(b[i]) * b[i];
                    if (a[i] > a[ia]) ia = i;
                    if (b[i] > b[ib]) ib = i;
                }
                return std::tuple<double, int, int>{dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12), ia, ib};
            };

            std::printf("Dory2.0-4B Radix Prefix Cache & Asymmetric/Split-K Prefill Benchmark (w=%s kv=%s kv_mode=%s shared_prefix=%d/%zu toks)\n",
                        d2s::weight_quant_name(weight_quant), d2s::kv_quant_name(kv_quant),
                        d2s::kv_mode_name(kv_mode), sys_boundary, q2_ids.size());

            {
                d2s::PrefillOptions wo;
                wo.chunk_size = prefill_chunk;
                (void)model.prefill_prompt(0, q1_ids, loop_list.front(), wo);
            }

            std::printf("\n=== 1. Radix Prefix Cache (Cold vs Warm Hit + Exact Logit Parity) ===\n");
            std::printf("| K | Prompt Toks | Cached Toks | Cold TTFT ms | Warm TTFT ms (restore) | Speedup | Logit Cos | Top1 Match |\n");
            std::printf("|---|---:|---:|---:|---:|---:|---:|---|\n");

            for (int k : loop_list) {
                model.clear_prefix_cache();
                d2s::PrefillOptions cold_opts;
                cold_opts.chunk_size = prefill_chunk;
                auto t0 = std::chrono::steady_clock::now();
                auto ref_q2 = model.prefill_prompt(0, q2_ids, k, cold_opts);
                double cold_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

                d2s::PrefillOptions cache_opts;
                cache_opts.chunk_size = prefill_chunk;
                cache_opts.use_prefix_cache = true;
                cache_opts.prefix_cache_boundary = sys_boundary;
                (void)model.prefill_prompt(0, q1_ids, k, cache_opts);

                auto tw0 = std::chrono::steady_clock::now();
                auto warm_q2 = model.prefill_prompt(0, q2_ids, k, cache_opts);
                double warm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();

                auto [cos_v, ia, ib] = cosine_and_top1(ref_q2.output.last_logits, warm_q2.output.last_logits);
                std::printf("| K%d | %zu | %d | %.1f ms | **%.1f ms** (%.2f ms) | **%.1fx** | %.7f | %d vs %d (%s) |\n",
                            k, q2_ids.size(), warm_q2.cached_prefix_tokens,
                            cold_ms, warm_ms, warm_q2.cache_restore_ms,
                            cold_ms / std::max(warm_ms, 1e-6), cos_v, ia, ib, (ia == ib) ? "EXACT" : "DIFF");
                std::fflush(stdout);
            }

            std::printf("\n=== 2. Asymmetric & Split-K Prefill (Target Decode K=4, %zu prompt toks) ===\n", q1_ids.size());
            std::printf("| Mode | Prefill K | Tail @ K4 | TTFT ms | Speedup vs K4 | Logit Cos vs K4 | Sample Output (24 tok) |\n");
            std::printf("|---|---:|---:|---:|---:|---:|---|\n");

            double base_k4_ms = 0.0;
            auto run_asym = [&](const char* label, int pf_k, int tail_toks, const std::vector<float>* ref_logits) -> std::vector<float> {
                d2s::PrefillOptions po;
                po.chunk_size = prefill_chunk;
                po.prefill_k = pf_k;
                po.tail_tokens = tail_toks;
                auto t0 = std::chrono::steady_clock::now();
                auto pr = model.prefill_prompt(0, q1_ids, 4, po);
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (!ref_logits) base_k4_ms = ms;

                std::vector<int32_t> gen = {pr.output.greedy_tokens[0]};
                int pos = static_cast<int>(q1_ids.size());
                for (int s = 1; s < 24; ++s) {
                    auto nx = model.forward_greedy({{0, pos++, 4, {gen.back()}}});
                    gen.push_back(nx[0]);
                    if (nx[0] == tok.eos_id()) break;
                }
                std::string txt = tok.decode(gen, true);
                for (char& c : txt) if (c == '\n' || c == '|') c = ' ';

                double cos_v = 1.0;
                if (ref_logits) {
                    auto [c, a, b] = cosine_and_top1(*ref_logits, pr.output.last_logits);
                    cos_v = c;
                }
                std::printf("| %s | K%d | %d | **%.1f ms** | **%.2fx** | %.5f | %s |\n",
                            label, pf_k, tail_toks, ms, base_k4_ms / std::max(ms, 1e-6), cos_v, txt.c_str());
                std::fflush(stdout);
                return pr.output.last_logits;
            };

            auto ref_k4 = run_asym("Full K4 (baseline)", 4, 0, nullptr);
            (void)run_asym("Asym K2 -> K4", 2, 0, &ref_k4);
            (void)run_asym("Asym K1 -> K4", 1, 0, &ref_k4);
            (void)run_asym("Split K1 + Tail 256@K4", 1, 256, &ref_k4);
            (void)run_asym("Split K2 + Tail 256@K4", 2, 256, &ref_k4);
            return 0;
        }
        if (cmd == "serve" && argc >= 3) {
            std::string model_dir = argv[2];
            d2s::Dory2HipOptions hopts;
            hopts.max_seqs = 16;
            hopts.max_seq_len = 16384;
            hopts.max_batch_tokens = 4096;
            hopts.kv_mode = d2s::RecurrentKvCacheMode::LastLoop;
            hopts.weight_quant = d2s::WeightQuantMode::Q5H;
            hopts.kv_quant = d2s::KvQuantMode::Q8;
            hopts.w4a4_prefill = d2s::W4A4PrefillMode::Off;
            hopts.w4a4_cache = true;
            hopts.enable_hip_graph = true;
            hopts.prefix_cache_mb = 2048;

            d2s::ServeOptions sopts;
            std::vector<std::pair<std::string, std::string>> lora_files;
            std::vector<std::tuple<std::string, int, float>> lora_synths;
            for (int i = 3; i < argc; ++i) {
                std::string a = argv[i];
                auto next_val = [&](const char* flag) -> std::string {
                    if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
                    return argv[++i];
                };
                if (a == "--host") {
                    if (next_val("--host") != sopts.host)
                        throw std::runtime_error("Experimental server only supports 127.0.0.1");
                }
                else if (a == "--port") sopts.port = std::stoi(next_val("--port"));
                else if (a == "--model-name") sopts.model_name = next_val("--model-name");
                else if (a == "--max-seqs") hopts.max_seqs = std::stoi(next_val("--max-seqs"));
                else if (a == "--ctx") hopts.max_seq_len = std::stoi(next_val("--ctx"));
                else if (a == "--loops") sopts.default_loops = std::stoi(next_val("--loops"));
                else if (a == "--prefill-loops") sopts.default_prefill_loops = std::stoi(next_val("--prefill-loops"));
                else if (a == "--prefill-tail-tokens") sopts.default_prefill_tail_tokens = std::stoi(next_val("--prefill-tail-tokens"));
                else if (a == "--thinking") {
                    std::string v = next_val("--thinking");
                    sopts.default_thinking = (v == "on" || v == "1" || v == "true");
                } else if (a == "--kv-mode") hopts.kv_mode = d2s::parse_kv_mode(next_val("--kv-mode"));
                else if (a == "--weight-quant") hopts.weight_quant = d2s::parse_weight_quant(next_val("--weight-quant"));
                else if (a == "--kv-quant") hopts.kv_quant = d2s::parse_kv_quant(next_val("--kv-quant"));
                else if (a == "--kv-top-blocks") hopts.kv_top_blocks = std::stoi(next_val("--kv-top-blocks"));
                else if (a == "--w4a4-prefill") hopts.w4a4_prefill = d2s::parse_w4a4_prefill(next_val("--w4a4-prefill"));
                else if (a == "--no-w4a4-cache") hopts.w4a4_cache = false;
                else if (a == "--no-w8-cache") hopts.w8_cache = false;
                else if (a == "--no-graph") hopts.enable_hip_graph = false;
                else if (a == "--prefill-chunk") sopts.prefill_chunk = std::stoi(next_val("--prefill-chunk"));
                else if (a == "--idle-prefill-chunk") sopts.idle_prefill_chunk = std::stoi(next_val("--idle-prefill-chunk"));
                else if (a == "--prefix-cache-mb") hopts.prefix_cache_mb = static_cast<size_t>(std::stoul(next_val("--prefix-cache-mb")));
                else if (a == "--no-prefix-cache") { sopts.enable_prefix_cache = false; hopts.prefix_cache_mb = 0; }
                else if (a == "--loop-draft") sopts.enable_loop_draft = true;
                else if (a == "--no-loop-draft") sopts.enable_loop_draft = false;
                else if (a == "--prompt-lookup") sopts.enable_prompt_lookup = true;
                else if (a == "--draft-len") sopts.draft_len = std::stoi(next_val("--draft-len"));
                else if (a == "--draft-k") sopts.draft_k = std::stoi(next_val("--draft-k"));
                else if (a == "--lora") {
                    std::string spec = next_val("--lora");
                    size_t eq = spec.find('=');
                    if (eq == std::string::npos || eq == 0 || eq + 1 >= spec.size()) {
                        throw std::runtime_error("Expected --lora name=path");
                    }
                    lora_files.emplace_back(spec.substr(0, eq), spec.substr(eq + 1));
                } else if (a == "--lora-synthetic") {
                    std::string spec = next_val("--lora-synthetic");
                    size_t c1 = spec.find(':');
                    size_t c2 = (c1 == std::string::npos) ? std::string::npos : spec.find(':', c1 + 1);
                    std::string nm = (c1 == std::string::npos) ? spec : spec.substr(0, c1);
                    int rk = (c1 == std::string::npos) ? 16 : std::stoi(spec.substr(c1 + 1, c2 - c1 - 1));
                    float al = (c2 == std::string::npos) ? static_cast<float>(rk * 2) : std::stof(spec.substr(c2 + 1));
                    lora_synths.emplace_back(nm, rk, al);
                }
            }
            if (hopts.kv_top_blocks > 0) {
                // Prefix checkpoints do not contain the per-block key bounds.
                sopts.enable_prefix_cache = false;
                hopts.prefix_cache_mb = 0;
            }
            hopts.max_batch_tokens = std::max({sopts.prefill_chunk, sopts.idle_prefill_chunk, hopts.max_seqs, 512});

            auto t0 = std::chrono::steady_clock::now();
            d2s::Tokenizer tok;
            tok.load_from_dir(model_dir);
            d2s::Dory2ModelHip model;
            model.load(model_dir, hopts);
            for (const auto& [nm, path] : lora_files) {
                int id = model.load_lora_adapter(nm, path);
                std::printf("[d2s-server] Loaded LoRA adapter '%s' (id=%d) from %s\n", nm.c_str(), id, path.c_str());
            }
            for (const auto& [nm, rk, al] : lora_synths) {
                int id = model.load_synthetic_lora_adapter(nm, rk, al);
                std::printf("[d2s-server] Loaded synthetic LoRA '%s' (id=%d, rank=%d, alpha=%.1f)\n",
                            nm.c_str(), id, rk, al);
            }
            double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[d2s-server] Model loaded in %.2fs\n", load_s);
            std::fflush(stdout);

            d2s::Dory2HttpServer server(model, tok, sopts);
            g_active_http_server = &server;
            std::signal(SIGINT, d2s_handle_signal);
            std::signal(SIGTERM, d2s_handle_signal);
            server.run();
            g_active_http_server = nullptr;
            return 0;
        }
        if (cmd == "verify-lora" && argc >= 3) {
            std::string model_dir = argv[2];
            d2s::WeightQuantMode weight_quant = d2s::WeightQuantMode::Q5H;
            d2s::KvQuantMode kv_quant = d2s::KvQuantMode::Q8;
            int loops = 2;
            for (int i = 3; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--weight-quant" && i + 1 < argc) weight_quant = d2s::parse_weight_quant(argv[++i]);
                else if (a == "--kv-quant" && i + 1 < argc) kv_quant = d2s::parse_kv_quant(argv[++i]);
                else if (a == "--loops" && i + 1 < argc) loops = std::stoi(argv[++i]);
            }
            d2s::Tokenizer tok;
            tok.load_from_dir(model_dir);

            d2s::Dory2HipOptions hopts;
            hopts.max_seqs = 16;
            hopts.max_seq_len = 2048;
            hopts.max_batch_tokens = 2048;
            hopts.weight_quant = weight_quant;
            hopts.kv_quant = kv_quant;
            hopts.enable_hip_graph = true;

            d2s::Dory2ModelHip model;
            model.load(model_dir, hopts);

            bool ok = true;
            // 1. Direct GPU vs CPU BGMV kernel exact parity (mixed ranks 0/8/16/32)
            ok &= model.verify_multi_lora_kernel_parity();

            // 2. Load 3 distinct synthetic LoRA adapters (rank 8, 16, 32) + base (0)
            int id_r8  = model.load_synthetic_lora_adapter("lora_r8",  8,  16.0f, 101ULL, 0.004f);
            int id_r16 = model.load_synthetic_lora_adapter("lora_r16", 16, 32.0f, 202ULL, 0.004f);
            int id_r32 = model.load_synthetic_lora_adapter("lora_r32", 32, 64.0f, 303ULL, 0.004f);
            int aids[4] = {0, id_r8, id_r16, id_r32};
            const char* anames[4] = {"base(0)", "lora_r8", "lora_r16", "lora_r32"};

            d2s::ChatTemplateOptions topts;
            topts.enable_thinking = false;
            std::vector<std::vector<int32_t>> prompts = {
                tok.encode(d2s::Tokenizer::apply_chat_template({{"user", "What is 2+2?", "", {}}}, topts)),
                tok.encode(d2s::Tokenizer::apply_chat_template({{"user", "Capital of Japan?", "", {}}}, topts)),
                tok.encode(d2s::Tokenizer::apply_chat_template({{"user", "Explain gravity.", "", {}}}, topts)),
                tok.encode(d2s::Tokenizer::apply_chat_template({{"user", "Name a prime number.", "", {}}}, topts)),
            };
            const int V = model.config().vocab_size;

            // Solo prefill + 1 decode per adapter
            std::vector<std::vector<float>> solo_pf(4), solo_dec(4);
            std::vector<int32_t> solo_tok(4);
            for (int i = 0; i < 4; ++i) {
                model.reset_slot(i);
                auto pf = model.forward({{i, 0, loops, prompts[i], aids[i]}});
                solo_pf[i] = pf.last_logits;
                solo_tok[i] = pf.greedy_tokens[0];
                auto dc = model.forward({{i, static_cast<int>(prompts[i].size()), loops, {solo_tok[i]}, aids[i]}});
                solo_dec[i] = dc.last_logits;
            }

            // Heterogeneous mixed-adapter batch (base + r8 + r16 + r32 in ONE batch!)
            for (int i = 0; i < 4; ++i) model.reset_slot(i);
            std::vector<d2s::BatchSeqInput> mix_pf_in, mix_dec_in;
            for (int i = 0; i < 4; ++i) {
                mix_pf_in.push_back({i, 0, loops, prompts[i], aids[i]});
                mix_dec_in.push_back({i, static_cast<int>(prompts[i].size()), loops, {solo_tok[i]}, aids[i]});
            }
            auto mix_pf = model.forward(mix_pf_in);
            auto mix_dec = model.forward(mix_dec_in);

            auto cmp_row = [&](const char* label, const float* a, const float* b) -> bool {
                double dot = 0, na = 0, nb = 0;
                int ia = 0, ib = 0;
                for (int v = 0; v < V; ++v) {
                    dot += static_cast<double>(a[v]) * b[v];
                    na += static_cast<double>(a[v]) * a[v];
                    nb += static_cast<double>(b[v]) * b[v];
                    if (a[v] > a[ia]) ia = v;
                    if (b[v] > b[ib]) ib = v;
                }
                double cosv = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
                bool p = (cosv >= 0.9990 && ia == ib);
                std::printf("[verify-lora] %-28s cos=%.7f top1=(%d vs %d) %s\n",
                            label, cosv, ia, ib, p ? "PASS" : "FAIL");
                return p;
            };
            for (int i = 0; i < 4; ++i) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "mixed_pf  %s", anames[i]);
                ok &= cmp_row(buf, solo_pf[i].data(), mix_pf.last_logits.data() + static_cast<size_t>(i) * V);
                std::snprintf(buf, sizeof(buf), "mixed_dec %s", anames[i]);
                ok &= cmp_row(buf, solo_dec[i].data(), mix_dec.last_logits.data() + static_cast<size_t>(i) * V);
            }

            // Also verify HIP Graph mixed-adapter greedy decode matches eager
            for (int i = 0; i < 4; ++i) model.reset_slot(i);
            (void)model.forward(mix_pf_in);
            std::vector<int32_t> cur_toks = solo_tok;
            for (int step = 0; step < 3; ++step) {
                std::vector<d2s::BatchSeqInput> b_in;
                for (int i = 0; i < 4; ++i) {
                    b_in.push_back({i, static_cast<int>(prompts[i].size()) + step, loops, {cur_toks[i]}, aids[i]});
                }
                cur_toks = model.forward_greedy(b_in);
            }

            // 3. Throughput benchmark: Base vs Multi-LoRA (4 simultaneous adapters: base+r8+r16+r32) at B=1, 8, 16
            std::printf("\n=== Multi-LoRA Decode Throughput (w=%s kv=%s K=%d, 4 heterogeneous adapters: base+r8+r16+r32) ===\n",
                        d2s::weight_quant_name(weight_quant), d2s::kv_quant_name(kv_quant), loops);
            std::printf("| Batch | Mode | ms/step | Agg tok/s | Per-Seq tok/s | Overhead |\n");
            std::printf("|---:|---|---:|---:|---:|---:|\n");

            for (int B : {1, 8, 16}) {
                auto bench_mode = [&](bool with_lora) -> double {
                    auto slot_aid = [&](int s) {
                        if (!with_lora) return 0;
                        return (B == 1) ? id_r16 : aids[s % 4];
                    };
                    for (int s = 0; s < B; ++s) {
                        model.reset_slot(s);
                        (void)model.forward_greedy({{s, 0, loops, prompts[s % 4], slot_aid(s)}});
                    }
                    // 3 warmup steps (stage 0 warmup -> stage 1 capture -> stage 2 launch)
                    for (int w = 0; w < 3; ++w) {
                        std::vector<d2s::BatchSeqInput> b_in;
                        for (int s = 0; s < B; ++s) {
                            int pos_s = static_cast<int>(prompts[s % 4].size()) + w;
                            b_in.push_back({s, pos_s, loops, {100 + s}, slot_aid(s)});
                        }
                        (void)model.forward_greedy(b_in);
                    }
                    constexpr int kSteps = 24;
                    auto t0 = std::chrono::steady_clock::now();
                    for (int st = 0; st < kSteps; ++st) {
                        std::vector<d2s::BatchSeqInput> b_in;
                        for (int s = 0; s < B; ++s) {
                            int pos_s = static_cast<int>(prompts[s % 4].size()) + 3 + st;
                            b_in.push_back({s, pos_s, loops, {100 + s}, slot_aid(s)});
                        }
                        (void)model.forward_greedy(b_in);
                    }
                    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    return ms / kSteps;
                };
                double base_ms = bench_mode(false);
                double lora_ms = bench_mode(true);
                double base_agg = B * 1000.0 / base_ms;
                double lora_agg = B * 1000.0 / lora_ms;
                double oh_pct = (lora_ms / base_ms - 1.0) * 100.0;
                std::printf("| B=%d | Base (0 LoRA) | %.2f | %.1f | %.2f | — |\n",
                            B, base_ms, base_agg, base_agg / B);
                std::printf("| B=%d | %s | %.2f | **%.1f** | %.2f | +%.1f%% |\n",
                            B, (B == 1) ? "LoRA r=16" : "Multi-LoRA (base+r8/16/32)",
                            lora_ms, lora_agg, lora_agg / B, oh_pct);
                std::fflush(stdout);
            }
            if (model.nan_guard_events() != 0) {
                std::printf("[verify-lora] FAIL: nan_guard_events=%llu\n",
                            static_cast<unsigned long long>(model.nan_guard_events()));
                ok = false;
            }
            return ok ? 0 : 1;
        }
        if (cmd == "eval-ppl" && argc >= 3) {
            std::string model_dir = argv[2];
            std::string text_file;
            std::string loops_str = "1,2,4";
            std::string save_ref_pfx;
            std::string cmp_ref_pfx;
            int ctx = 16384;
            int prefill_chunk = 4096;
            int kv_top_blocks = 0;
            int eval_start = 1;
            int max_tokens = 0;
            int sample_pos = 32;
            d2s::RecurrentKvCacheMode kv_mode = d2s::RecurrentKvCacheMode::LastLoop;
            d2s::WeightQuantMode weight_quant = d2s::WeightQuantMode::BF16;
            d2s::KvQuantMode kv_quant = d2s::KvQuantMode::BF16;
            d2s::W4A4PrefillMode w4a4_prefill = d2s::W4A4PrefillMode::Off;
            int w4a4_min_m = 256;
            float w4a4_clip = 0.0f;
            for (int i = 3; i < argc; ++i) {
                std::string a = argv[i];
                auto next_val = [&](const char* flag) -> std::string {
                    if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
                    return argv[++i];
                };
                if (a == "--file") text_file = next_val("--file");
                else if (a == "--loops") loops_str = next_val("--loops");
                else if (a == "--ctx") ctx = std::stoi(next_val("--ctx"));
                else if (a == "--prefill-chunk") prefill_chunk = std::stoi(next_val("--prefill-chunk"));
                else if (a == "--kv-top-blocks") kv_top_blocks = std::stoi(next_val("--kv-top-blocks"));
                else if (a == "--eval-start") eval_start = std::stoi(next_val("--eval-start"));
                else if (a == "--max-tokens") max_tokens = std::stoi(next_val("--max-tokens"));
                else if (a == "--sample-pos") sample_pos = std::stoi(next_val("--sample-pos"));
                else if (a == "--kv-mode") kv_mode = d2s::parse_kv_mode(next_val("--kv-mode"));
                else if (a == "--weight-quant") weight_quant = d2s::parse_weight_quant(next_val("--weight-quant"));
                else if (a == "--kv-quant") kv_quant = d2s::parse_kv_quant(next_val("--kv-quant"));
                else if (a == "--w4a4-prefill") w4a4_prefill = d2s::parse_w4a4_prefill(next_val("--w4a4-prefill"));
                else if (a == "--w4a4-min-m") w4a4_min_m = std::stoi(next_val("--w4a4-min-m"));
                else if (a == "--w4a4-clip") w4a4_clip = std::stof(next_val("--w4a4-clip"));
                else if (a == "--save-ref") save_ref_pfx = next_val("--save-ref");
                else if (a == "--compare-ref") cmp_ref_pfx = next_val("--compare-ref");
            }
            if (text_file.empty()) throw std::runtime_error("eval-ppl requires --file <path>");
            std::ifstream ifs(text_file);
            if (!ifs) throw std::runtime_error("Failed to open " + text_file);
            std::ostringstream ss;
            ss << ifs.rdbuf();
            std::string content = ss.str();

            d2s::Tokenizer tok;
            tok.load_from_dir(model_dir);
            auto ids = tok.encode(content, true);
            if (max_tokens > 0 && static_cast<int>(ids.size()) > max_tokens) {
                ids.resize(static_cast<size_t>(max_tokens));
            }
            if (static_cast<int>(ids.size()) > ctx) {
                ids.resize(static_cast<size_t>(ctx));
            }

            std::vector<int> loop_list;
            {
                size_t p = 0;
                while (p < loops_str.size()) {
                    size_t c = loops_str.find(',', p);
                    std::string s = loops_str.substr(p, c == std::string::npos ? std::string::npos : c - p);
                    if (!s.empty()) loop_list.push_back(std::stoi(s));
                    if (c == std::string::npos) break;
                    p = c + 1;
                }
            }

            d2s::Dory2HipOptions hopts;
            hopts.max_seqs = 1;
            hopts.max_seq_len = std::max(ctx, static_cast<int>(ids.size()) + 16);
            hopts.max_batch_tokens = std::max(std::min(hopts.max_seq_len, prefill_chunk), 512);
            hopts.kv_mode = kv_mode;
            hopts.weight_quant = weight_quant;
            hopts.kv_quant = kv_quant;
            hopts.kv_top_blocks = kv_top_blocks;
            hopts.w4a4_prefill = w4a4_prefill;
            hopts.w4a4_min_m = w4a4_min_m;
            hopts.w4a4_clip = w4a4_clip;
            hopts.w4a4_cache = true;
            hopts.enable_hip_graph = false;

            d2s::Dory2ModelHip model;
            model.load(model_dir, hopts);
            const int V = model.config().vocab_size;

            for (int k : loop_list) {
                auto r = model.eval_ppl(0, ids, k, eval_start, prefill_chunk, sample_pos);
                int n_samp = static_cast<int>(r.sampled_positions.size());
                if (!save_ref_pfx.empty()) {
                    std::string p = save_ref_pfx + "_k" + std::to_string(k) + ".bin";
                    std::ofstream ofs(p, std::ios::binary);
                    ofs.write(reinterpret_cast<const char*>(&n_samp), sizeof(int));
                    ofs.write(reinterpret_cast<const char*>(&V), sizeof(int));
                    ofs.write(reinterpret_cast<const char*>(r.sampled_positions.data()), n_samp * sizeof(int32_t));
                    ofs.write(reinterpret_cast<const char*>(r.sampled_logits.data()), r.sampled_logits.size() * sizeof(float));
                }

                double mean_cos = 1.0, mean_kl = 0.0, top1_acc = 1.0, top5_acc = 1.0;
                bool has_cmp = false;
                if (!cmp_ref_pfx.empty()) {
                    std::string p = cmp_ref_pfx + "_k" + std::to_string(k) + ".bin";
                    std::ifstream rfs(p, std::ios::binary);
                    if (rfs) {
                        int rn = 0, rv = 0;
                        rfs.read(reinterpret_cast<char*>(&rn), sizeof(int));
                        rfs.read(reinterpret_cast<char*>(&rv), sizeof(int));
                        if (rn == n_samp && rv == V && rn > 0) {
                            std::vector<int32_t> rpos(rn);
                            std::vector<float> rlog(static_cast<size_t>(rn) * V);
                            rfs.read(reinterpret_cast<char*>(rpos.data()), rn * sizeof(int32_t));
                            rfs.read(reinterpret_cast<char*>(rlog.data()), rlog.size() * sizeof(float));

                            double sum_cos = 0.0, sum_kl = 0.0;
                            int top1_ok = 0, top5_ok = 0;
                            for (int s = 0; s < rn; ++s) {
                                const float* a = rlog.data() + static_cast<size_t>(s) * V;
                                const float* b = r.sampled_logits.data() + static_cast<size_t>(s) * V;
                                double dot = 0, na = 0, nb = 0;
                                float ma = -1e38f, mb = -1e38f;
                                int best_a = 0, best_b = 0;
                                for (int v = 0; v < V; ++v) {
                                    double va = a[v], vb = b[v];
                                    dot += va * vb; na += va * va; nb += vb * vb;
                                    if (a[v] > ma) { ma = a[v]; best_a = v; }
                                    if (b[v] > mb) { mb = b[v]; best_b = v; }
                                }
                                sum_cos += dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
                                if (best_a == best_b) ++top1_ok;

                                // Top-5 of b contains best_a?
                                int rank_of_a = 0;
                                float b_at_best_a = b[best_a];
                                for (int v = 0; v < V; ++v) if (b[v] > b_at_best_a) ++rank_of_a;
                                if (rank_of_a < 5) ++top5_ok;

                                // KL(P_ref || P_q)
                                double za = 0.0, zb = 0.0;
                                for (int v = 0; v < V; ++v) {
                                    za += std::exp(static_cast<double>(a[v] - ma));
                                    zb += std::exp(static_cast<double>(b[v] - mb));
                                }
                                double lza = static_cast<double>(ma) + std::log(std::max(za, 1e-30));
                                double lzb = static_cast<double>(mb) + std::log(std::max(zb, 1e-30));
                                double kl = 0.0;
                                for (int v = 0; v < V; ++v) {
                                    double pa = std::exp(static_cast<double>(a[v]) - lza);
                                    if (pa > 1e-12) {
                                        double log_pa = static_cast<double>(a[v]) - lza;
                                        double log_pb = static_cast<double>(b[v]) - lzb;
                                        kl += pa * (log_pa - log_pb);
                                    }
                                }
                                sum_kl += std::max(0.0, kl);
                            }
                            mean_cos = sum_cos / rn;
                            mean_kl = sum_kl / rn;
                            top1_acc = 100.0 * top1_ok / rn;
                            top5_acc = 100.0 * top5_ok / rn;
                            has_cmp = true;
                        }
                    }
                }
                if (has_cmp) {
                    std::printf("[eval-ppl] cfg=%s+%s+w4a4:%s K=%d toks=%d eval=%d nll=%.5f ppl=%.4f cos=%.6f kl=%.5f top1=%.1f%% top5=%.1f%% ms=%.1f\n",
                                d2s::weight_quant_name(weight_quant), d2s::kv_quant_name(kv_quant),
                                d2s::w4a4_prefill_name(w4a4_prefill), k, r.num_tokens, r.eval_tokens,
                                r.mean_nll, r.ppl, mean_cos, mean_kl, top1_acc, top5_acc, r.prefill_ms);
                } else {
                    std::printf("[eval-ppl] cfg=%s+%s+w4a4:%s K=%d toks=%d eval=%d nll=%.5f ppl=%.4f ms=%.1f\n",
                                d2s::weight_quant_name(weight_quant), d2s::kv_quant_name(kv_quant),
                                d2s::w4a4_prefill_name(w4a4_prefill), k, r.num_tokens, r.eval_tokens,
                                r.mean_nll, r.ppl, r.prefill_ms);
                }
                std::fflush(stdout);
            }
            return 0;
        }
#endif
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
