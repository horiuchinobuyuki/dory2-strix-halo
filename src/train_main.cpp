#include "d2s/config.hpp"
#include "d2s/tokenizer.hpp"
#include "d2s/train_dataset.hpp"
#include "d2s/train_dist_tcp.hpp"
#include "d2s/trainer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if D2S_USE_HIP

using namespace d2s;

namespace {

static void make_synthetic_batch(std::vector<int32_t>& ids, std::vector<int32_t>& tgts,
                                 int B, int S, uint64_t seed) {
    ids.resize(static_cast<size_t>(B) * S);
    tgts.resize(static_cast<size_t>(B) * S);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int32_t> dist(100, 30000);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < S; ++t) ids[b * S + t] = dist(rng);
        for (int t = 0; t < S - 1; ++t) tgts[b * S + t] = ids[b * S + t + 1];
        tgts[b * S + (S - 1)] = -100;
    }
}

static float compute_lr(int step, int total_steps, int warmup_steps,
                        float base_lr, float min_lr, const std::string& sched) {
    if (warmup_steps > 0 && step <= warmup_steps) {
        return base_lr * (static_cast<float>(step) / static_cast<float>(warmup_steps));
    }
    if (sched == "constant" || total_steps <= warmup_steps) return base_lr;
    float prog = static_cast<float>(step - warmup_steps) /
                 static_cast<float>(std::max(1, total_steps - warmup_steps));
    prog = std::clamp(prog, 0.0f, 1.0f);
    if (sched == "linear") return min_lr + (base_lr - min_lr) * (1.0f - prog);
    return min_lr + 0.5f * (base_lr - min_lr) * (1.0f + std::cos(3.14159265358979323846f * prog));
}

static void print_usage() {
    std::printf(
        "d2s-train — Experimental LoRA trainer for Dory 2.0-4B (gfx1151)\n\n"
        "Usage:\n"
        "  d2s-train -m <model_dir> --mode <mode> [options]\n\n"
        "Modes:\n"
        "  gradcheck      Run full 52-layer finite-diff E2E gradcheck (K=1 & K=2)\n"
        "  bench-sft      Benchmark SFT throughput (tok/s, ms/step, VRAM)\n"
        "  bench-dpo      Benchmark Reference-Shared DPO throughput\n"
        "  train-overfit  Sanity overfit convergence test on synthetic tokens\n"
        "  train-sft      Train LoRA SFT (+ optional --kl-beta KL-SFT) on JSONL\n"
        "  train-dpo      Train Reference-Shared LoRA DPO on JSONL\n\n"
        "Key Options:\n"
        "  --model, -m <dir>         Dory 2.0-4B BF16 model directory\n"
        "  --data <jsonl>            Training JSONL file (SFT or DPO)\n"
        "  --eval-data <jsonl>       Optional validation JSONL file\n"
        "  --loops, -K <1..4>        Recurrent loops K (default: 2)\n"
        "  --rank, -r <int>          LoRA rank (default: 16)\n"
        "  --alpha <float>           LoRA alpha (default: 32.0)\n"
        "  --targets <spec>          all|attn|mlp|gdp|in_proj,out_proj,qkv_proj,o_proj,up_proj,down_proj\n"
        "  --layers <spec>           all|14-37|0-13,38-51 (default: all)\n"
        "  --bs <int>                Micro-batch size (DPO: pairs/micro-batch) (default: 1)\n"
        "  --grad-accum <int>        Gradient accumulation steps (default: 1)\n"
        "  --seq <int>               Sequence length (default: 1024)\n"
        "  --chunk <int>             LM-head chunk size (default: 256)\n"
        "  --steps <int>             Max optimizer steps (0 = full epochs)\n"
        "  --epochs <int>            Number of epochs (default: 1)\n"
        "  --lr <float>              Peak learning rate (default: 1e-4)\n"
        "  --min-lr <float>          Minimum LR for cosine/linear (default: 1e-6)\n"
        "  --warmup-ratio <float>    Warmup fraction (default: 0.05)\n"
        "  --lr-sched <str>          cosine|linear|constant (default: cosine)\n"
        "  --wd <float>              AdamW weight decay (default: 0.01)\n"
        "  --max-grad-norm <float>   Global L2 gradient clip (default: 1.0)\n"
        "  --kl-beta <float>         KL-SFT weight (default: 0.0)\n"
        "  --dpo-beta <float>        DPO temperature beta (default: 0.1)\n"
        "  --dpo-label-smoothing <f> DPO cDPO label smoothing (default: 0.0)\n"
        "  --dpo-sft-weight <float>  Optional SFT NLL aux weight on chosen (default: 0.0)\n"
        "  --precompute-ref          Precompute frozen ref log-probs once before DPO\n"
        "  --pack                    Enable Sequence Packing with exact doc_ids (SFT)\n"
        "  --no-chat-template        Disable Dory 2.0 chat_template for prompt/completion JSONL\n"
        "  --thinking                Enable <think> prompt template when formatting\n"
        "  --no-assistant-only       Compute loss on prompt tokens as well\n"
        "  --save-lora <dir>         Export PEFT adapter_model.safetensors + adapter_config.json\n"
        "  --resume-lora <path>      Resume LoRA weights from existing PEFT adapter\n"
        "  --save-every <int>        Save intermediate checkpoint every N steps\n"
        "  --eval-every <int>        Run eval every N steps\n"
        "  --dp-rank <0|1>           Enable 2-Node TCP Data Parallel AllReduce\n"
        "  --dp-host <ip>            Rank 0 IPv4 address on both nodes (default 127.0.0.1)\n"
        "  --dp-port <int>           TCP port (default: 29500)\n"
        "  --seed <uint64>           Random seed (default: 42)\n");
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string model_dir;
        std::string mode = "bench-sft";
        std::string data_path;
        std::string eval_path;
        std::string save_lora;
        std::string resume_lora;
        std::string targets = "all";
        std::string layers = "all";
        std::string lr_sched = "cosine";
        std::string dp_host = "127.0.0.1";
        int dp_rank = -1;
        int dp_port = 29500;
        int loops = 2;
        int rank = 16;
        float alpha = 32.0f;
        int bs = 1;
        int grad_accum = 1;
        int seq = 1024;
        int chunk = 256;
        int warmup_iters = 1;
        int steps = 0;
        int epochs = 1;
        int save_every = 0;
        int eval_every = 0;
        float lr = 1e-4f;
        float min_lr = 1e-6f;
        float warmup_ratio = 0.05f;
        float wd = 0.01f;
        float max_grad_norm = 1.0f;
        float kl_beta = 0.0f;
        float dpo_beta = 0.1f;
        float dpo_ls = 0.0f;
        float dpo_sft_w = 0.0f;
        bool precompute_ref = false;
        bool pack_seqs = false;
        bool use_chat_template = true;
        bool enable_thinking = false;
        bool assistant_only = true;
        uint64_t seed = 42;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
                return argv[++i];
            };
            if (a == "--help" || a == "-h") { print_usage(); return 0; }
            else if (a == "--model" || a == "-m") model_dir = next();
            else if (a == "--mode") mode = next();
            else if (a == "--data") data_path = next();
            else if (a == "--eval-data") eval_path = next();
            else if (a == "--loops" || a == "-K") loops = std::stoi(next());
            else if (a == "--rank" || a == "-r") rank = std::stoi(next());
            else if (a == "--alpha") alpha = std::stof(next());
            else if (a == "--targets") targets = next();
            else if (a == "--layers") layers = next();
            else if (a == "--bs") bs = std::stoi(next());
            else if (a == "--grad-accum") grad_accum = std::stoi(next());
            else if (a == "--seq") seq = std::stoi(next());
            else if (a == "--chunk") chunk = std::stoi(next());
            else if (a == "--warmup") warmup_iters = std::stoi(next());
            else if (a == "--steps") steps = std::stoi(next());
            else if (a == "--epochs") epochs = std::stoi(next());
            else if (a == "--save-every") save_every = std::stoi(next());
            else if (a == "--eval-every") eval_every = std::stoi(next());
            else if (a == "--lr") lr = std::stof(next());
            else if (a == "--min-lr") min_lr = std::stof(next());
            else if (a == "--warmup-ratio") warmup_ratio = std::stof(next());
            else if (a == "--lr-sched") lr_sched = next();
            else if (a == "--wd") wd = std::stof(next());
            else if (a == "--max-grad-norm") max_grad_norm = std::stof(next());
            else if (a == "--kl-beta") kl_beta = std::stof(next());
            else if (a == "--dpo-beta") dpo_beta = std::stof(next());
            else if (a == "--dpo-label-smoothing") dpo_ls = std::stof(next());
            else if (a == "--dpo-sft-weight") dpo_sft_w = std::stof(next());
            else if (a == "--precompute-ref") precompute_ref = true;
            else if (a == "--pack") pack_seqs = true;
            else if (a == "--no-chat-template") use_chat_template = false;
            else if (a == "--thinking") enable_thinking = true;
            else if (a == "--no-assistant-only") assistant_only = false;
            else if (a == "--save-lora") save_lora = next();
            else if (a == "--resume-lora") resume_lora = next();
            else if (a == "--dp-rank") dp_rank = std::stoi(next());
            else if (a == "--dp-host") dp_host = next();
            else if (a == "--dp-port") dp_port = std::stoi(next());
            else if (a == "--seed") seed = std::stoull(next());
            else throw std::runtime_error("Unknown argument: " + a);
        }

        if (model_dir.empty()) {
            print_usage();
            return 1;
        }

        if (rank < 1 || rank > 64 || seq < 2 || bs < 1 || grad_accum < 1 ||
            loops < 1 || loops > 4 || dp_rank < -1 || dp_rank > 1) {
            throw std::invalid_argument("Expected rank 1..64, seq >= 2, positive bs and grad-accum, loops 1..4 and dp-rank 0 or 1");
        }
        // Preflight output directory check before training
        if (!save_lora.empty() && dp_rank <= 0) {
            namespace fs = std::filesystem;
            fs::create_directories(save_lora);
            fs::path probe = fs::path(save_lora) / ".d2s_write_probe.tmp";
            {
                std::ofstream ofs(probe, std::ios::binary | std::ios::trunc);
                if (!ofs) throw std::runtime_error("Cannot write to --save-lora dir: " + save_lora);
            }
            fs::remove(probe);
        }

        TrainTcpAllReduce dp;
        if (dp_rank >= 0) {
            dp.init(dp_rank, dp_host, dp_port);
        }

        TrainLoraConfig lcfg;
        lcfg.rank = rank;
        lcfg.alpha = alpha;
        lcfg.seed = seed;
        lcfg.targets = targets;
        lcfg.layers = layers;

        const bool is_dpo = (mode == "bench-dpo" || mode == "train-dpo");
        const int alloc_bs = (is_dpo || mode == "gradcheck") ? (2 * bs) : bs;
        const int alloc_loops = (mode == "gradcheck") ? std::max(loops, 2) : loops;

        Dory2Trainer trainer;
        trainer.init(model_dir, lcfg, alloc_bs, seq, alloc_loops, chunk);

        if (!resume_lora.empty()) {
            trainer.lora().load_peft(resume_lora, trainer.stream());
        }

        TrainOptimConfig opt;
        opt.lr = lr;
        opt.weight_decay = wd;

        // =====================================================================
        // Mode 1: Full 52-Layer E2E Finite-Difference Gradcheck (K=1 & K=2)
        // =====================================================================
        if (mode == "gradcheck") {
            std::vector<int32_t> ids, tgts;
            make_synthetic_batch(ids, tgts, bs, seq, seed);
            bool ok1 = trainer.gradcheck_e2e(ids.data(), tgts.data(), bs, seq, 1);
            bool ok2 = trainer.gradcheck_e2e(ids.data(), tgts.data(), bs, seq, 2);
            std::vector<int32_t> dpo_ids, dpo_tgts;
            make_synthetic_batch(dpo_ids, dpo_tgts, 2 * bs, seq, seed + 777);
            bool ok3 = trainer.gradcheck_dpo_e2e(dpo_ids.data(), dpo_tgts.data(), bs, seq, 2);
            bool ok4 = trainer.gradcheck_packed_parity(seq, 2);
            return (ok1 && ok2 && ok3 && ok4) ? 0 : 1;
        }

        // =====================================================================
        // Mode 2: SFT / DPO Throughput Benchmark
        // =====================================================================
        if (mode == "bench-sft" || mode == "bench-dpo") {
            int bench_steps = (steps > 0) ? steps : 5;
            std::vector<int32_t> ids, tgts;
            make_synthetic_batch(ids, tgts, alloc_bs, seq, seed + (dp_rank >= 0 ? dp_rank : 0));

            for (int w = 0; w < warmup_iters; ++w) {
                if (is_dpo) {
                    trainer.dpo_forward_backward(ids.data(), tgts.data(), bs, seq, loops,
                                                 dpo_beta, dpo_ls, dpo_sft_w, true, nullptr,
                                                 dp.active() ? &dp : nullptr);
                } else {
                    trainer.sft_forward_backward(ids.data(), tgts.data(), bs, seq, loops,
                                                 kl_beta, true, nullptr, dp.active() ? &dp : nullptr);
                }
                trainer.optimizer_step(opt, w + 1, 1.0f, max_grad_norm);
            }

            double sum_ms = 0.0, sum_fwd = 0.0, sum_head = 0.0, sum_bwd = 0.0, sum_comm = 0.0;
            for (int s = 0; s < bench_steps; ++s) {
                TrainStepMetrics sm;
                if (is_dpo) {
                    sm = trainer.dpo_forward_backward(ids.data(), tgts.data(), bs, seq, loops,
                                                      dpo_beta, dpo_ls, dpo_sft_w, true, nullptr,
                                                      dp.active() ? &dp : nullptr);
                } else {
                    sm = trainer.sft_forward_backward(ids.data(), tgts.data(), bs, seq, loops,
                                                      kl_beta, true, nullptr, dp.active() ? &dp : nullptr);
                }
                auto t_opt = std::chrono::steady_clock::now();
                trainer.optimizer_step(opt, warmup_iters + s + 1, 1.0f, max_grad_norm);
                double opt_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_opt).count();
                sum_ms += sm.ms_total + opt_ms;
                sum_fwd += sm.ms_fwd;
                sum_head += sm.ms_head;
                sum_bwd += sm.ms_bwd;
                sum_comm += sm.ms_comm;
                std::printf("[bench][step %d/%d] loss=%.4f total=%.1fms (fwd=%.1f head=%.1f bwd=%.1f comm=%.1f opt=%.1f)\n",
                            s + 1, bench_steps, sm.loss, sm.ms_total + opt_ms,
                            sm.ms_fwd, sm.ms_head, sm.ms_bwd, sm.ms_comm, opt_ms);
            }
            double avg_ms = sum_ms / bench_steps;
            double toks_per_node = static_cast<double>(alloc_bs * seq);
            double tps_node = toks_per_node / (avg_ms * 1e-3);
            double tps_global = dp.active() ? (2.0 * tps_node) : tps_node;
            std::printf("=== %s Summary (K=%d, bs=%d, seq=%d, rank=%d, dp=%s) ===\n"
                        "  avg_step=%.1f ms (fwd=%.1f, head=%.1f, bwd=%.1f, comm=%.1f)\n"
                        "  throughput=%.1f tok/s (per-node) | %.1f tok/s (global)\n",
                        mode.c_str(), loops, bs, seq, rank, dp.active() ? "2-node" : "1-node",
                        avg_ms, sum_fwd / bench_steps, sum_head / bench_steps,
                        sum_bwd / bench_steps, sum_comm / bench_steps,
                        tps_node, tps_global);
            return 0;
        }

        // =====================================================================
        // Mode 3: Synthetic Overfit Convergence Test
        // =====================================================================
        if (mode == "train-overfit") {
            int n_steps = (steps > 0) ? steps : 15;
            std::vector<int32_t> ids, tgts;
            make_synthetic_batch(ids, tgts, bs, seq, seed);
            for (int s = 1; s <= n_steps; ++s) {
                auto sm = trainer.sft_forward_backward(ids.data(), tgts.data(), bs, seq, loops,
                                                       kl_beta, true, nullptr, dp.active() ? &dp : nullptr);
                float gnorm = trainer.optimizer_step(opt, s, 1.0f, max_grad_norm);
                std::printf("[overfit step %2d/%d] loss=%.4f grad_norm=%.4f ms=%.1f\n",
                            s, n_steps, sm.loss, gnorm, sm.ms_total);
            }
            if (!save_lora.empty() && dp_rank <= 0) {
                trainer.lora().export_peft(save_lora, trainer.stream());
            }
            return 0;
        }

        // =====================================================================
        // Mode 4: Real JSONL SFT (+ optional KL-SFT + Sequence Packing)
        // =====================================================================
        if (mode == "train-sft") {
            if (data_path.empty()) throw std::runtime_error("train-sft requires --data <jsonl>");
            Tokenizer tok;
            tok.load_from_dir(model_dir);

            DatasetOptions dopts;
            dopts.seq_len = seq;
            dopts.assistant_only = assistant_only;
            dopts.use_chat_template = use_chat_template;
            dopts.enable_thinking = enable_thinking;

            auto samples = load_sft_jsonl(data_path, tok, dopts);
            if (pack_seqs) samples = pack_sft_samples(samples, seq, tok.pad_id());
            if (samples.empty()) throw std::runtime_error("No valid SFT samples loaded!");

            std::vector<SftSample> eval_samples;
            if (!eval_path.empty()) eval_samples = load_sft_jsonl(eval_path, tok, dopts);

            const int world_size = dp.active() ? 2 : 1;
            const int my_rank = dp.active() ? dp_rank : 0;
            const int micro_per_opt = bs * grad_accum * world_size;
            const int steps_per_epoch = std::max(1, static_cast<int>(samples.size()) / std::max(1, micro_per_opt));
            const int total_steps = (steps > 0) ? steps : (epochs * steps_per_epoch);
            const int warmup_steps = static_cast<int>(std::round(warmup_ratio * total_steps));

            std::printf("[train-sft] samples=%zu, epochs=%d, total_steps=%d, warmup=%d, eff_bs=%d (bs=%d x accum=%d x dp=%d), K=%d, lr=%.2e\n",
                        samples.size(), epochs, total_steps, warmup_steps,
                        micro_per_opt, bs, grad_accum, world_size, loops, lr);

            std::vector<size_t> order(samples.size());
            std::iota(order.begin(), order.end(), 0);
            std::mt19937_64 rng(seed);
            size_t cursor = 0;

            std::vector<int32_t> b_ids(static_cast<size_t>(bs) * seq);
            std::vector<int32_t> b_tgts(static_cast<size_t>(bs) * seq);
            std::vector<int32_t> b_docs(static_cast<size_t>(bs) * seq);

            for (int step = 1; step <= total_steps; ++step) {
                auto t_step = std::chrono::steady_clock::now();
                double acc_loss = 0.0, acc_kl = 0.0;
                int acc_valid = 0;

                for (int ga = 0; ga < grad_accum; ++ga) {
                    for (int b = 0; b < bs; ++b) {
                        if (cursor == 0 || cursor >= order.size()) {
                            std::shuffle(order.begin(), order.end(), rng);
                            cursor = 0;
                        }
                        // Deterministic rank sharding
                        size_t pick = (cursor + static_cast<size_t>(my_rank)) % order.size();
                        const auto& smp = samples[order[pick]];
                        cursor += static_cast<size_t>(world_size);

                        std::memcpy(b_ids.data() + static_cast<size_t>(b) * seq, smp.input_ids.data(), seq * sizeof(int32_t));
                        std::memcpy(b_tgts.data() + static_cast<size_t>(b) * seq, smp.targets.data(), seq * sizeof(int32_t));
                        std::memcpy(b_docs.data() + static_cast<size_t>(b) * seq, smp.doc_ids.data(), seq * sizeof(int32_t));
                    }
                    bool is_last_ga = (ga == grad_accum - 1);
                    auto sm = trainer.sft_forward_backward(
                        b_ids.data(), b_tgts.data(), bs, seq, loops,
                        kl_beta, /*zero_grads=*/(ga == 0),
                        pack_seqs ? b_docs.data() : nullptr,
                        (dp.active() && is_last_ga) ? &dp : nullptr);
                    acc_loss += sm.loss;
                    acc_kl += sm.kl_loss;
                    acc_valid += sm.valid_tokens;
                }

                float cur_lr = compute_lr(step, total_steps, warmup_steps, lr, min_lr, lr_sched);
                opt.lr = cur_lr;
                float gnorm = trainer.optimizer_step(opt, step, 1.0f / static_cast<float>(grad_accum), max_grad_norm);
                double step_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_step).count();

                float log_loss = static_cast<float>(acc_loss / grad_accum);
                if (dp.active()) log_loss = dp.allreduce_scalar_avg(log_loss);
                double tps = static_cast<double>(micro_per_opt * seq) / (step_ms * 1e-3);

                if (dp_rank <= 0) {
                    std::printf("[SFT step %4d/%d] loss=%.4f", step, total_steps, log_loss);
                    if (kl_beta > 0.0f) std::printf(" kl=%.4f", acc_kl / grad_accum);
                    std::printf(" gnorm=%.3f lr=%.2e valid=%d ms=%.0f tok/s=%.0f\n",
                                gnorm, cur_lr, acc_valid, step_ms, tps);
                    std::fflush(stdout);
                }

                if (eval_every > 0 && !eval_samples.empty() && (step % eval_every == 0) && dp_rank <= 0) {
                    double ev_sum = 0.0;
                    int ev_n = std::min<int>(static_cast<int>(eval_samples.size()), 16);
                    for (int e = 0; e < ev_n; ++e) {
                        ev_sum += trainer.eval_sft_loss(eval_samples[e].input_ids.data(),
                                                        eval_samples[e].targets.data(), 1, seq, loops);
                    }
                    std::printf("  [EVAL step %d] val_loss=%.4f (n=%d)\n", step, ev_sum / ev_n, ev_n);
                }

                if (save_every > 0 && !save_lora.empty() && (step % save_every == 0) && dp_rank <= 0) {
                    trainer.lora().export_peft(save_lora + "_step" + std::to_string(step), trainer.stream());
                }
            }

            if (!save_lora.empty() && dp_rank <= 0) {
                trainer.lora().export_peft(save_lora, trainer.stream());
            }
            return 0;
        }

        // =====================================================================
        // Mode 5: Real JSONL Reference-Shared DPO
        // =====================================================================
        if (mode == "train-dpo") {
            if (data_path.empty()) throw std::runtime_error("train-dpo requires --data <jsonl>");
            Tokenizer tok;
            tok.load_from_dir(model_dir);

            DatasetOptions dopts;
            dopts.seq_len = seq;
            dopts.assistant_only = true;
            dopts.use_chat_template = use_chat_template;
            dopts.enable_thinking = enable_thinking;

            auto pairs = load_dpo_jsonl(data_path, tok, dopts);
            if (pairs.empty()) throw std::runtime_error("No valid DPO pairs loaded!");

            // Optional 1-time frozen reference log-prob precomputation (2x faster DPO steps!)
            if (precompute_ref) {
                auto t_pre = std::chrono::steady_clock::now();
                std::vector<int32_t> p_ids(static_cast<size_t>(2) * seq);
                std::vector<int32_t> p_tgts(static_cast<size_t>(2) * seq);
                for (size_t i = 0; i < pairs.size(); ++i) {
                    std::memcpy(p_ids.data(), pairs[i].chosen_ids.data(), seq * sizeof(int32_t));
                    std::memcpy(p_ids.data() + seq, pairs[i].rejected_ids.data(), seq * sizeof(int32_t));
                    std::memcpy(p_tgts.data(), pairs[i].chosen_tgts.data(), seq * sizeof(int32_t));
                    std::memcpy(p_tgts.data() + seq, pairs[i].rejected_tgts.data(), seq * sizeof(int32_t));
                    auto sums = trainer.compute_seq_sum_logp(p_ids.data(), p_tgts.data(), 2, seq, loops, /*enable_lora=*/false);
                    pairs[i].has_ref_logp = true;
                    pairs[i].ref_chosen_logp = sums[0];
                    pairs[i].ref_rejected_logp = sums[1];
                }
                double pre_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre).count();
                if (dp_rank <= 0) {
                    std::printf("[train-dpo] Precomputed frozen reference log-probs for %zu pairs in %.2fs!\n",
                                pairs.size(), pre_s);
                }
            }

            const int world_size = dp.active() ? 2 : 1;
            const int my_rank = dp.active() ? dp_rank : 0;
            const int pairs_per_opt = bs * grad_accum * world_size;
            const int steps_per_epoch = std::max(1, static_cast<int>(pairs.size()) / std::max(1, pairs_per_opt));
            const int total_steps = (steps > 0) ? steps : (epochs * steps_per_epoch);
            const int warmup_steps = static_cast<int>(std::round(warmup_ratio * total_steps));

            std::printf("[train-dpo] pairs=%zu, epochs=%d, total_steps=%d, warmup=%d, eff_pairs=%d, K=%d, beta=%.3f, ls=%.3f, sft_w=%.3f, lr=%.2e\n",
                        pairs.size(), epochs, total_steps, warmup_steps,
                        pairs_per_opt, loops, dpo_beta, dpo_ls, dpo_sft_w, lr);

            std::vector<size_t> order(pairs.size());
            std::iota(order.begin(), order.end(), 0);
            std::mt19937_64 rng(seed);
            size_t cursor = 0;

            std::vector<int32_t> b_ids(static_cast<size_t>(2 * bs) * seq);
            std::vector<int32_t> b_tgts(static_cast<size_t>(2 * bs) * seq);
            std::vector<float> b_ref(static_cast<size_t>(2 * bs), 0.0f);

            for (int step = 1; step <= total_steps; ++step) {
                auto t_step = std::chrono::steady_clock::now();
                double acc_loss = 0.0, acc_rc = 0.0, acc_rr = 0.0;

                for (int ga = 0; ga < grad_accum; ++ga) {
                    bool all_precomp = precompute_ref;
                    for (int p = 0; p < bs; ++p) {
                        if (cursor == 0 || cursor >= order.size()) {
                            std::shuffle(order.begin(), order.end(), rng);
                            cursor = 0;
                        }
                        size_t pick = (cursor + static_cast<size_t>(my_rank)) % order.size();
                        const auto& pr = pairs[order[pick]];
                        cursor += static_cast<size_t>(world_size);

                        std::memcpy(b_ids.data() + static_cast<size_t>(p) * seq, pr.chosen_ids.data(), seq * sizeof(int32_t));
                        std::memcpy(b_tgts.data() + static_cast<size_t>(p) * seq, pr.chosen_tgts.data(), seq * sizeof(int32_t));
                        std::memcpy(b_ids.data() + static_cast<size_t>(bs + p) * seq, pr.rejected_ids.data(), seq * sizeof(int32_t));
                        std::memcpy(b_tgts.data() + static_cast<size_t>(bs + p) * seq, pr.rejected_tgts.data(), seq * sizeof(int32_t));
                        if (pr.has_ref_logp) {
                            b_ref[p] = pr.ref_chosen_logp;
                            b_ref[bs + p] = pr.ref_rejected_logp;
                        } else {
                            all_precomp = false;
                        }
                    }
                    bool is_last_ga = (ga == grad_accum - 1);
                    auto sm = trainer.dpo_forward_backward(
                        b_ids.data(), b_tgts.data(), bs, seq, loops,
                        dpo_beta, dpo_ls, dpo_sft_w, /*zero_grads=*/(ga == 0),
                        all_precomp ? b_ref.data() : nullptr,
                        (dp.active() && is_last_ga) ? &dp : nullptr);
                    acc_loss += sm.loss;
                    acc_rc += sm.chosen_reward;
                    acc_rr += sm.rejected_reward;
                }

                float cur_lr = compute_lr(step, total_steps, warmup_steps, lr, min_lr, lr_sched);
                opt.lr = cur_lr;
                float gnorm = trainer.optimizer_step(opt, step, 1.0f / static_cast<float>(grad_accum), max_grad_norm);
                double step_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_step).count();

                float log_loss = static_cast<float>(acc_loss / grad_accum);
                float log_rc = static_cast<float>(acc_rc / grad_accum);
                float log_rr = static_cast<float>(acc_rr / grad_accum);
                if (dp.active()) {
                    log_loss = dp.allreduce_scalar_avg(log_loss);
                    log_rc = dp.allreduce_scalar_avg(log_rc);
                    log_rr = dp.allreduce_scalar_avg(log_rr);
                }
                double tps = static_cast<double>(pairs_per_opt * 2 * seq) / (step_ms * 1e-3);

                if (dp_rank <= 0) {
                    std::printf("[DPO step %4d/%d] loss=%.4f rew_c=%+.3f rew_r=%+.3f margin=%+.3f gnorm=%.3f lr=%.2e ms=%.0f tok/s=%.0f\n",
                                step, total_steps, log_loss, log_rc, log_rr, log_rc - log_rr,
                                gnorm, cur_lr, step_ms, tps);
                    std::fflush(stdout);
                }

                if (save_every > 0 && !save_lora.empty() && (step % save_every == 0) && dp_rank <= 0) {
                    trainer.lora().export_peft(save_lora + "_step" + std::to_string(step), trainer.stream());
                }
            }

            if (!save_lora.empty() && dp_rank <= 0) {
                trainer.lora().export_peft(save_lora, trainer.stream());
            }
            return 0;
        }

        throw std::runtime_error("Unknown --mode: " + mode);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[d2s-train][ERROR] %s\n", e.what());
        return 1;
    }
}

#else
int main() {
    std::printf("d2s-train requires D2S_HIP=ON\n");
    return 0;
}
#endif
