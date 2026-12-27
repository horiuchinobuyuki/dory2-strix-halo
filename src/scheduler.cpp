#include "d2s/scheduler.hpp"

#include <algorithm>
#include <stdexcept>

namespace d2s {

const char* tier_name(PriorityTier t) {
    switch (t) {
        case PriorityTier::InteractiveHigh: return "interactive-high";
        case PriorityTier::Interactive:     return "interactive";
        case PriorityTier::InteractiveLow:  return "interactive-low";
        case PriorityTier::Batch:           return "batch";
        case PriorityTier::Background:      return "background";
    }
    return "interactive";
}

PriorityTier parse_tier(const std::string& s) {
    if (s == "interactive-high") return PriorityTier::InteractiveHigh;
    if (s == "interactive" || s == "interactive-mid") return PriorityTier::Interactive;
    if (s == "interactive-low") return PriorityTier::InteractiveLow;
    if (s == "batch") return PriorityTier::Batch;
    if (s == "background") return PriorityTier::Background;
    return PriorityTier::Interactive;
}

void Dory2Scheduler::init(const SchedulerConfig& cfg, Dory2HybridCacheManager* cache, MultiLoraRegistry* lora) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
    cache_ = cache;
    lora_ = lora;
    waiting_.clear();
    running_.clear();
    swapped_.clear();
    next_id_ = 1;
    total_steps_ = 0;
    total_preemptions_ = 0;
}

uint64_t Dory2Scheduler::submit(std::shared_ptr<SequenceRequest> req) {
    std::lock_guard<std::mutex> lk(mu_);
    req->id = next_id_++;
    req->arrival_time = std::chrono::steady_clock::now();
    req->sampling.num_loops = std::clamp(req->sampling.num_loops, 1, cfg_.max_loops);
    if (lora_ && !req->adapter_name.empty()) {
        req->adapter_id = lora_->adapter_id(req->adapter_name);
        req->adapter_ns = lora_->adapter_namespace(req->adapter_name);
    }
    req->state = SeqState::Waiting;
    waiting_.push_back(std::move(req));
    return waiting_.back()->id;
}

bool Dory2Scheduler::cancel(uint64_t req_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto erase_from = [&](std::vector<std::shared_ptr<SequenceRequest>>& vec) -> bool {
        for (auto it = vec.begin(); it != vec.end(); ++it) {
            if ((*it)->id == req_id) {
                auto seq = *it;
                vec.erase(it);
                if (cache_) {
                    cache_->release_kv_blocks(seq->kv_blocks);
                    cache_->free_gdp_slot(seq->gdp_slot);
                    cache_->free_host_swap_blocks(seq->host_swap_blocks);
                }
                seq->kv_blocks.clear();
                seq->host_swap_blocks.clear();
                seq->gdp_slot = -1;
                seq->state = SeqState::Cancelled;
                return true;
            }
        }
        return false;
    };
    return erase_from(waiting_) || erase_from(running_) || erase_from(swapped_);
}

bool Dory2Scheduler::preempt_one_lower_tier(PriorityTier requester, StepPlan& plan) {
    int victim_idx = -1;
    for (int i = static_cast<int>(running_.size()) - 1; i >= 0; --i) {
        if (static_cast<int>(running_[i]->tier) > static_cast<int>(requester)) {
            if (victim_idx < 0 || static_cast<int>(running_[i]->tier) > static_cast<int>(running_[victim_idx]->tier)) {
                victim_idx = i;
            }
        }
    }
    if (victim_idx < 0 || !cache_) return false;
    auto victim = running_[victim_idx];
    running_.erase(running_.begin() + victim_idx);

    if (cfg_.enable_host_swap && !victim->kv_blocks.empty()) {
        auto host_blks = cache_->swap_out_blocks(victim->kv_blocks);
        if (!host_blks.empty()) {
            SwapOp op;
            op.seq_id = victim->id;
            op.is_swap_in = false;
            op.gpu_blocks = victim->kv_blocks;
            op.host_blocks = host_blks;
            plan.swap_ops.push_back(std::move(op));
            victim->host_swap_blocks = std::move(host_blks);
            victim->kv_blocks.clear();
            cache_->free_gdp_slot(victim->gdp_slot);
            victim->gdp_slot = -1;
            victim->state = SeqState::SwappedOut;
            swapped_.push_back(victim);
            ++total_preemptions_;
            ++plan.preemptions_this_step;
            return true;
        }
    }
    // Fallback: release and return to waiting
    cache_->release_kv_blocks(victim->kv_blocks);
    cache_->free_gdp_slot(victim->gdp_slot);
    victim->kv_blocks.clear();
    victim->gdp_slot = -1;
    victim->computed_tokens = 0;
    victim->state = SeqState::Waiting;
    waiting_.push_back(victim);
    ++total_preemptions_;
    ++plan.preemptions_this_step;
    return true;
}

bool Dory2Scheduler::ensure_kv_blocks(SequenceRequest& seq, int target_tokens, StepPlan& plan) {
    if (!cache_) return true;
    int needed_blocks = (target_tokens + kKvBlockSize - 1) / kKvBlockSize;
    while (static_cast<int>(seq.kv_blocks.size()) < needed_blocks) {
        int32_t bid = cache_->alloc_kv_block();
        if (bid < 0) {
            if (!preempt_one_lower_tier(seq.tier, plan)) return false;
            continue;
        }
        seq.kv_blocks.push_back(bid);
    }
    return true;
}

StepPlan Dory2Scheduler::schedule_next_step() {
    std::lock_guard<std::mutex> lk(mu_);
    StepPlan plan;
    if (!cache_) return plan;

    // Sort waiting queue by priority tier (FIFO within tier)
    std::stable_sort(waiting_.begin(), waiting_.end(), [](const auto& a, const auto& b) {
        return static_cast<int>(a->tier) < static_cast<int>(b->tier);
    });

    // 1. Resume swapped-out sequences if capacity permits
    for (auto it = swapped_.begin(); it != swapped_.end() && static_cast<int>(running_.size()) < cfg_.max_active_seqs;) {
        auto seq = *it;
        if (cache_->free_gdp_slots() > 0 &&
            cache_->free_kv_blocks_including_evictable() >= static_cast<int>(seq->host_swap_blocks.size())) {
            int32_t slot = cache_->alloc_gdp_slot();
            auto gpu_blks = cache_->swap_in_blocks(seq->host_swap_blocks);
            if (slot >= 0 && !gpu_blks.empty()) {
                SwapOp op;
                op.seq_id = seq->id;
                op.is_swap_in = true;
                op.host_blocks = seq->host_swap_blocks;
                op.gpu_blocks = gpu_blks;
                plan.swap_ops.push_back(std::move(op));
                seq->gdp_slot = slot;
                seq->kv_blocks = std::move(gpu_blks);
                seq->host_swap_blocks.clear();
                seq->state = SeqState::Running;
                running_.push_back(seq);
                it = swapped_.erase(it);
                continue;
            }
            if (slot >= 0) cache_->free_gdp_slot(slot);
        }
        ++it;
    }

    // 2. Admit waiting sequences (with Hybrid Prefix Cache lookup salted by num_loops & adapter_ns)
    for (auto it = waiting_.begin(); it != waiting_.end();) {
        auto seq = *it;
        if (static_cast<int>(running_.size()) >= cfg_.max_active_seqs) {
            if (!preempt_one_lower_tier(seq->tier, plan)) break;
        }
        if (cache_->free_gdp_slots() <= 0) {
            if (!preempt_one_lower_tier(seq->tier, plan)) break;
        }
        int32_t slot = cache_->alloc_gdp_slot();
        if (slot < 0) break;

        if (cfg_.enable_prefix_cache && !seq->prompt_tokens.empty()) {
            auto pm = cache_->match_prefix(seq->prompt_tokens, seq->sampling.num_loops, seq->adapter_ns, 1, true);
            seq->kv_blocks = std::move(pm.kv_block_ids);
            seq->cached_prefix_tokens = pm.matched_tokens;
            seq->computed_tokens = pm.matched_tokens;
            seq->matched_gdp_checkpoint = pm.gdp_checkpoint_slot;
        }
        seq->gdp_slot = slot;
        seq->state = SeqState::Running;
        running_.push_back(seq);
        it = waiting_.erase(it);
    }

    // 3. Build token slices: decode first, then chunked prefill within max_step_tokens
    int budget = cfg_.max_step_tokens;
    std::vector<uint32_t> token_adapter_ids;
    int max_k = 1;

    // Decode pass
    for (auto& seq : running_) {
        int prompt_len = static_cast<int>(seq->prompt_tokens.size());
        if (seq->computed_tokens < prompt_len) continue;
        if (budget <= 0) break;
        int next_total = seq->computed_tokens + 1;
        if (!ensure_kv_blocks(*seq, next_total, plan)) continue;

        ScheduledTokenSlice sl;
        sl.seq = seq;
        sl.start_pos = seq->computed_tokens;
        sl.num_tokens = 1;
        sl.num_loops = seq->sampling.num_loops;
        sl.adapter_id = seq->adapter_id;
        sl.is_decode = true;
        sl.needs_logits = true;

        int d_loops = seq->sampling.speculative_draft_loops > 0
            ? seq->sampling.speculative_draft_loops
            : cfg_.loop_draft_loops;
        if (cfg_.enable_loop_draft && d_loops >= 1 && d_loops < sl.num_loops) {
            sl.use_loop_draft = true;
            sl.draft_loops = d_loops;
            sl.num_spec_tokens = cfg_.num_speculative_tokens;
            plan.has_loop_draft_candidates = true;
        }

        max_k = std::max(max_k, sl.num_loops);
        token_adapter_ids.push_back(sl.adapter_id);
        plan.slices.push_back(std::move(sl));
        plan.total_tokens += 1;
        budget -= 1;
    }

    // Chunked prefill pass
    for (auto& seq : running_) {
        int prompt_len = static_cast<int>(seq->prompt_tokens.size());
        if (seq->computed_tokens >= prompt_len) continue;
        if (budget <= 0) break;
        int rem = prompt_len - seq->computed_tokens;
        int chunk_cap = is_interactive_tier(seq->tier) ? cfg_.interactive_prefill_chunk : budget;
        int n_tok = std::min({rem, budget, chunk_cap});
        if (n_tok <= 0) continue;
        if (!ensure_kv_blocks(*seq, seq->computed_tokens + n_tok, plan)) continue;

        ScheduledTokenSlice sl;
        sl.seq = seq;
        sl.start_pos = seq->computed_tokens;
        sl.num_tokens = n_tok;
        sl.num_loops = seq->sampling.num_loops;
        sl.adapter_id = seq->adapter_id;
        sl.is_decode = false;
        sl.needs_logits = (seq->computed_tokens + n_tok == prompt_len);

        max_k = std::max(max_k, sl.num_loops);
        for (int t = 0; t < n_tok; ++t) token_adapter_ids.push_back(sl.adapter_id);
        plan.slices.push_back(std::move(sl));
        plan.total_tokens += n_tok;
        budget -= n_tok;
    }

    plan.batch_max_loops = max_k;
    if (lora_) {
        plan.lora_plan = lora_->build_batch_plan(token_adapter_ids);
    }
    if (!plan.slices.empty()) ++total_steps_;
    return plan;
}

void Dory2Scheduler::finish_sequence(std::shared_ptr<SequenceRequest> seq, const std::string& reason) {
    seq->finish_reason = reason;
    seq->state = SeqState::Finished;
    if (cache_) {
        if (cfg_.enable_prefix_cache && !seq->prompt_tokens.empty()) {
            int ckpt_len = (static_cast<int>(seq->prompt_tokens.size()) / kGdpCheckpointAlign) * kGdpCheckpointAlign;
            cache_->register_prefix(seq->prompt_tokens, seq->kv_blocks, ckpt_len, seq->sampling.num_loops, seq->adapter_ns);
        }
        cache_->release_kv_blocks(seq->kv_blocks);
        cache_->free_gdp_slot(seq->gdp_slot);
    }
    seq->kv_blocks.clear();
    seq->gdp_slot = -1;
    running_.erase(std::remove(running_.begin(), running_.end(), seq), running_.end());
}

void Dory2Scheduler::on_step_complete(const StepPlan& plan,
                                      const std::vector<int32_t>& sampled_tokens,
                                      const std::vector<int>& eos_ids) {
    std::lock_guard<std::mutex> lk(mu_);
    size_t tok_idx = 0;
    for (const auto& sl : plan.slices) {
        auto seq = sl.seq;
        seq->computed_tokens += sl.num_tokens;
        if (!sl.needs_logits) continue;
        if (tok_idx >= sampled_tokens.size()) break;

        int32_t next_tok = sampled_tokens[tok_idx++];
        seq->output_tokens.push_back(next_tok);

        bool is_eos = !seq->sampling.ignore_eos &&
                      std::find(eos_ids.begin(), eos_ids.end(), next_tok) != eos_ids.end();
        bool hit_max = static_cast<int>(seq->output_tokens.size()) >= seq->sampling.max_tokens;
        bool hit_ctx = (static_cast<int>(seq->prompt_tokens.size() + seq->output_tokens.size())) >= cfg_.max_ctx;

        bool finished = is_eos || hit_max || hit_ctx;
        std::string reason = is_eos ? "stop" : "length";
        if (seq->on_token) seq->on_token(next_tok, finished, reason);
        if (finished) finish_sequence(seq, reason);
    }
}

bool Dory2Scheduler::has_pending_work() const {
    std::lock_guard<std::mutex> lk(mu_);
    return !waiting_.empty() || !running_.empty() || !swapped_.empty();
}

SchedulerStats Dory2Scheduler::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    SchedulerStats s;
    s.waiting = static_cast<int>(waiting_.size());
    s.running = static_cast<int>(running_.size());
    s.swapped_out = static_cast<int>(swapped_.size());
    s.total_steps = total_steps_;
    s.total_preemptions = total_preemptions_;
    return s;
}

} // namespace d2s
