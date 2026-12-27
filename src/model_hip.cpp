#include "d2s/model_hip.hpp"

#if D2S_USE_HIP

#include "d2s/engine.hpp"
#include "d2s/json.hpp"
#include "d2s/kernels_hip.hpp"
#include "d2s/safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <unordered_set>

namespace d2s {

namespace {

static float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static hip_bfloat16 f32_to_bf16_host(float f) {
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

static std::vector<float> tensor_to_f32_host(const TensorView& tv) {
    const size_t n = tv.numel();
    std::vector<float> out(n);
    if (tv.dtype == TensorDType::BF16) {
        const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_bits_to_f32(p[i]);
    } else if (tv.dtype == TensorDType::F32) {
        std::memcpy(out.data(), tv.data, n * sizeof(float));
    } else {
        throw std::runtime_error("tensor_to_f32_host: unsupported dtype for " + tv.name);
    }
    return out;
}

// Host FP32 linear: out[out_dim] = W[out_dim, in_dim] @ x[in_dim] + bias[out_dim]
static std::vector<float> host_linear_f32(const std::vector<float>& x,
                                          const TensorView& w_tv,
                                          const TensorView* b_tv) {
    const int out_dim = static_cast<int>(w_tv.shape[0]);
    const int in_dim = static_cast<int>(w_tv.shape[1]);
    auto w = tensor_to_f32_host(w_tv);
    std::vector<float> b;
    if (b_tv) b = tensor_to_f32_host(*b_tv);

    std::vector<float> y(static_cast<size_t>(out_dim), 0.0f);
    for (int o = 0; o < out_dim; ++o) {
        double acc = b_tv ? static_cast<double>(b[o]) : 0.0;
        const float* wr = w.data() + static_cast<size_t>(o) * in_dim;
        for (int i = 0; i < in_dim; ++i) {
            acc += static_cast<double>(wr[i]) * static_cast<double>(x[i]);
        }
        y[o] = static_cast<float>(acc);
    }
    return y;
}

// Fast multi-row host FP32 linear: reads BF16 weight matrix ONCE for all `xs.size()` rows!
// out[row][o] = sum_i W[o, i] * xs[row][i] + bias[o]
static std::vector<std::vector<float>> host_batch_linear_f32(
    const std::vector<std::vector<float>>& xs,
    const TensorView& w_tv,
    const TensorView* b_tv) {
    const int n_rows = static_cast<int>(xs.size());
    const int out_dim = static_cast<int>(w_tv.shape[0]);
    const int in_dim = static_cast<int>(w_tv.shape[1]);
    std::vector<float> b;
    if (b_tv) b = tensor_to_f32_host(*b_tv);

    std::vector<std::vector<float>> ys(static_cast<size_t>(n_rows),
                                       std::vector<float>(static_cast<size_t>(out_dim), 0.0f));
    const bool is_bf16 = (w_tv.dtype == TensorDType::BF16);
    const auto* w_u16 = is_bf16 ? reinterpret_cast<const uint16_t*>(w_tv.data) : nullptr;
    const auto* w_f32 = is_bf16 ? nullptr : reinterpret_cast<const float*>(w_tv.data);

    std::vector<float> row_w(static_cast<size_t>(in_dim));
    for (int o = 0; o < out_dim; ++o) {
        const size_t w_off = static_cast<size_t>(o) * in_dim;
        if (is_bf16) {
            for (int i = 0; i < in_dim; ++i) row_w[i] = bf16_bits_to_f32(w_u16[w_off + i]);
        } else {
            std::memcpy(row_w.data(), w_f32 + w_off, static_cast<size_t>(in_dim) * sizeof(float));
        }
        const float bv = b_tv ? b[o] : 0.0f;
        for (int r = 0; r < n_rows; ++r) {
            const float* xr = xs[r].data();
            float acc = bv;
            for (int i = 0; i < in_dim; ++i) acc += row_w[i] * xr[i];
            ys[r][o] = acc;
        }
    }
    return ys;
}

static void parallel_memcpy(void* dst, const void* src, size_t nbytes, int num_threads = 4) {
    if (nbytes < (8ULL << 20) || num_threads <= 1) {
        std::memcpy(dst, src, nbytes);
        return;
    }
    const size_t chunk = (nbytes + static_cast<size_t>(num_threads) - 1) / static_cast<size_t>(num_threads);
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(num_threads - 1));
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    for (int t = 1; t < num_threads; ++t) {
        size_t off = static_cast<size_t>(t) * chunk;
        if (off >= nbytes) break;
        size_t len = std::min(chunk, nbytes - off);
        workers.emplace_back([d, s, off, len]() { std::memcpy(d + off, s + off, len); });
    }
    std::memcpy(d, s, std::min(chunk, nbytes));
    for (auto& w : workers) w.join();
}

// 2-slot pinned Zero-Copy staging ring (hipHostMallocNonCoherent) for fast parallel mmap -> GPU load/quantization.
struct PinnedLoadRing {
    static constexpr size_t kSlotBytes = 96ULL << 20; // 96 MiB (fits in_proj=90MiB & up_proj=75MiB in 1 shot)
    void* h_ptr[2] = {nullptr, nullptr};
    void* d_ptr[2] = {nullptr, nullptr};
    hipEvent_t ev[2] = {nullptr, nullptr};
    bool armed[2] = {false, false};
    int cur = 0;

    void init() {
        for (int i = 0; i < 2; ++i) {
            D2S_HIP_CHECK(hipHostMalloc(&h_ptr[i], kSlotBytes, hipHostMallocNonCoherent));
            D2S_HIP_CHECK(hipHostGetDevicePointer(&d_ptr[i], h_ptr[i], 0));
            D2S_HIP_CHECK(hipEventCreateWithFlags(&ev[i], hipEventDisableTiming));
            armed[i] = false;
        }
        cur = 0;
    }

    int acquire() {
        int s = cur;
        if (armed[s]) {
            D2S_HIP_CHECK(hipEventSynchronize(ev[s]));
            armed[s] = false;
        }
        return s;
    }

    void release(int s, hipStream_t stream) {
        D2S_HIP_CHECK(hipEventRecord(ev[s], stream));
        armed[s] = true;
        cur = s ^ 1;
    }

    void destroy() {
        for (int i = 0; i < 2; ++i) {
            if (ev[i]) {
                if (armed[i]) (void)hipEventSynchronize(ev[i]);
                (void)hipEventDestroy(ev[i]);
                ev[i] = nullptr;
            }
            if (h_ptr[i]) {
                (void)hipHostFree(h_ptr[i]);
                h_ptr[i] = nullptr;
                d_ptr[i] = nullptr;
            }
            armed[i] = false;
        }
    }

    ~PinnedLoadRing() { destroy(); }
};

} // namespace

Dory2ModelHip::~Dory2ModelHip() {
    clear_prefix_cache();
    destroy_decode_graphs();
    if (stream_) {
        (void)hipStreamSynchronize(stream_);
        blas_.destroy();
        (void)hipStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

void Dory2ModelHip::destroy_decode_graphs() {
    for (auto& [k, g] : decode_graphs_) {
        if (g.exec) (void)hipGraphExecDestroy(g.exec);
        if (g.graph) (void)hipGraphDestroy(g.graph);
    }
    decode_graphs_.clear();
}

bool Dory2ModelHip::is_loop_shared_attn(int layer_idx) const {
    return opts_.kv_mode == RecurrentKvCacheMode::LastLoop &&
           layer_idx >= cfg_.n_input_layers &&
           layer_idx < cfg_.n_input_layers + cfg_.n_recurrent_layers &&
           cfg_.layer_types[layer_idx] == LayerType::FullAttention;
}

int Dory2ModelHip::gdp_cache_index(int layer_idx, int loop) const {
    int local = layer_to_gdp_local_[layer_idx];
    const int n_in = cfg_.n_input_layers;
    const int n_rec = cfg_.n_recurrent_layers;
    int in_gdp = cfg_.count_layers(LayerType::LinearAttention, 0, n_in);
    int rec_gdp = cfg_.count_layers(LayerType::LinearAttention, n_in, n_in + n_rec);
    if (layer_idx < n_in) return local;
    if (layer_idx < n_in + n_rec) return in_gdp + loop * rec_gdp + local;
    return in_gdp + cfg_.n_recurrent_loops * rec_gdp + local;
}

int Dory2ModelHip::attn_cache_index(int layer_idx, int loop) const {
    int local = layer_to_attn_local_[layer_idx];
    const int n_in = cfg_.n_input_layers;
    const int n_rec = cfg_.n_recurrent_layers;
    int in_attn = cfg_.count_layers(LayerType::FullAttention, 0, n_in);
    int rec_attn = cfg_.count_layers(LayerType::FullAttention, n_in, n_in + n_rec);
    if (layer_idx < n_in) return local;
    if (layer_idx < n_in + n_rec) {
        int eff_loop = (opts_.kv_mode == RecurrentKvCacheMode::LastLoop) ? 0 : loop;
        return in_attn + eff_loop * rec_attn + local;
    }
    int rec_mult = (opts_.kv_mode == RecurrentKvCacheMode::LastLoop) ? 1 : cfg_.n_recurrent_loops;
    return in_attn + rec_mult * rec_attn + local;
}

void Dory2ModelHip::load(const std::string& model_dir, const Dory2HipOptions& opts) {
    clear_prefix_cache();
    destroy_decode_graphs();
    if (opts.kv_top_blocks < 0 || opts.kv_top_blocks > 8192 ||
        (opts.kv_top_blocks && opts.kv_quant != KvQuantMode::Q4H))
        throw std::runtime_error("--kv-top-blocks requires --kv-quant q4h and a block count from 1 to 8192");
    opts_ = opts;
    if (opts_.kv_top_blocks > 0) opts_.prefix_cache_mb = 0;
    cfg_ = Dory2Config::load_from_dir(model_dir);

    if (!stream_) {
        D2S_HIP_CHECK(hipStreamCreate(&stream_));
        blas_.init(stream_);
    }
    blas_.set_int8_prefill(opts_.enable_int8_prefill);
    blas_.set_w4a4_prefill((opts_.w4a4_prefill != W4A4PrefillMode::Off) ? opts_.w4a4_min_m : 0,
                           opts_.w4a4_clip);

    SafetensorsStore st;
    st.open(model_dir);

    const bool use_q8_w = (opts_.weight_quant == WeightQuantMode::Q8_0);
    const bool use_q5h_w = (opts_.weight_quant == WeightQuantMode::Q5H ||
                            opts_.weight_quant == WeightQuantMode::Q5H_HQ);
    const bool q5h_keep_sensitive_q8 = (opts_.weight_quant == WeightQuantMode::Q5H_HQ);

    PinnedLoadRing ring;
    ring.init();

    auto upload_bf16_fast = [&](const TensorView& tv, DeviceBuffer& dst) {
        if (tv.dtype != TensorDType::BF16) {
            throw std::runtime_error("Expected BF16 tensor for " + tv.name + ", got " + dtype_name(tv.dtype));
        }
        dst.allocate(tv.nbytes);
        if (tv.nbytes < (4ULL << 20)) {
            D2S_HIP_CHECK(hipMemcpyAsync(dst.ptr, tv.data, tv.nbytes, hipMemcpyHostToDevice, stream_));
            return;
        }
        size_t off = 0;
        const auto* src = static_cast<const uint8_t*>(tv.data);
        auto* d_out = static_cast<uint8_t*>(dst.ptr);
        while (off < tv.nbytes) {
            size_t len = std::min(PinnedLoadRing::kSlotBytes, tv.nbytes - off);
            int s = ring.acquire();
            parallel_memcpy(ring.h_ptr[s], src + off, len, 4);
            D2S_HIP_CHECK(hipMemcpyAsync(d_out + off, ring.h_ptr[s], len, hipMemcpyHostToDevice, stream_));
            ring.release(s, stream_);
            off += len;
        }
    };

    auto upload_bf16_tensor_fast = [&](const std::string& name, DeviceBuffer& dst) {
        upload_bf16_fast(st.get(name), dst);
    };

    DeviceBuffer d_col_tmp; // Reusable 72 MiB transpose staging for column-major sparse mlp.down_proj

    auto upload_linear_spans = [&](const std::vector<const TensorView*>& tvs, LinearWeight& dst,
                                   bool sensitive = false, bool build_sparse_col = false) {
        size_t total_bytes = 0;
        int total_N = 0;
        int K = -1;
        for (const TensorView* tv : tvs) {
            if (tv->dtype != TensorDType::BF16) throw std::runtime_error("Expected BF16 tensor for " + tv->name);
            total_bytes += tv->nbytes;
            total_N += static_cast<int>(tv->shape[0]);
            if (K < 0) K = static_cast<int>(tv->shape[1]);
        }
        const bool do_q5h = use_q5h_w && !(q5h_keep_sensitive_q8 && sensitive) && (K % 128) == 0;
        const bool do_q8 = !do_q5h && (use_q8_w || (use_q5h_w && q5h_keep_sensitive_q8 && sensitive)) && (K % 64) == 0;
        const bool want_sparse = build_sparse_col && (total_N % 64) == 0 && (K % 64) == 0;

        if (!do_q5h && !do_q8) {
            dst.bf16.allocate(total_bytes);
            size_t dst_off = 0;
            for (const TensorView* tv : tvs) {
                size_t off = 0;
                const auto* src = static_cast<const uint8_t*>(tv->data);
                while (off < tv->nbytes) {
                    size_t len = std::min(PinnedLoadRing::kSlotBytes, tv->nbytes - off);
                    int s = ring.acquire();
                    parallel_memcpy(ring.h_ptr[s], src + off, len, 4);
                    D2S_HIP_CHECK(hipMemcpyAsync(static_cast<uint8_t*>(dst.bf16.ptr) + dst_off + off,
                                                 ring.h_ptr[s], len, hipMemcpyHostToDevice, stream_));
                    ring.release(s, stream_);
                    off += len;
                }
                dst_off += tv->nbytes;
            }
            if (want_sparse) {
                dst.bf16_col.allocate(total_bytes);
                launch_transpose_bf16_2d(dst.bf16.as<hip_bfloat16>(), dst.bf16_col.as<hip_bfloat16>(),
                                         total_N, K, stream_);
            }
            return;
        }

        if (do_q5h) {
            dst.q5h_lo.allocate(static_cast<size_t>(total_N) * (K / 2) * sizeof(uint8_t));
            dst.q5h_hi.allocate(static_cast<size_t>(total_N) * (K / 32) * sizeof(uint32_t));
            dst.q5h_scales.allocate(static_cast<size_t>(total_N) * (K / 64) * sizeof(uint16_t));
        } else {
            dst.q8_data.allocate(static_cast<size_t>(total_N) * K * sizeof(int8_t));
            dst.q8_scales.allocate(static_cast<size_t>(total_N) * (K / 64) * sizeof(float));
        }

        const size_t row_bytes = static_cast<size_t>(K) * sizeof(hip_bfloat16);
        const int max_chunk_rows = std::max(1, static_cast<int>(PinnedLoadRing::kSlotBytes / row_bytes));

        auto quantize_chunk = [&](const void* d_bf16_ptr, int row_off, int chunk_rows) {
            const auto* src_dev = static_cast<const hip_bfloat16*>(d_bf16_ptr);
            if (do_q5h) {
                launch_quantize_bf16_to_q5h(
                    src_dev,
                    dst.q5h_lo.as<uint8_t>() + static_cast<size_t>(row_off) * (K / 2),
                    dst.q5h_hi.as<uint32_t>() + static_cast<size_t>(row_off) * (K / 32),
                    dst.q5h_scales.as<uint16_t>() + static_cast<size_t>(row_off) * (K / 64),
                    chunk_rows, K, stream_);
            } else {
                launch_quantize_bf16_to_q8_64(
                    src_dev,
                    dst.q8_data.as<int8_t>() + static_cast<size_t>(row_off) * K,
                    dst.q8_scales.as<float>() + static_cast<size_t>(row_off) * (K / 64),
                    chunk_rows, K, stream_);
            }
        };

        // Fast path: all spans fit inside a single 96 MiB Zero-Copy pinned slot
        if (total_bytes <= PinnedLoadRing::kSlotBytes) {
            int s = ring.acquire();
            size_t off = 0;
            for (const TensorView* tv : tvs) {
                parallel_memcpy(static_cast<uint8_t*>(ring.h_ptr[s]) + off, tv->data, tv->nbytes, 4);
                off += tv->nbytes;
            }
            quantize_chunk(ring.d_ptr[s], 0, total_N);
            if (want_sparse) {
                if (d_col_tmp.bytes < total_bytes) d_col_tmp.allocate(total_bytes);
                launch_transpose_bf16_2d(static_cast<const hip_bfloat16*>(ring.d_ptr[s]),
                                         d_col_tmp.as<hip_bfloat16>(), total_N, K, stream_);
                if (do_q5h) {
                    dst.q5_col_lo.allocate(static_cast<size_t>(K) * (total_N / 2) * sizeof(uint8_t));
                    dst.q5_col_hi.allocate(static_cast<size_t>(K) * (total_N / 32) * sizeof(uint32_t));
                    dst.q5_col_scales.allocate(static_cast<size_t>(K) * (total_N / 64) * sizeof(uint16_t));
                    launch_quantize_bf16_to_q5_col(d_col_tmp.as<hip_bfloat16>(),
                                                   dst.q5_col_lo.as<uint8_t>(),
                                                   dst.q5_col_hi.as<uint32_t>(),
                                                   dst.q5_col_scales.as<uint16_t>(),
                                                   K, total_N, stream_);
                } else {
                    dst.q8_col_data.allocate(static_cast<size_t>(K) * total_N * sizeof(int8_t));
                    dst.q8_col_scales.allocate(static_cast<size_t>(K) * (total_N / 64) * sizeof(uint16_t));
                    launch_quantize_bf16_to_q8_col(d_col_tmp.as<hip_bfloat16>(),
                                                   dst.q8_col_data.as<int8_t>(),
                                                   dst.q8_col_scales.as<uint16_t>(),
                                                   K, total_N, stream_);
                }
            }
            ring.release(s, stream_);
            return;
        }

        // Streaming row-chunk path (e.g. lm_head [131072, 3072]): zero intermediate VRAM staging!
        int global_row = 0;
        for (const TensorView* tv : tvs) {
            int n_rows = static_cast<int>(tv->shape[0]);
            const auto* src = static_cast<const uint8_t*>(tv->data);
            for (int r = 0; r < n_rows; r += max_chunk_rows) {
                int cnt = std::min(max_chunk_rows, n_rows - r);
                int s = ring.acquire();
                parallel_memcpy(ring.h_ptr[s], src + static_cast<size_t>(r) * row_bytes,
                                static_cast<size_t>(cnt) * row_bytes, 4);
                quantize_chunk(ring.d_ptr[s], global_row, cnt);
                ring.release(s, stream_);
                global_row += cnt;
            }
        }
    };

    auto upload_linear = [&](const std::string& name, LinearWeight& dst,
                             bool sensitive = false, bool build_sparse_col = false) {
        upload_linear_spans({&st.get(name)}, dst, sensitive, build_sparse_col);
    };

    auto upload_concat_linear = [&](const std::vector<std::string>& names, LinearWeight& dst, bool sensitive = false) {
        std::vector<const TensorView*> tvs;
        tvs.reserve(names.size());
        for (const auto& n : names) tvs.push_back(&st.get(n));
        upload_linear_spans(tvs, dst, sensitive);
    };

    // 1. Precompute the 14 loop conditioning vectors c(k, t) + launch parallel CPU precompute for
    //    seam_table and all 38 sublayer cond_tables while GPU uploads & quantizes weights!
    const int max_loops = cfg_.n_recurrent_loops;
    const int kmax = cfg_.loop_conditioning_max_loops;
    const int cond_dim = cfg_.loop_conditioning_hidden_size;
    const int H = cfg_.hidden_size;
    const int R = cfg_.loop_adapter_rank;
    const int total_rows = Dory2Config::total_loop_table_rows(max_loops);

    const auto& lc_w0 = st.get("model.loop_conditioner.mlp.0.weight");
    const auto& lc_b0 = st.get("model.loop_conditioner.mlp.0.bias");
    const auto& lc_w2 = st.get("model.loop_conditioner.mlp.2.weight");
    const auto& lc_b2 = st.get("model.loop_conditioner.mlp.2.bias");

    std::vector<std::vector<float>> cond_vecs;
    std::vector<int> row_steps;
    cond_vecs.reserve(total_rows);
    row_steps.reserve(total_rows);

    for (int k = 1; k <= max_loops; ++k) {
        float budget = static_cast<float>(std::min(k, kmax)) / static_cast<float>(kmax);
        for (int t = 0; t <= k; ++t) {
            float progress = (t < k) ? (static_cast<float>(t + 1) / static_cast<float>(k)) : 1.0f;
            auto emb_p = compute_sinusoidal_embedding(progress, cond_dim);
            auto emb_b = compute_sinusoidal_embedding(budget, cond_dim);
            std::vector<float> inp(2 * cond_dim);
            std::copy(emb_p.begin(), emb_p.end(), inp.begin());
            std::copy(emb_b.begin(), emb_b.end(), inp.begin() + cond_dim);

            auto h0 = host_linear_f32(inp, lc_w0, &lc_b0);
            for (float& v : h0) v = v * sigmoid_f32(v); // SiLU
            auto c = host_linear_f32(h0, lc_w2, &lc_b2);
            cond_vecs.push_back(std::move(c));
            row_steps.push_back(t);
        }
    }

    // Precompute seam_host and all cond_tables in parallel on background CPU threads (~20 ms total!)
    std::vector<float> seam_host(static_cast<size_t>(total_rows) * 4 * H, 0.0f);
    std::vector<std::vector<float>> layer_cond_hosts(static_cast<size_t>(cfg_.num_hidden_layers));
    const int n_cond_layers = cfg_.num_hidden_layers - cfg_.n_input_layers;
    const int n_cpu_threads = std::min(8, std::max(1, n_cond_layers));
    std::vector<std::thread> cond_workers;
    cond_workers.reserve(static_cast<size_t>(n_cpu_threads));

    for (int tid = 0; tid < n_cpu_threads; ++tid) {
        cond_workers.emplace_back([&, tid]() {
            if (tid == 0) {
                auto es = host_batch_linear_f32(cond_vecs, st.get("model.loop_seam.entry_gamma.weight"),
                                                &st.get("model.loop_seam.entry_gamma.bias"));
                auto eb = host_batch_linear_f32(cond_vecs, st.get("model.loop_seam.entry_beta.weight"),
                                                &st.get("model.loop_seam.entry_beta.bias"));
                auto xg = host_batch_linear_f32(cond_vecs, st.get("model.loop_seam.exit_gate.weight"),
                                                &st.get("model.loop_seam.exit_gate.bias"));
                auto im = host_batch_linear_f32(cond_vecs, st.get("model.loop_seam.input_mix.weight"),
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
            for (int idx = tid; idx < n_cond_layers; idx += n_cpu_threads) {
                int i = cfg_.n_input_layers + idx;
                std::string lp = "model.layers." + std::to_string(i) + ".loop_conditioning.";
                auto sc = host_batch_linear_f32(cond_vecs, st.get(lp + "gamma_head.weight"), &st.get(lp + "gamma_head.bias"));
                auto sh = host_batch_linear_f32(cond_vecs, st.get(lp + "beta_head.weight"),  &st.get(lp + "beta_head.bias"));
                auto gt = host_batch_linear_f32(cond_vecs, st.get(lp + "gate_head.weight"),  &st.get(lp + "gate_head.bias"));
                auto ag = host_batch_linear_f32(cond_vecs, st.get(lp + "adapter_gate.weight"), &st.get(lp + "adapter_gate.bias"));
                auto& tbl = layer_cond_hosts[i];
                tbl.resize(static_cast<size_t>(total_rows) * stride, 0.0f);
                for (int row = 0; row < total_rows; ++row) {
                    float* dst = tbl.data() + static_cast<size_t>(row) * stride;
                    for (int d = 0; d < H; ++d) {
                        dst[d]         = 1.0f + sc[row][d];
                        dst[H + d]     = sh[row][d];
                        dst[2 * H + d] = 1.0f + gt[row][d];
                    }
                    for (int r = 0; r < R; ++r) {
                        dst[3 * H + r] = ag[row][r];
                    }
                }
            }
        });
    }

    // 2. Upload global weights (overlaps with CPU cond_table precomputation!)
    upload_bf16_tensor_fast("model.embed_tokens.weight", embed_w_);
    upload_bf16_tensor_fast("model.norm_f.weight", norm_f_w_);
    upload_linear("lm_head.weight", lm_head_w_, /*sensitive=*/true);
    upload_bf16_tensor_fast("model.loop_seam.entry_norm.weight", seam_entry_norm_w_);
    upload_linear("model.state_update.proj.weight", state_proj_w_, /*sensitive=*/true);
    upload_bf16_tensor_fast("model.state_update.proj.bias", state_proj_b_);
    upload_bf16_tensor_fast("model.state_update.base_alpha_raw", state_base_alpha_);

    // 3. Load all 52 layer weights
    layers_.clear();
    layers_.resize(static_cast<size_t>(cfg_.num_hidden_layers));
    layer_to_gdp_local_.assign(cfg_.num_hidden_layers, -1);
    layer_to_attn_local_.assign(cfg_.num_hidden_layers, -1);

    int gdp_in = 0, gdp_rec = 0, gdp_out = 0;
    int attn_in = 0, attn_rec = 0, attn_out = 0;

    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& lw = layers_[i];
        lw.type = cfg_.layer_types[i];
        std::string pfx = "model.layers." + std::to_string(i);
        upload_bf16_tensor_fast(pfx + ".norm.weight", lw.norm_w);

        if (lw.type == LayerType::LinearAttention) {
            if (i < cfg_.n_input_layers) layer_to_gdp_local_[i] = gdp_in++;
            else if (i < cfg_.n_input_layers + cfg_.n_recurrent_layers) layer_to_gdp_local_[i] = gdp_rec++;
            else layer_to_gdp_local_[i] = gdp_out++;

            upload_concat_linear({
                pfx + ".mixer.z_proj.weight",
                pfx + ".mixer.v_proj.weight",
                pfx + ".mixer.k_proj.weight",
                pfx + ".mixer.q_proj.weight",
                pfx + ".mixer.b_proj.weight",
                pfx + ".mixer.a_proj.weight",
            }, lw.in_proj_w);
            lw.in_proj_w.allow_w4a4 = (opts_.w4a4_prefill == W4A4PrefillMode::Bulk ||
                                       opts_.w4a4_prefill == W4A4PrefillMode::All);
            upload_bf16_tensor_fast(pfx + ".mixer.conv1d.weight", lw.conv1d_w);
            upload_bf16_tensor_fast(pfx + ".mixer.A_log", lw.A_log);
            upload_bf16_tensor_fast(pfx + ".mixer.dt_bias", lw.dt_bias);
            upload_bf16_tensor_fast(pfx + ".mixer.norm.weight", lw.gdp_norm_w);
            upload_linear(pfx + ".mixer.out_proj.weight", lw.out_proj_w);
            lw.out_proj_w.allow_w4a4 = (opts_.w4a4_prefill == W4A4PrefillMode::All);
        } else if (lw.type == LayerType::FullAttention) {
            if (i < cfg_.n_input_layers) layer_to_attn_local_[i] = attn_in++;
            else if (i < cfg_.n_input_layers + cfg_.n_recurrent_layers) layer_to_attn_local_[i] = attn_rec++;
            else layer_to_attn_local_[i] = attn_out++;

            upload_concat_linear({
                pfx + ".mixer.q_proj.weight",
                pfx + ".mixer.k_proj.weight",
                pfx + ".mixer.v_proj.weight",
            }, lw.qkv_proj_w);
            // Protect Attention Q/K/V in INT8 during Bulk mode.
            lw.qkv_proj_w.allow_w4a4 = (opts_.w4a4_prefill == W4A4PrefillMode::All);
            upload_linear(pfx + ".mixer.o_proj.weight", lw.o_proj_w);
            lw.o_proj_w.allow_w4a4 = (opts_.w4a4_prefill == W4A4PrefillMode::All);
        } else {
            upload_linear(pfx + ".mixer.up_proj.weight", lw.up_proj_w);
            upload_linear(pfx + ".mixer.down_proj.weight", lw.down_proj_w, /*sensitive=*/false, /*build_sparse_col=*/true);
            // Official NVIDIA Dory2.0-4B-NVFP4 allocation:
            //   up_proj sensitive (MXFP8): layers 20, 29, 31, 34, 36, 51 (17/23 are NVFP4)
            //   down_proj sensitive (MXFP8): layers 15, 27 (21/23 are NVFP4)
            auto is_nvfp4_up = [](int idx) {
                return idx != 20 && idx != 29 && idx != 31 && idx != 34 && idx != 36 && idx != 51;
            };
            auto is_nvfp4_down = [](int idx) {
                return idx != 15 && idx != 27;
            };
            if (opts_.w4a4_prefill == W4A4PrefillMode::Nvfp4) {
                lw.up_proj_w.allow_w4a4 = is_nvfp4_up(i);
                lw.down_proj_w.allow_w4a4 = is_nvfp4_down(i);
            } else if (opts_.w4a4_prefill == W4A4PrefillMode::Mlp ||
                       opts_.w4a4_prefill == W4A4PrefillMode::Bulk ||
                       opts_.w4a4_prefill == W4A4PrefillMode::All) {
                lw.up_proj_w.allow_w4a4 = true;
                lw.down_proj_w.allow_w4a4 = true;
            }
        }

        if (i >= cfg_.n_input_layers) {
            lw.has_loop_cond = true;
            std::string lp = pfx + ".loop_conditioning.";
            upload_linear(lp + "down_proj.weight", lw.cond_down_w, /*sensitive=*/true);
            upload_linear(lp + "up_proj.weight", lw.cond_up_w, /*sensitive=*/true);
        }
    }

    // Join background CPU cond_table workers and upload seam_table + cond_tables
    for (auto& w : cond_workers) w.join();
    seam_table_.upload(seam_host.data(), seam_host.size() * sizeof(float), stream_);
    for (int i = cfg_.n_input_layers; i < cfg_.num_hidden_layers; ++i) {
        const auto& tbl = layer_cond_hosts[i];
        layers_[i].cond_table.upload(tbl.data(), tbl.size() * sizeof(float), stream_);
    }

    D2S_HIP_CHECK(hipStreamSynchronize(stream_));
    ring.destroy(); // Free pinned Zero-Copy staging buffers before allocating KV caches
    d_col_tmp = DeviceBuffer{}; // Free temporary 72 MiB column-major transpose staging buffer

    // Pre-build packed W4A4 int4 weights in VRAM on load (~1.3 GiB for bulk) so Prefill skips per-step dequant!
    if (use_q5h_w && opts_.w4a4_prefill != W4A4PrefillMode::Off && opts_.w4a4_cache) {
        auto build_w4_cache = [&](LinearWeight& lw_w, int N, int K) {
            if (!lw_w.allow_w4a4 || !lw_w.is_q5h() || K < 3072 || (K % 256) != 0 || K > 16384) return;
            lw_w.w4_data.allocate(static_cast<size_t>(N) * (K >> 1));
            lw_w.w4_scales.allocate(static_cast<size_t>(K >> 8) * static_cast<size_t>(N) * sizeof(float));
            launch_dequant_q5h_to_i4_row(lw_w.q5h_lo.as<uint8_t>(), lw_w.q5h_hi.as<uint32_t>(),
                                         lw_w.q5h_scales.as<uint16_t>(),
                                         lw_w.w4_data.as<uint8_t>(), lw_w.w4_scales.as<float>(),
                                         N, K, opts_.w4a4_clip, stream_);
        };
        const int in_proj_dim = cfg_.gdp_in_proj_dim();
        const int qkv_dim = (cfg_.num_attention_heads + 2 * cfg_.num_key_value_heads) * cfg_.head_dim;
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            auto& lw = layers_[i];
            if (lw.type == LayerType::LinearAttention) {
                build_w4_cache(lw.in_proj_w, in_proj_dim, H);
                build_w4_cache(lw.out_proj_w, H, H);
            } else if (lw.type == LayerType::FullAttention) {
                build_w4_cache(lw.qkv_proj_w, qkv_dim, H);
                build_w4_cache(lw.o_proj_w, H, H);
            } else {
                build_w4_cache(lw.up_proj_w, cfg_.intermediate_size, H);
                build_w4_cache(lw.down_proj_w, H, cfg_.intermediate_size);
            }
        }
        D2S_HIP_CHECK(hipStreamSynchronize(stream_));
    }

    // Pre-build packed INT8 Prefill weights in VRAM on load (~2.9 GiB) for layers not cached in W4A4!
    // Eliminates ~1.08 TB of redundant Q5H->INT8 dequant per 256K prompt with zero accuracy impact.
    if (use_q5h_w && opts_.enable_int8_prefill && opts_.w8_cache) {
        auto build_w8_cache = [&](LinearWeight& lw_w, int N, int K) {
            if (!lw_w.is_q5h() || lw_w.w4_data.ptr != nullptr) return;
            if (K < 3072 || (K % 128) != 0 || K > 16384) return;
            lw_w.w8_data.allocate(static_cast<size_t>(N) * K * sizeof(int8_t));
            lw_w.w8_scales.allocate(static_cast<size_t>(N) * sizeof(float));
            launch_dequant_q5h_to_i8_row(lw_w.q5h_lo.as<uint8_t>(), lw_w.q5h_hi.as<uint32_t>(),
                                         lw_w.q5h_scales.as<uint16_t>(),
                                         lw_w.w8_data.as<int8_t>(), lw_w.w8_scales.as<float>(),
                                         N, K, stream_);
        };
        const int in_proj_dim = cfg_.gdp_in_proj_dim();
        const int qkv_dim = (cfg_.num_attention_heads + 2 * cfg_.num_key_value_heads) * cfg_.head_dim;
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            auto& lw = layers_[i];
            if (lw.type == LayerType::LinearAttention) {
                build_w8_cache(lw.in_proj_w, in_proj_dim, H);
                build_w8_cache(lw.out_proj_w, H, H);
            } else if (lw.type == LayerType::FullAttention) {
                build_w8_cache(lw.qkv_proj_w, qkv_dim, H);
                build_w8_cache(lw.o_proj_w, H, H);
            } else {
                build_w8_cache(lw.up_proj_w, cfg_.intermediate_size, H);
                build_w8_cache(lw.down_proj_w, H, cfg_.intermediate_size);
            }
            if (lw.has_loop_cond) {
                build_w8_cache(lw.cond_down_w, R, H);
            }
        }
        build_w8_cache(state_proj_w_, H, H);
        D2S_HIP_CHECK(hipStreamSynchronize(stream_));
    }

    allocate_caches_and_scratch();
    last_stateful_layer_ = -1;
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        if (layers_[i].type != LayerType::MLP) last_stateful_layer_ = i;
    }
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));
}

void Dory2ModelHip::run_linear(const hip_bfloat16* x, const LinearWeight& w, hip_bfloat16* y,
                               int M, int N, int K, float alpha, float beta,
                               const hip_bfloat16* bias) {
    if (w.is_q5h()) {
        blas_.gemm_q5h(x, w.q5h_lo.as<uint8_t>(), w.q5h_hi.as<uint32_t>(), w.q5h_scales.as<uint16_t>(),
                       y, M, N, K, alpha, beta, bias, stream_, w.allow_w4a4,
                       w.w4_data.as<uint8_t>(), w.w4_scales.as<float>(),
                       w.w8_data.as<int8_t>(), w.w8_scales.as<float>(),
                       active_draft_matryoshka_);
    } else if (w.is_q8()) {
        blas_.gemm_q8(x, w.q8_data.as<int8_t>(), w.q8_scales.as<float>(),
                      y, M, N, K, alpha, beta, bias, stream_);
    } else {
        blas_.gemm_bf16(x, w.bf16.as<hip_bfloat16>(), y, M, N, K, alpha, beta, bias, stream_);
    }
    if (batch_has_lora_ && w.lora_has_any && lora_num_slots_ > 1 && lora_max_rank_ > 0) {
        launch_multi_lora_bgmv_bf16(x,
                                    w.d_lora_a_ptrs.as<const hip_bfloat16* const>(),
                                    w.d_lora_bt_ptrs.as<const hip_bfloat16* const>(),
                                    d_lora_ranks_.as<int32_t>(),
                                    d_lora_scales_.as<float>(),
                                    d_token_adapter_ids_.as<int32_t>(),
                                    d_lora_mid_.as<float>(),
                                    y, M, N, K, lora_max_rank_, lora_num_slots_, stream_);
    }
}

void Dory2ModelHip::run_linear_to_f32(const hip_bfloat16* x, const LinearWeight& w, float* y_f32,
                                      int M, int N, int K) {
    if (w.is_q5h()) {
        blas_.gemm_q5h_to_f32(x, w.q5h_lo.as<uint8_t>(), w.q5h_hi.as<uint32_t>(), w.q5h_scales.as<uint16_t>(),
                              y_f32, M, N, K, stream_, active_draft_matryoshka_);
    } else if (w.is_q8()) {
        blas_.gemm_q8_to_f32(x, w.q8_data.as<int8_t>(), w.q8_scales.as<float>(),
                             y_f32, M, N, K, stream_);
    } else {
        blas_.gemm_bf16_to_f32(x, w.bf16.as<hip_bfloat16>(), y_f32, M, N, K, stream_);
    }
}

void Dory2ModelHip::allocate_caches_and_scratch() {
    const int max_seqs = opts_.max_seqs;
    const int max_seq_len = opts_.max_seq_len;
    const int max_tok = opts_.max_batch_tokens;
    const int H = cfg_.hidden_size;
    const int R = cfg_.loop_adapter_rank;

    num_gdp_cache_layers_ = cfg_.total_gdp_state_layers(cfg_.n_recurrent_loops);
    num_attn_cache_layers_ = cfg_.total_attention_cache_layers(cfg_.n_recurrent_loops, opts_.kv_mode);

    const size_t conv_bytes = static_cast<size_t>(max_seqs) * cfg_.gdp_conv_dim() * (cfg_.linear_conv_kernel_dim - 1) * sizeof(hip_bfloat16);
    const size_t ssm_bytes = static_cast<size_t>(max_seqs) * cfg_.linear_num_value_heads * cfg_.linear_value_head_dim * cfg_.linear_key_head_dim * sizeof(float);
    gdp_conv_states_.resize(num_gdp_cache_layers_);
    gdp_ssm_states_.resize(num_gdp_cache_layers_);
    for (int i = 0; i < num_gdp_cache_layers_; ++i) {
        gdp_conv_states_[i].allocate(conv_bytes);
        gdp_conv_states_[i].zero(stream_);
        gdp_ssm_states_[i].allocate(ssm_bytes);
        gdp_ssm_states_[i].zero(stream_);
    }

    const size_t kv_dim = static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.head_dim;
    const bool use_q8_kv = (opts_.kv_quant == KvQuantMode::Q8);
    const bool use_q4h_kv = (opts_.kv_quant == KvQuantMode::Q4H);
    const bool use_hnd_kv = use_q8_kv || use_q4h_kv;
    // HND Q8/Q4H KV pads token stride by +64 to break 32 MiB MALL power-of-2 set aliasing at 64K-256K!
    kv_stride_ = use_hnd_kv ? (max_seq_len + 64) : max_seq_len;
    const size_t hd_bytes = use_q4h_kv ? (cfg_.head_dim / 2)
                                       : (use_q8_kv ? cfg_.head_dim : (cfg_.head_dim * sizeof(hip_bfloat16)));
    const size_t kv_bytes = static_cast<size_t>(max_seqs) * kv_stride_ * cfg_.num_key_value_heads * hd_bytes;
    const size_t sc_bytes = static_cast<size_t>(max_seqs) * kv_stride_ * cfg_.num_key_value_heads * sizeof(uint16_t);
    attn_k_caches_.resize(num_attn_cache_layers_);
    attn_v_caches_.resize(num_attn_cache_layers_);
    attn_k_scales_.clear();
    attn_v_scales_.clear();
    if (use_hnd_kv) {
        attn_k_scales_.resize(num_attn_cache_layers_);
        attn_v_scales_.resize(num_attn_cache_layers_);
    }
    attn_k_bboxes_.clear();
    kv_max_blocks_ = (opts_.kv_top_blocks > 0 && use_q4h_kv) ? ((max_seq_len + 31) / 32) : 0;
    if (kv_max_blocks_ > 0) {
        attn_k_bboxes_.resize(num_attn_cache_layers_);
        const size_t bbox_bytes = static_cast<size_t>(max_seqs) * cfg_.num_key_value_heads *
                                  kv_max_blocks_ * 256 * sizeof(uint16_t);
        for (int i = 0; i < num_attn_cache_layers_; ++i) {
            attn_k_bboxes_[i].allocate(bbox_bytes);
        }
        d_sparse_blk_scores_.allocate(static_cast<size_t>(max_seqs) * cfg_.num_key_value_heads *
                                      kv_max_blocks_ * sizeof(float));
        d_sparse_blk_indices_.allocate(static_cast<size_t>(max_seqs) * cfg_.num_key_value_heads *
                                       static_cast<size_t>(2 + opts_.kv_top_blocks + 16) * sizeof(int32_t));
    }
    attn_stashes_.resize(num_attn_cache_layers_);
    for (int i = 0; i < num_attn_cache_layers_; ++i) {
        attn_k_caches_[i].allocate(kv_bytes);
        attn_v_caches_[i].allocate(kv_bytes);
        if (use_hnd_kv) {
            attn_k_scales_[i].allocate(sc_bytes);
            attn_v_scales_[i].allocate(sc_bytes);
        }
    }
    if (opts_.kv_mode == RecurrentKvCacheMode::LastLoop) {
        for (int l = cfg_.n_input_layers; l < cfg_.n_input_layers + cfg_.n_recurrent_layers; ++l) {
            if (cfg_.layer_types[l] == LayerType::FullAttention) {
                int ci = attn_cache_index(l, 0);
                attn_stashes_[ci].allocate(static_cast<size_t>(max_tok) * 2 * kv_dim * sizeof(hip_bfloat16));
            }
        }
    }

    d_token_ids_.allocate(static_cast<size_t>(max_tok) * sizeof(int32_t));
    d_token_seq_ids_.allocate(static_cast<size_t>(max_tok) * sizeof(int32_t));
    d_token_positions_.allocate(static_cast<size_t>(max_tok) * sizeof(int32_t));
    d_seq_starts_.allocate(static_cast<size_t>(max_seqs + 1) * sizeof(int32_t));
    d_state_slots_.allocate(static_cast<size_t>(max_seqs) * sizeof(int32_t));
    d_has_init_state_.allocate(static_cast<size_t>(max_seqs) * sizeof(uint8_t));
    d_loop_counts_.allocate(static_cast<size_t>(max_tok) * sizeof(int32_t));
    d_loop_rows_.allocate(static_cast<size_t>(cfg_.n_recurrent_loops + 1) * max_tok * sizeof(int32_t));
    d_token_adapter_ids_.allocate(static_cast<size_t>(max_tok) * sizeof(int32_t));
    d_token_adapter_ids_.zero(stream_);

    d_hidden_.allocate(static_cast<size_t>(max_tok) * H * sizeof(hip_bfloat16));
    d_input_h_.allocate(static_cast<size_t>(max_tok) * H * sizeof(hip_bfloat16));
    d_state_.allocate(static_cast<size_t>(max_tok) * H * sizeof(hip_bfloat16));
    d_loop_input_.allocate(static_cast<size_t>(max_tok) * H * sizeof(hip_bfloat16));
    d_normed_.allocate(static_cast<size_t>(max_tok) * H * sizeof(hip_bfloat16));
    d_adapter_low_.allocate(static_cast<size_t>(max_tok) * R * sizeof(hip_bfloat16));
    d_mixer_out_.allocate(static_cast<size_t>(max_tok) * H * sizeof(hip_bfloat16));
    d_mlp_inter_.allocate(static_cast<size_t>(max_tok) * cfg_.intermediate_size * sizeof(hip_bfloat16));
    d_sparse_active_k_.allocate(96ULL * cfg_.intermediate_size * sizeof(int32_t));
    d_sparse_active_v_.allocate(96ULL * cfg_.intermediate_size * sizeof(float));
    d_sparse_nnz_.allocate(96ULL * sizeof(int32_t));
    if (opts_.weight_quant == WeightQuantMode::Q5H || opts_.weight_quant == WeightQuantMode::Q5H_HQ) {
        // Pre-allocate Hadamard rotation scratch to max Prefill size so its GPU pointer NEVER reallocates
        // after Decode/Verify HIP Graphs are captured.
        size_t max_k = static_cast<size_t>(std::max(H, cfg_.intermediate_size));
        blas_.reserve_x_rot(static_cast<size_t>(max_tok) * max_k);
    }
    d_gdp_in_proj_.allocate(static_cast<size_t>(max_tok) * cfg_.gdp_in_proj_dim() * sizeof(hip_bfloat16));
    d_gdp_conv_out_.allocate(static_cast<size_t>(max_tok) * cfg_.gdp_conv_dim() * sizeof(hip_bfloat16));
    d_gdp_core_out_.allocate(static_cast<size_t>(max_tok) * cfg_.gdp_value_dim() * sizeof(hip_bfloat16));
    d_gdp_kq_pack_.allocate(static_cast<size_t>(cfg_.linear_num_key_heads) * max_tok *
                            (cfg_.linear_num_householder + 1) * cfg_.linear_key_head_dim * sizeof(float));
    d_gdp_ba_pack_.allocate(static_cast<size_t>(cfg_.linear_num_value_heads) * max_tok * 4 * sizeof(float));
    const int qkv_dim = (cfg_.num_attention_heads + 2 * cfg_.num_key_value_heads) * cfg_.head_dim;
    d_qkv_.allocate(static_cast<size_t>(max_tok) * qkv_dim * sizeof(hip_bfloat16));
    d_splitk_ws_.allocate(16ULL * cfg_.num_attention_heads * 120ULL * (cfg_.head_dim + 2) * sizeof(float));
    const int logits_rows = std::max(max_seqs, kMaxVerifyTokens);
    d_last_hidden_.allocate(static_cast<size_t>(logits_rows) * H * sizeof(hip_bfloat16));
    d_logits_.allocate(static_cast<size_t>(logits_rows) * cfg_.vocab_size * sizeof(float));
    d_argmax_ids_.allocate(static_cast<size_t>(logits_rows) * sizeof(int32_t));
    d_nan_flags_.allocate(static_cast<size_t>(logits_rows) * sizeof(int32_t));
    d_nan_flags_.zero(stream_);
    d_samp_temps_.allocate(static_cast<size_t>(logits_rows) * sizeof(float));
    d_samp_topks_.allocate(static_cast<size_t>(logits_rows) * sizeof(int32_t));
    d_samp_topps_.allocate(static_cast<size_t>(logits_rows) * sizeof(float));
    d_samp_seeds_.allocate(static_cast<size_t>(logits_rows) * sizeof(uint64_t));
    d_rep_offsets_.allocate(static_cast<size_t>(logits_rows + 1) * sizeof(int32_t));
    d_rep_pens_.allocate(static_cast<size_t>(logits_rows) * sizeof(float));
    d_rep_tokens_.allocate(4096ULL * sizeof(int32_t));
    nan_guard_events_ = 0;
    gdp_conv_slot_bytes_ = static_cast<size_t>(cfg_.gdp_conv_dim()) * (cfg_.linear_conv_kernel_dim - 1) * sizeof(hip_bfloat16);
    gdp_ssm_slot_bytes_ = static_cast<size_t>(cfg_.linear_num_value_heads) * cfg_.linear_value_head_dim * cfg_.linear_key_head_dim * sizeof(float);
    spec_buffers_ready_ = false;
}

void Dory2ModelHip::ensure_speculative_buffers() {
    if (spec_buffers_ready_) return;
    const int n_gdp = num_gdp_cache_layers_;
    const int max_loops = cfg_.n_recurrent_loops;

    d_draft_snap_conv_.allocate(static_cast<size_t>(n_gdp) * gdp_conv_slot_bytes_);
    d_draft_snap_ssm_.allocate(static_cast<size_t>(n_gdp) * gdp_ssm_slot_bytes_);
    d_verify_step_conv_.allocate(static_cast<size_t>(n_gdp) * kMaxDraftSteps * gdp_conv_slot_bytes_);
    d_verify_step_ssm_.allocate(static_cast<size_t>(n_gdp) * kMaxDraftSteps * gdp_ssm_slot_bytes_);

    const int n_in = cfg_.n_input_layers;
    const int n_rec = cfg_.n_recurrent_layers;
    const int in_gdp = cfg_.count_layers(LayerType::LinearAttention, 0, n_in);
    const int rec_gdp = cfg_.count_layers(LayerType::LinearAttention, n_in, n_in + n_rec);
    const int out_base = in_gdp + max_loops * rec_gdp;

    k_gdp_layer_counts_.assign(max_loops + 1, 0);
    d_k_gdp_conv_ptrs_.resize(max_loops + 1);
    d_k_gdp_ssm_ptrs_.resize(max_loops + 1);
    d_k_draft_conv_ptrs_.resize(max_loops + 1);
    d_k_draft_ssm_ptrs_.resize(max_loops + 1);
    d_k_verify_conv_ptrs_.resize(max_loops + 1);
    d_k_verify_ssm_ptrs_.resize(max_loops + 1);

    auto* d_snap_c_base = static_cast<uint8_t*>(d_draft_snap_conv_.ptr);
    auto* d_snap_s_base = static_cast<uint8_t*>(d_draft_snap_ssm_.ptr);
    auto* d_ver_c_base = static_cast<uint8_t*>(d_verify_step_conv_.ptr);
    auto* d_ver_s_base = static_cast<uint8_t*>(d_verify_step_ssm_.ptr);

    for (int k = 1; k <= max_loops; ++k) {
        std::vector<void*> hc_gdp, hs_gdp, hc_draft, hs_draft, hc_ver, hs_ver;
        auto add_ci = [&](int ci) {
            hc_gdp.push_back(gdp_conv_states_[ci].ptr);
            hs_gdp.push_back(gdp_ssm_states_[ci].ptr);
            hc_draft.push_back(d_snap_c_base + static_cast<size_t>(ci) * gdp_conv_slot_bytes_);
            hs_draft.push_back(d_snap_s_base + static_cast<size_t>(ci) * gdp_ssm_slot_bytes_);
            hc_ver.push_back(d_ver_c_base + static_cast<size_t>(ci) * kMaxDraftSteps * gdp_conv_slot_bytes_);
            hs_ver.push_back(d_ver_s_base + static_cast<size_t>(ci) * kMaxDraftSteps * gdp_ssm_slot_bytes_);
        };
        for (int i = 0; i < in_gdp; ++i) add_ci(i);
        for (int i = 0; i < k * rec_gdp; ++i) add_ci(in_gdp + i);
        for (int i = out_base; i < n_gdp; ++i) add_ci(i);

        k_gdp_layer_counts_[k] = static_cast<int>(hc_gdp.size());
        size_t ptr_bytes = hc_gdp.size() * sizeof(void*);
        d_k_gdp_conv_ptrs_[k].upload(hc_gdp.data(), ptr_bytes, stream_);
        d_k_gdp_ssm_ptrs_[k].upload(hs_gdp.data(), ptr_bytes, stream_);
        d_k_draft_conv_ptrs_[k].upload(hc_draft.data(), ptr_bytes, stream_);
        d_k_draft_ssm_ptrs_[k].upload(hs_draft.data(), ptr_bytes, stream_);
        d_k_verify_conv_ptrs_[k].upload(hc_ver.data(), ptr_bytes, stream_);
        d_k_verify_ssm_ptrs_[k].upload(hs_ver.data(), ptr_bytes, stream_);
    }
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));
    spec_buffers_ready_ = true;
}

void Dory2ModelHip::snapshot_gdp_for_k(int slot, int k) {
    int cnt = k_gdp_layer_counts_[k];
    launch_memcpy_batch_u4(d_k_draft_conv_ptrs_[k].as<void* const>(), 0,
                           d_k_gdp_conv_ptrs_[k].as<const void* const>(), static_cast<size_t>(slot) * gdp_conv_slot_bytes_,
                           gdp_conv_slot_bytes_, cnt, stream_);
    launch_memcpy_batch_u4(d_k_draft_ssm_ptrs_[k].as<void* const>(), 0,
                           d_k_gdp_ssm_ptrs_[k].as<const void* const>(), static_cast<size_t>(slot) * gdp_ssm_slot_bytes_,
                           gdp_ssm_slot_bytes_, cnt, stream_);
}

void Dory2ModelHip::restore_gdp_for_k(int slot, int k) {
    int cnt = k_gdp_layer_counts_[k];
    launch_memcpy_batch_u4(d_k_gdp_conv_ptrs_[k].as<void* const>(), static_cast<size_t>(slot) * gdp_conv_slot_bytes_,
                           d_k_draft_conv_ptrs_[k].as<const void* const>(), 0,
                           gdp_conv_slot_bytes_, cnt, stream_);
    launch_memcpy_batch_u4(d_k_gdp_ssm_ptrs_[k].as<void* const>(), static_cast<size_t>(slot) * gdp_ssm_slot_bytes_,
                           d_k_draft_ssm_ptrs_[k].as<const void* const>(), 0,
                           gdp_ssm_slot_bytes_, cnt, stream_);
}

void Dory2ModelHip::rollback_gdp_verify_step(int slot, int k, int accepted_step) {
    int cnt = k_gdp_layer_counts_[k];
    launch_memcpy_batch_u4(d_k_gdp_conv_ptrs_[k].as<void* const>(), static_cast<size_t>(slot) * gdp_conv_slot_bytes_,
                           d_k_verify_conv_ptrs_[k].as<const void* const>(), static_cast<size_t>(accepted_step) * gdp_conv_slot_bytes_,
                           gdp_conv_slot_bytes_, cnt, stream_);
    launch_memcpy_batch_u4(d_k_gdp_ssm_ptrs_[k].as<void* const>(), static_cast<size_t>(slot) * gdp_ssm_slot_bytes_,
                           d_k_verify_ssm_ptrs_[k].as<const void* const>(), static_cast<size_t>(accepted_step) * gdp_ssm_slot_bytes_,
                           gdp_ssm_slot_bytes_, cnt, stream_);
}

void Dory2ModelHip::reset_slot(int slot) {
    if (slot < 0 || slot >= opts_.max_seqs) return;
    const size_t conv_slot_bytes = static_cast<size_t>(cfg_.gdp_conv_dim()) * (cfg_.linear_conv_kernel_dim - 1) * sizeof(hip_bfloat16);
    const size_t ssm_slot_bytes = static_cast<size_t>(cfg_.linear_num_value_heads) * cfg_.linear_value_head_dim * cfg_.linear_key_head_dim * sizeof(float);
    for (int i = 0; i < num_gdp_cache_layers_; ++i) {
        D2S_HIP_CHECK(hipMemsetAsync(static_cast<uint8_t*>(gdp_conv_states_[i].ptr) + slot * conv_slot_bytes,
                                     0, conv_slot_bytes, stream_));
        D2S_HIP_CHECK(hipMemsetAsync(static_cast<uint8_t*>(gdp_ssm_states_[i].ptr) + slot * ssm_slot_bytes,
                                     0, ssm_slot_bytes, stream_));
    }
}

void Dory2ModelHip::run_layer(int layer_idx, int loop, int T, int num_seqs, int max_q_len,
                              hip_bfloat16* hidden, const int32_t* d_rows,
                              const int32_t* d_loop_counts,
                              const std::vector<int32_t>* h_seq_starts,
                              const std::vector<int32_t>* h_state_slots,
                              const std::vector<uint8_t>* h_has_init,
                              StepProfile* prof,
                              bool save_verify_steps,
                              bool prenorm_done,
                              const hip_bfloat16* next_norm_w,
                              const float* next_cond_table,
                              hip_bfloat16* next_normed_out) {
    auto time_op = [&](double* accum, auto&& fn) {
        if (!prof) { fn(); return; }
        hipEvent_t e0, e1;
        D2S_HIP_CHECK(hipEventCreate(&e0));
        D2S_HIP_CHECK(hipEventCreate(&e1));
        D2S_HIP_CHECK(hipEventRecord(e0, stream_));
        fn();
        D2S_HIP_CHECK(hipEventRecord(e1, stream_));
        D2S_HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0.0f;
        D2S_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        *accum += static_cast<double>(ms);
        (void)hipEventDestroy(e0);
        (void)hipEventDestroy(e1);
    };

    const auto& lw = layers_[layer_idx];
    const int H = cfg_.hidden_size;
    const int R = cfg_.loop_adapter_rank;
    const int table_stride = 3 * H + R;

    // 1. Pre-norm (+ optional FiLM + Low-rank loop adapter)
    if (lw.has_loop_cond) {
        if (!prenorm_done) {
            time_op(prof ? &prof->embed_norm_ms : nullptr, [&] {
                launch_rmsnorm_film_bf16(hidden, lw.norm_w.as<hip_bfloat16>(),
                                         lw.cond_table.as<float>(), d_rows,
                                         d_normed_.as<hip_bfloat16>(),
                                         T, H, table_stride, cfg_.rms_norm_eps, stream_);
            });
        }
        if (R > 0) {
            time_op(prof ? &prof->linear_gemm_ms : nullptr, [&] {
                if (T == 1 && lw.cond_down_w.is_q8()) {
                    launch_q8_gemv_gated_wave32(d_normed_.as<hip_bfloat16>(),
                                                lw.cond_down_w.q8_data.as<int8_t>(),
                                                lw.cond_down_w.q8_scales.as<float>(),
                                                lw.cond_table.as<float>(),
                                                d_rows, table_stride, 3 * H,
                                                d_adapter_low_.as<hip_bfloat16>(),
                                                R, H, stream_);
                } else {
                    run_linear(d_normed_.as<hip_bfloat16>(), lw.cond_down_w,
                               d_adapter_low_.as<hip_bfloat16>(), T, R, H, 1.0f, 0.0f);
                    launch_adapter_gate_mul_bf16(d_adapter_low_.as<hip_bfloat16>(),
                                                 lw.cond_table.as<float>(), d_rows,
                                                 T, H, R, table_stride, stream_);
                }
                run_linear(d_adapter_low_.as<hip_bfloat16>(), lw.cond_up_w,
                           d_normed_.as<hip_bfloat16>(), T, H, R, 1.0f, 1.0f);
            });
        }
    } else if (!prenorm_done) {
        time_op(prof ? &prof->embed_norm_ms : nullptr, [&] {
            launch_rmsnorm_bf16(hidden, lw.norm_w.as<hip_bfloat16>(),
                                d_normed_.as<hip_bfloat16>(),
                                T, H, cfg_.rms_norm_eps, stream_);
        });
    }

    // 2. Mixer
    if (lw.type == LayerType::LinearAttention) {
        const int in_proj_dim = cfg_.gdp_in_proj_dim();
        const int vdim = cfg_.gdp_value_dim();
        const int conv_dim = cfg_.gdp_conv_dim();
        const int b_off = vdim + conv_dim;
        const int a_off = b_off + cfg_.linear_num_householder * cfg_.linear_num_value_heads;
        const int ci = gdp_cache_index(layer_idx, loop);

        time_op(prof ? &prof->linear_gemm_ms : nullptr, [&] {
            run_linear(d_normed_.as<hip_bfloat16>(), lw.in_proj_w,
                       d_gdp_in_proj_.as<hip_bfloat16>(), T, in_proj_dim, H, 1.0f, 0.0f);
        });
        hip_bfloat16* step_conv_ptr = nullptr;
        float* step_ssm_ptr = nullptr;
        if (save_verify_steps && spec_buffers_ready_) {
            step_conv_ptr = reinterpret_cast<hip_bfloat16*>(
                static_cast<uint8_t*>(d_verify_step_conv_.ptr) +
                static_cast<size_t>(ci) * kMaxDraftSteps * gdp_conv_slot_bytes_);
            step_ssm_ptr = reinterpret_cast<float*>(
                static_cast<uint8_t*>(d_verify_step_ssm_.ptr) +
                static_cast<size_t>(ci) * kMaxDraftSteps * gdp_ssm_slot_bytes_);
        }
        time_op(prof ? &prof->gdp_conv_ms : nullptr, [&] {
            launch_gdp_causal_conv1d_silu(d_gdp_in_proj_.as<hip_bfloat16>(), in_proj_dim, vdim,
                                          lw.conv1d_w.as<hip_bfloat16>(),
                                          gdp_conv_states_[ci].as<hip_bfloat16>(),
                                          d_gdp_conv_out_.as<hip_bfloat16>(),
                                          d_seq_starts_.as<int32_t>(),
                                          d_state_slots_.as<int32_t>(),
                                          d_has_init_state_.as<uint8_t>(),
                                          num_seqs, conv_dim, stream_,
                                          step_conv_ptr, max_q_len);
        });
        time_op(prof ? &prof->gdp_core_ms : nullptr, [&] {
            launch_gdp_wave32_fused(d_gdp_conv_out_.as<hip_bfloat16>(),
                                    d_gdp_in_proj_.as<hip_bfloat16>(), in_proj_dim, b_off, a_off,
                                    lw.A_log.as<hip_bfloat16>(), lw.dt_bias.as<hip_bfloat16>(),
                                    gdp_ssm_states_[ci].as<float>(),
                                    d_gdp_core_out_.as<hip_bfloat16>(),
                                    d_seq_starts_.as<int32_t>(),
                                    d_state_slots_.as<int32_t>(),
                                    d_has_init_state_.as<uint8_t>(),
                                    num_seqs, max_q_len, T,
                                    cfg_.linear_num_value_heads, cfg_.linear_num_key_heads,
                                    cfg_.linear_value_head_dim, cfg_.linear_key_head_dim,
                                    cfg_.linear_num_householder,
                                    d_gdp_kq_pack_.as<float>(),
                                    d_gdp_ba_pack_.as<float>(),
                                    stream_,
                                    step_ssm_ptr);
        });
        const int group_size = vdim / cfg_.linear_num_key_heads; // 384
        time_op(prof ? &prof->gdp_norm_ms : nullptr, [&] {
            launch_gdp_gated_group_rmsnorm(d_gdp_core_out_.as<hip_bfloat16>(),
                                           d_gdp_in_proj_.as<hip_bfloat16>(), in_proj_dim,
                                           lw.gdp_norm_w.as<hip_bfloat16>(),
                                           d_normed_.as<hip_bfloat16>(),
                                           T, vdim, group_size, cfg_.rms_norm_eps, stream_);
        });
        time_op(prof ? &prof->linear_gemm_ms : nullptr, [&] {
            run_linear(d_normed_.as<hip_bfloat16>(), lw.out_proj_w,
                       d_mixer_out_.as<hip_bfloat16>(), T, H, vdim, 1.0f, 0.0f);
        });
    } else if (lw.type == LayerType::FullAttention) {
        const int q_dim = cfg_.num_attention_heads * cfg_.head_dim;
        const int kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
        const int qkv_dim = q_dim + 2 * kv_dim;
        const int ci = attn_cache_index(layer_idx, loop);
        const bool use_q8_kv = (opts_.kv_quant == KvQuantMode::Q8);
        const bool use_q4h_kv = (opts_.kv_quant == KvQuantMode::Q4H);

        time_op(prof ? &prof->linear_gemm_ms : nullptr, [&] {
            run_linear(d_normed_.as<hip_bfloat16>(), lw.qkv_proj_w,
                       d_qkv_.as<hip_bfloat16>(), T, qkv_dim, H, 1.0f, 0.0f);
        });

        hip_bfloat16* stash_ptr = is_loop_shared_attn(layer_idx) ? attn_stashes_[ci].as<hip_bfloat16>() : nullptr;
        time_op(prof ? &prof->attn_kv_ms : nullptr, [&] {
            if (use_q4h_kv) {
                launch_kv_cache_write_q4h(d_qkv_.as<hip_bfloat16>(), qkv_dim, q_dim, kv_dim,
                                          attn_k_caches_[ci].as<uint8_t>(),
                                          attn_v_caches_[ci].as<uint8_t>(),
                                          attn_k_scales_[ci].as<uint16_t>(),
                                          attn_v_scales_[ci].as<uint16_t>(),
                                          stash_ptr,
                                          d_token_seq_ids_.as<int32_t>(),
                                          d_token_positions_.as<int32_t>(),
                                          d_state_slots_.as<int32_t>(),
                                          d_loop_counts,
                                          T, kv_stride_,
                                          cfg_.num_key_value_heads, cfg_.head_dim,
                                          loop, stream_);
                if (kv_max_blocks_ > 0) {
                    const int32_t* lc_for_bbox = (opts_.kv_mode == RecurrentKvCacheMode::LastLoop &&
                                                  is_loop_shared_attn(layer_idx))
                                                     ? d_loop_counts : nullptr;
                    launch_kv_bbox_update_q4h(attn_k_caches_[ci].as<uint8_t>(),
                                              attn_k_scales_[ci].as<uint16_t>(),
                                              attn_k_bboxes_[ci].as<uint16_t>(),
                                              d_token_positions_.as<int32_t>(),
                                              d_seq_starts_.as<int32_t>(),
                                              d_state_slots_.as<int32_t>(),
                                              lc_for_bbox,
                                              num_seqs, max_q_len,
                                              kv_stride_, kv_max_blocks_,
                                              cfg_.num_key_value_heads, loop, stream_);
                }
            } else if (use_q8_kv) {
                launch_kv_cache_write_q8(d_qkv_.as<hip_bfloat16>(), qkv_dim, q_dim, kv_dim,
                                         attn_k_caches_[ci].as<int8_t>(),
                                         attn_v_caches_[ci].as<int8_t>(),
                                         attn_k_scales_[ci].as<uint16_t>(),
                                         attn_v_scales_[ci].as<uint16_t>(),
                                         stash_ptr,
                                         d_token_seq_ids_.as<int32_t>(),
                                         d_token_positions_.as<int32_t>(),
                                         d_state_slots_.as<int32_t>(),
                                         d_loop_counts,
                                         T, kv_stride_,
                                         cfg_.num_key_value_heads, cfg_.head_dim,
                                         loop, stream_);
            } else {
                launch_kv_cache_write_bf16(d_qkv_.as<hip_bfloat16>(), qkv_dim, q_dim, kv_dim,
                                           attn_k_caches_[ci].as<hip_bfloat16>(),
                                           attn_v_caches_[ci].as<hip_bfloat16>(),
                                           stash_ptr,
                                           d_token_seq_ids_.as<int32_t>(),
                                           d_token_positions_.as<int32_t>(),
                                           d_state_slots_.as<int32_t>(),
                                           d_loop_counts,
                                           T, opts_.max_seq_len,
                                           cfg_.num_key_value_heads, cfg_.head_dim,
                                           loop, stream_);
            }
        });
        time_op(prof ? &prof->attn_core_ms : nullptr, [&] {
            if (use_q4h_kv) {
                if (kv_max_blocks_ > 0 && opts_.kv_top_blocks > 0 &&
                    max_q_len == 1 && active_draft_kv_window_ == 0 &&
                    T <= opts_.max_seqs) {
                    launch_nope_gqa_attention_q4h_sparse(
                        d_qkv_.as<hip_bfloat16>(), qkv_dim,
                        attn_k_caches_[ci].as<uint8_t>(),
                        attn_v_caches_[ci].as<uint8_t>(),
                        attn_k_scales_[ci].as<uint16_t>(),
                        attn_v_scales_[ci].as<uint16_t>(),
                        attn_k_bboxes_[ci].as<uint16_t>(),
                        d_sparse_blk_scores_.as<float>(),
                        d_sparse_blk_indices_.as<int32_t>(),
                        opts_.kv_top_blocks, kv_max_blocks_,
                        d_normed_.as<hip_bfloat16>(),
                        d_splitk_ws_.as<float>(), 120,
                        d_token_seq_ids_.as<int32_t>(),
                        d_token_positions_.as<int32_t>(),
                        d_state_slots_.as<int32_t>(),
                        T, kv_stride_,
                        cfg_.num_attention_heads, cfg_.num_key_value_heads,
                        stream_);
                } else {
                    launch_nope_gqa_attention_q4h(d_qkv_.as<hip_bfloat16>(), qkv_dim,
                                                  attn_k_caches_[ci].as<uint8_t>(),
                                                  attn_v_caches_[ci].as<uint8_t>(),
                                                  attn_k_scales_[ci].as<uint16_t>(),
                                                  attn_v_scales_[ci].as<uint16_t>(),
                                                  d_normed_.as<hip_bfloat16>(),
                                                  d_splitk_ws_.as<float>(), 120,
                                                  d_token_seq_ids_.as<int32_t>(),
                                                  d_token_positions_.as<int32_t>(),
                                                  d_seq_starts_.as<int32_t>(),
                                                  d_state_slots_.as<int32_t>(),
                                                  num_seqs, max_q_len,
                                                  T, kv_stride_,
                                                  cfg_.num_attention_heads, cfg_.num_key_value_heads,
                                                  cfg_.head_dim, stream_, active_draft_kv_window_);
                }
            } else if (use_q8_kv) {
                launch_nope_gqa_attention_q8(d_qkv_.as<hip_bfloat16>(), qkv_dim,
                                             attn_k_caches_[ci].as<int8_t>(),
                                             attn_v_caches_[ci].as<int8_t>(),
                                             attn_k_scales_[ci].as<uint16_t>(),
                                             attn_v_scales_[ci].as<uint16_t>(),
                                             d_normed_.as<hip_bfloat16>(),
                                             d_splitk_ws_.as<float>(), 120,
                                             d_token_seq_ids_.as<int32_t>(),
                                             d_token_positions_.as<int32_t>(),
                                             d_seq_starts_.as<int32_t>(),
                                             d_state_slots_.as<int32_t>(),
                                             num_seqs, max_q_len,
                                             T, kv_stride_,
                                             cfg_.num_attention_heads, cfg_.num_key_value_heads,
                                             cfg_.head_dim, stream_, active_draft_kv_window_);
            } else {
                launch_nope_gqa_attention_bf16(d_qkv_.as<hip_bfloat16>(), qkv_dim,
                                               attn_k_caches_[ci].as<hip_bfloat16>(),
                                               attn_v_caches_[ci].as<hip_bfloat16>(),
                                               d_normed_.as<hip_bfloat16>(),
                                               d_splitk_ws_.as<float>(), 120,
                                               d_token_seq_ids_.as<int32_t>(),
                                               d_token_positions_.as<int32_t>(),
                                               d_seq_starts_.as<int32_t>(),
                                               d_state_slots_.as<int32_t>(),
                                               num_seqs, max_q_len,
                                               T, opts_.max_seq_len,
                                               cfg_.num_attention_heads, cfg_.num_key_value_heads,
                                               cfg_.head_dim, stream_);
            }
        });
        time_op(prof ? &prof->linear_gemm_ms : nullptr, [&] {
            run_linear(d_normed_.as<hip_bfloat16>(), lw.o_proj_w,
                       d_mixer_out_.as<hip_bfloat16>(), T, H, q_dim, 1.0f, 0.0f);
        });
    } else {
        // ReLU^2 MLP: sparse column-major down_proj for T <= 32 (skips 86-91% exact zeros!)
        const int inter = cfg_.intermediate_size;
        const bool use_w4_down = (lw.down_proj_w.allow_w4a4 &&
                                  opts_.w4a4_prefill != W4A4PrefillMode::Off &&
                                  opts_.w4a4_min_m > 0 && T >= opts_.w4a4_min_m);
        const bool use_sparse_down = (T <= 96 && lw.down_proj_w.has_sparse_col() && !use_w4_down);
        time_op(prof ? &prof->linear_gemm_ms : nullptr, [&] {
            run_linear(d_normed_.as<hip_bfloat16>(), lw.up_proj_w,
                       d_mlp_inter_.as<hip_bfloat16>(), T, inter, H, 1.0f, 0.0f);
            if (use_sparse_down) {
                const bool need_lora_down = (batch_has_lora_ && lw.down_proj_w.lora_has_any &&
                                             lora_num_slots_ > 1 && lora_max_rank_ > 0);
                launch_relu2_compact_bf16(d_mlp_inter_.as<hip_bfloat16>(),
                                          d_sparse_active_k_.as<int32_t>(),
                                          d_sparse_active_v_.as<float>(),
                                          d_sparse_nnz_.as<int32_t>(),
                                          T, inter, need_lora_down, stream_);
                if (lw.down_proj_w.q5_col_lo.ptr != nullptr) {
                    launch_gemv_mlp_down_sparse_q5_col(
                        d_sparse_active_k_.as<int32_t>(), d_sparse_active_v_.as<float>(),
                        d_sparse_nnz_.as<int32_t>(),
                        lw.down_proj_w.q5_col_lo.as<uint8_t>(),
                        lw.down_proj_w.q5_col_hi.as<uint32_t>(),
                        lw.down_proj_w.q5_col_scales.as<uint16_t>(),
                        d_mixer_out_.as<hip_bfloat16>(), T, H, inter, stream_);
                } else if (lw.down_proj_w.q8_col_data.ptr != nullptr) {
                    launch_gemv_mlp_down_sparse_q8_col(
                        d_sparse_active_k_.as<int32_t>(), d_sparse_active_v_.as<float>(),
                        d_sparse_nnz_.as<int32_t>(),
                        lw.down_proj_w.q8_col_data.as<int8_t>(),
                        lw.down_proj_w.q8_col_scales.as<uint16_t>(),
                        d_mixer_out_.as<hip_bfloat16>(), T, H, inter, stream_);
                } else {
                    launch_gemv_mlp_down_sparse_bf16_col(
                        d_sparse_active_k_.as<int32_t>(), d_sparse_active_v_.as<float>(),
                        d_sparse_nnz_.as<int32_t>(),
                        lw.down_proj_w.bf16_col.as<hip_bfloat16>(),
                        d_mixer_out_.as<hip_bfloat16>(), T, H, inter, stream_);
                }
                if (need_lora_down) {
                    launch_multi_lora_bgmv_bf16(d_mlp_inter_.as<hip_bfloat16>(),
                                                lw.down_proj_w.d_lora_a_ptrs.as<const hip_bfloat16* const>(),
                                                lw.down_proj_w.d_lora_bt_ptrs.as<const hip_bfloat16* const>(),
                                                d_lora_ranks_.as<int32_t>(),
                                                d_lora_scales_.as<float>(),
                                                d_token_adapter_ids_.as<int32_t>(),
                                                d_lora_mid_.as<float>(),
                                                d_mixer_out_.as<hip_bfloat16>(),
                                                T, H, inter, lora_max_rank_, lora_num_slots_, stream_);
                }
            } else {
                launch_relu2_inplace_bf16(d_mlp_inter_.as<hip_bfloat16>(), static_cast<size_t>(T) * inter, stream_);
                run_linear(d_mlp_inter_.as<hip_bfloat16>(), lw.down_proj_w,
                           d_mixer_out_.as<hip_bfloat16>(), T, H, inter, 1.0f, 0.0f);
            }
        });
    }

    // 3. Residual add (+ optional branch gate), fused with next layer RMSNorm when provided
    time_op(prof ? &prof->embed_norm_ms : nullptr, [&] {
        if (next_norm_w != nullptr) {
            launch_residual_add_rmsnorm_bf16(hidden, d_mixer_out_.as<hip_bfloat16>(),
                                             lw.has_loop_cond ? lw.cond_table.as<float>() : nullptr,
                                             next_norm_w, next_cond_table, d_rows,
                                             next_normed_out ? next_normed_out : d_normed_.as<hip_bfloat16>(),
                                             T, H, table_stride, cfg_.rms_norm_eps, stream_);
        } else {
            launch_residual_add_bf16(hidden, d_mixer_out_.as<hip_bfloat16>(),
                                     lw.has_loop_cond ? lw.cond_table.as<float>() : nullptr,
                                     d_rows, T, H, table_stride, stream_);
        }
    });
}

void Dory2ModelHip::check_nan_flags(const std::vector<int32_t>& h_nan_flags, const char* context) {
    for (size_t i = 0; i < h_nan_flags.size(); ++i) {
        if (h_nan_flags[i] != 0) {
            ++nan_guard_events_;
            std::cerr << "[d2s][NaN-Guard] WARNING: non-finite logits detected and sanitized in "
                      << context << " (seq=" << i << ", total_events=" << nan_guard_events_ << ")\n";
        }
    }
}

void Dory2ModelHip::run_graph_body(int T, int num_seqs, int max_q_len, int max_K, bool save_verify_steps,
                                   const std::array<int, 4>* active_per_loop) {
    const int H = cfg_.hidden_size;
    const size_t hidden_bytes = static_cast<size_t>(T) * H * sizeof(hip_bfloat16);

    launch_embed_lookup_bf16(embed_w_.as<hip_bfloat16>(), d_token_ids_.as<int32_t>(),
                             d_hidden_.as<hip_bfloat16>(), T, H, stream_);
    for (int i = 0; i < cfg_.n_input_layers; ++i) {
        const bool has_next = (i + 1 < cfg_.n_input_layers);
        run_layer(i, 0, T, num_seqs, max_q_len, d_hidden_.as<hip_bfloat16>(), nullptr, nullptr,
                  nullptr, nullptr, nullptr, nullptr, save_verify_steps,
                  /*prenorm_done=*/(i > 0),
                  has_next ? layers_[i + 1].norm_w.as<hip_bfloat16>() : nullptr,
                  nullptr, d_normed_.as<hip_bfloat16>());
    }

    D2S_HIP_CHECK(hipMemcpyAsync(d_input_h_.ptr, d_hidden_.ptr, hidden_bytes, hipMemcpyDeviceToDevice, stream_));
    D2S_HIP_CHECK(hipMemcpyAsync(d_state_.ptr, d_hidden_.ptr, hidden_bytes, hipMemcpyDeviceToDevice, stream_));

    const int rec_begin = cfg_.n_input_layers;
    const int rec_end = rec_begin + cfg_.n_recurrent_layers;
    for (int loop = 0; loop < max_K; ++loop) {
        const int T_l = (active_per_loop != nullptr) ? (*active_per_loop)[loop] : T;
        const int ns_l = (active_per_loop != nullptr) ? (*active_per_loop)[loop] : num_seqs;
        if (T_l <= 0) break;
        const int32_t* d_rows = d_loop_rows_.as<int32_t>() + static_cast<size_t>(loop) * T;
        launch_loop_entry_seam_bf16(d_state_.as<hip_bfloat16>(),
                                    d_input_h_.as<hip_bfloat16>(),
                                    seam_entry_norm_w_.as<hip_bfloat16>(),
                                    seam_table_.as<float>(),
                                    d_rows,
                                    d_loop_input_.as<hip_bfloat16>(),
                                    d_hidden_.as<hip_bfloat16>(),
                                    T_l, H, cfg_.rms_norm_eps, loop, stream_);
        for (int i = rec_begin; i < rec_end; ++i) {
            const bool has_next = (i + 1 < rec_end);
            run_layer(i, loop, T_l, ns_l, max_q_len, d_hidden_.as<hip_bfloat16>(),
                      d_rows, d_loop_counts_.as<int32_t>(),
                      nullptr, nullptr, nullptr, nullptr, save_verify_steps,
                      /*prenorm_done=*/(i > rec_begin),
                      has_next ? layers_[i + 1].norm_w.as<hip_bfloat16>() : nullptr,
                      has_next ? layers_[i + 1].cond_table.as<float>() : nullptr,
                      d_normed_.as<hip_bfloat16>());
        }
        run_linear(d_loop_input_.as<hip_bfloat16>(),
                   state_proj_w_,
                   d_mixer_out_.as<hip_bfloat16>(),
                   T_l, H, H, 1.0f, 0.0f,
                   state_proj_b_.as<hip_bfloat16>());
        launch_state_update_exit_bf16(d_state_.as<hip_bfloat16>(),
                                      d_hidden_.as<hip_bfloat16>(),
                                      d_mixer_out_.as<hip_bfloat16>(),
                                      state_base_alpha_.as<hip_bfloat16>(),
                                      seam_table_.as<float>(),
                                      d_rows,
                                      d_loop_counts_.as<int32_t>(),
                                      T_l, H, loop, stream_);
    }

    const int32_t* d_out_rows = d_loop_rows_.as<int32_t>() + static_cast<size_t>(max_K) * T;
    for (int i = rec_end; i < cfg_.num_hidden_layers; ++i) {
        const bool has_next = (i + 1 < cfg_.num_hidden_layers);
        run_layer(i, 0, T, num_seqs, max_q_len, d_state_.as<hip_bfloat16>(), d_out_rows, nullptr,
                  nullptr, nullptr, nullptr, nullptr, save_verify_steps,
                  /*prenorm_done=*/(i > rec_end),
                  has_next ? layers_[i + 1].norm_w.as<hip_bfloat16>() : norm_f_w_.as<hip_bfloat16>(),
                  has_next ? layers_[i + 1].cond_table.as<float>() : nullptr,
                  has_next ? d_normed_.as<hip_bfloat16>() : d_hidden_.as<hip_bfloat16>());
    }

    // Both pure decode (T == num_seqs) and speculative verify (T == M) evaluate lm_head on all T rows!
    run_linear_to_f32(d_hidden_.as<hip_bfloat16>(),
                      lm_head_w_,
                      d_logits_.as<float>(),
                      T, cfg_.vocab_size, H);
    launch_argmax_f32(d_logits_.as<float>(), d_argmax_ids_.as<int32_t>(),
                      T, cfg_.vocab_size, stream_, d_nan_flags_.as<int32_t>());
}

void Dory2ModelHip::run_decode_batch_to_logits(const std::vector<BatchSeqInput>& batch) {
    const int num_seqs = static_cast<int>(batch.size());
    if (num_seqs > opts_.max_seqs) throw std::runtime_error("Dory2ModelHip::decode: batch exceeds max_seqs");

    // Descending-K Active Row Compaction:
    // Sort sequences by descending num_loops so loop l runs ONLY on prefix [0..active_per_loop[l]-1]!
    last_decode_perm_.resize(num_seqs);
    for (int s = 0; s < num_seqs; ++s) last_decode_perm_[s] = s;
    if (num_seqs > 1) {
        std::stable_sort(last_decode_perm_.begin(), last_decode_perm_.end(), [&](int a, int b) {
            int ka = std::clamp(batch[a].num_loops, 1, cfg_.n_recurrent_loops);
            int kb = std::clamp(batch[b].num_loops, 1, cfg_.n_recurrent_loops);
            return ka > kb;
        });
    }

    int max_K = 1;
    std::array<int, 4> active_per_loop{0, 0, 0, 0};
    std::vector<int32_t> h_token_ids(num_seqs);
    std::vector<int32_t> h_token_seq_ids(num_seqs);
    std::vector<int32_t> h_token_positions(num_seqs);
    std::vector<int32_t> h_seq_starts(num_seqs + 1);
    std::vector<int32_t> h_state_slots(num_seqs);
    std::vector<uint8_t> h_has_init(num_seqs);
    std::vector<int32_t> h_loop_counts(num_seqs);
    std::vector<int32_t> h_adapter_ids(num_seqs, 0);
    bool any_lora = false;

    for (int s = 0; s < num_seqs; ++s) {
        const auto& seq = batch[last_decode_perm_[s]];
        if (seq.slot < 0 || seq.slot >= opts_.max_seqs) throw std::runtime_error("invalid slot");
        if (seq.start_pos >= opts_.max_seq_len) throw std::runtime_error("position exceeds max_seq_len");
        int k = std::clamp(seq.num_loops, 1, cfg_.n_recurrent_loops);
        max_K = std::max(max_K, k);
        for (int l = 0; l < k && l < 4; ++l) ++active_per_loop[l];
        h_token_ids[s] = seq.tokens[0];
        h_token_seq_ids[s] = s;
        h_token_positions[s] = seq.start_pos;
        h_seq_starts[s] = s;
        h_state_slots[s] = seq.slot;
        h_has_init[s] = (seq.start_pos > 0) ? 1 : 0;
        h_loop_counts[s] = k;
        int aid = (seq.adapter_id > 0 && seq.adapter_id < lora_num_slots_) ? seq.adapter_id : 0;
        h_adapter_ids[s] = aid;
        if (aid > 0) any_lora = true;
    }
    h_seq_starts[num_seqs] = num_seqs;
    batch_has_lora_ = any_lora;

    std::vector<int32_t> h_loop_rows(static_cast<size_t>(max_K + 1) * num_seqs, 0);
    for (int loop = 0; loop < max_K; ++loop) {
        int32_t* dst = h_loop_rows.data() + static_cast<size_t>(loop) * num_seqs;
        for (int s = 0; s < num_seqs; ++s) {
            int k = h_loop_counts[s];
            dst[s] = Dory2Config::loop_table_row(k, std::min(loop, k - 1));
        }
    }
    {
        int32_t* dst = h_loop_rows.data() + static_cast<size_t>(max_K) * num_seqs;
        for (int s = 0; s < num_seqs; ++s) {
            int k = h_loop_counts[s];
            dst[s] = Dory2Config::loop_table_row(k, k);
        }
    }

    d_token_ids_.upload(h_token_ids.data(), num_seqs * sizeof(int32_t), stream_);
    d_token_seq_ids_.upload(h_token_seq_ids.data(), num_seqs * sizeof(int32_t), stream_);
    d_token_positions_.upload(h_token_positions.data(), num_seqs * sizeof(int32_t), stream_);
    d_seq_starts_.upload(h_seq_starts.data(), (num_seqs + 1) * sizeof(int32_t), stream_);
    d_state_slots_.upload(h_state_slots.data(), num_seqs * sizeof(int32_t), stream_);
    d_has_init_state_.upload(h_has_init.data(), num_seqs * sizeof(uint8_t), stream_);
    d_loop_counts_.upload(h_loop_counts.data(), num_seqs * sizeof(int32_t), stream_);
    d_loop_rows_.upload(h_loop_rows.data(), h_loop_rows.size() * sizeof(int32_t), stream_);
    if (any_lora) {
        d_token_adapter_ids_.upload(h_adapter_ids.data(), num_seqs * sizeof(int32_t), stream_);
    }

    const std::array<int, 4>* apl = (num_seqs > 1 && active_per_loop[max_K - 1] < num_seqs)
                                    ? &active_per_loop : nullptr;
    if (!opts_.enable_hip_graph) {
        run_graph_body(num_seqs, num_seqs, 1, max_K, false, apl);
    } else {
        // 2-stage HIP Graph capture keyed by (any_lora, draft_flags, max_K, active_per_loop[0..3])
        uint64_t gkey = (any_lora ? (1ULL << 60) : 0ULL) |
                        (active_draft_kv_window_ > 0 ? (1ULL << 59) : 0ULL) |
                        (active_draft_matryoshka_ ? (1ULL << 58) : 0ULL) |
                        (static_cast<uint64_t>(max_K) << 52) |
                        (static_cast<uint64_t>(num_seqs & 0x3FF) << 40) |
                        (static_cast<uint64_t>(active_per_loop[0] & 0x3FF) << 30) |
                        (static_cast<uint64_t>(active_per_loop[1] & 0x3FF) << 20) |
                        (static_cast<uint64_t>(active_per_loop[2] & 0x3FF) << 10) |
                        static_cast<uint64_t>(active_per_loop[3] & 0x3FF);
        auto& entry = decode_graphs_[gkey];
        if (entry.stage == 0) {
            run_graph_body(num_seqs, num_seqs, 1, max_K, false, apl);
            entry.stage = 1;
        } else if (entry.stage == 1) {
            D2S_HIP_CHECK(hipStreamSynchronize(stream_));
            D2S_HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeRelaxed));
            run_graph_body(num_seqs, num_seqs, 1, max_K, false, apl);
            D2S_HIP_CHECK(hipStreamEndCapture(stream_, &entry.graph));
            D2S_HIP_CHECK(hipGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0));
            D2S_HIP_CHECK(hipGraphLaunch(entry.exec, stream_));
            entry.stage = 2;
        } else {
            D2S_HIP_CHECK(hipGraphLaunch(entry.exec, stream_));
        }
    }
}

std::vector<int32_t> Dory2ModelHip::forward_greedy(const std::vector<BatchSeqInput>& batch) {
    if (batch.empty()) throw std::runtime_error("Dory2ModelHip::forward_greedy: empty batch");
    const int num_seqs = static_cast<int>(batch.size());
    bool is_pure_decode = true;
    for (const auto& seq : batch) {
        if (seq.tokens.size() != 1) { is_pure_decode = false; break; }
    }
    if (!is_pure_decode) {
        auto out = forward(batch, false, false, true);
        return out.greedy_tokens;
    }

    run_decode_batch_to_logits(batch);

    std::vector<int32_t> raw_ids(num_seqs);
    std::vector<int32_t> h_nan(num_seqs, 0);
    d_argmax_ids_.download(raw_ids.data(), num_seqs * sizeof(int32_t), stream_);
    d_nan_flags_.download(h_nan.data(), num_seqs * sizeof(int32_t), stream_);
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));
    check_nan_flags(h_nan, "forward_greedy");
    std::vector<int32_t> out_ids(num_seqs);
    for (int i = 0; i < num_seqs; ++i) out_ids[last_decode_perm_[i]] = raw_ids[i];
    return out_ids;
}

std::vector<int32_t> Dory2ModelHip::sample_from_last_logits(
    const std::vector<SamplingParams>& params,
    const std::vector<std::vector<int32_t>>& recent_histories) {
    const int B = static_cast<int>(params.size());
    if (B <= 0) return {};

    bool need_rep = false;
    bool need_stoch = false;
    for (int i = 0; i < B; ++i) {
        if (params[i].repetition_penalty != 1.0f && params[i].repetition_penalty > 0.0f &&
            i < static_cast<int>(recent_histories.size()) && !recent_histories[i].empty()) {
            need_rep = true;
        }
        if (params[i].temperature > 0.0f && params[i].top_k != 1) {
            need_stoch = true;
        }
    }

    if (!need_rep && !need_stoch) {
        std::vector<int32_t> out_ids(B);
        std::vector<int32_t> h_nan(B, 0);
        d_argmax_ids_.download(out_ids.data(), B * sizeof(int32_t), stream_);
        d_nan_flags_.download(h_nan.data(), B * sizeof(int32_t), stream_);
        D2S_HIP_CHECK(hipStreamSynchronize(stream_));
        check_nan_flags(h_nan, "sample_from_last_logits(greedy)");
        return out_ids;
    }

    if (need_rep) {
        std::vector<int32_t> h_rep_toks;
        std::vector<int32_t> h_rep_offs(B + 1, 0);
        std::vector<float> h_pens(B, 1.0f);
        for (int b = 0; b < B; ++b) {
            h_rep_offs[b] = static_cast<int32_t>(h_rep_toks.size());
            h_pens[b] = params[b].repetition_penalty;
            if (h_pens[b] != 1.0f && h_pens[b] > 0.0f && b < static_cast<int>(recent_histories.size())) {
                std::unordered_set<int32_t> seen;
                const auto& hist = recent_histories[b];
                size_t start = (hist.size() > 256) ? (hist.size() - 256) : 0;
                for (size_t j = start; j < hist.size(); ++j) {
                    if (seen.insert(hist[j]).second) h_rep_toks.push_back(hist[j]);
                }
            }
        }
        h_rep_offs[B] = static_cast<int32_t>(h_rep_toks.size());
        if (!h_rep_toks.empty()) {
            d_rep_tokens_.upload(h_rep_toks.data(), h_rep_toks.size() * sizeof(int32_t), stream_);
            d_rep_offsets_.upload(h_rep_offs.data(), (B + 1) * sizeof(int32_t), stream_);
            d_rep_pens_.upload(h_pens.data(), B * sizeof(float), stream_);
            launch_apply_repetition_penalty_f32(d_logits_.as<float>(),
                                                d_rep_tokens_.as<int32_t>(),
                                                d_rep_offsets_.as<int32_t>(),
                                                d_rep_pens_.as<float>(),
                                                B, cfg_.vocab_size, stream_);
        }
    }

    std::vector<float> h_temps(B), h_topps(B);
    std::vector<int32_t> h_topks(B);
    std::vector<uint64_t> h_seeds(B);
    for (int b = 0; b < B; ++b) {
        h_temps[b] = params[b].temperature;
        h_topks[b] = params[b].top_k;
        h_topps[b] = params[b].top_p;
        h_seeds[b] = params[b].seed;
    }
    d_samp_temps_.upload(h_temps.data(), B * sizeof(float), stream_);
    d_samp_topks_.upload(h_topks.data(), B * sizeof(int32_t), stream_);
    d_samp_topps_.upload(h_topps.data(), B * sizeof(float), stream_);
    d_samp_seeds_.upload(h_seeds.data(), B * sizeof(uint64_t), stream_);

    launch_sample_logits_f32(d_logits_.as<float>(),
                             d_argmax_ids_.as<int32_t>(),
                             d_nan_flags_.as<int32_t>(),
                             d_samp_temps_.as<float>(),
                             d_samp_topks_.as<int32_t>(),
                             d_samp_topps_.as<float>(),
                             d_samp_seeds_.as<uint64_t>(),
                             B, cfg_.vocab_size, stream_);

    std::vector<int32_t> out_ids(B);
    std::vector<int32_t> h_nan(B, 0);
    d_argmax_ids_.download(out_ids.data(), B * sizeof(int32_t), stream_);
    d_nan_flags_.download(h_nan.data(), B * sizeof(int32_t), stream_);
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));
    check_nan_flags(h_nan, "sample_from_last_logits");
    return out_ids;
}

std::vector<int32_t> Dory2ModelHip::forward_sample(
    const std::vector<BatchSeqInput>& batch,
    const std::vector<SamplingParams>& params,
    const std::vector<std::vector<int32_t>>& recent_histories) {
    if (batch.empty()) throw std::runtime_error("Dory2ModelHip::forward_sample: empty batch");
    if (params.size() != batch.size()) {
        throw std::runtime_error("Dory2ModelHip::forward_sample: params.size() != batch.size()");
    }
    bool is_pure_decode = true;
    for (const auto& seq : batch) {
        if (seq.tokens.size() != 1) { is_pure_decode = false; break; }
    }
    if (is_pure_decode) {
        run_decode_batch_to_logits(batch);
        const int B = static_cast<int>(batch.size());
        std::vector<SamplingParams> p_sorted(B);
        std::vector<std::vector<int32_t>> h_sorted;
        const bool has_hist = !recent_histories.empty();
        if (has_hist) h_sorted.resize(B);
        for (int i = 0; i < B; ++i) {
            int orig = last_decode_perm_[i];
            p_sorted[i] = params[orig];
            if (has_hist && orig < static_cast<int>(recent_histories.size())) {
                h_sorted[i] = recent_histories[orig];
            }
        }
        auto raw_ids = sample_from_last_logits(p_sorted, h_sorted);
        std::vector<int32_t> out_ids(B);
        for (int i = 0; i < B; ++i) out_ids[last_decode_perm_[i]] = raw_ids[i];
        return out_ids;
    } else {
        (void)forward(batch, false, false, true);
        return sample_from_last_logits(params, recent_histories);
    }
}

std::vector<int32_t> Dory2ModelHip::forward_verify_greedy(int slot, int start_pos, int target_K,
                                                          const std::vector<int32_t>& tokens,
                                                          bool save_verify_steps) {
    const int M = static_cast<int>(tokens.size());
    if (M <= 0 || M > kMaxVerifyTokens) {
        throw std::runtime_error("Dory2ModelHip::forward_verify_greedy: invalid token count " + std::to_string(M));
    }
    if (slot < 0 || slot >= opts_.max_seqs) throw std::runtime_error("invalid slot");
    if (start_pos + M > opts_.max_seq_len) throw std::runtime_error("verify range exceeds max_seq_len");
    const int k = std::clamp(target_K, 1, cfg_.n_recurrent_loops);

    if (save_verify_steps) ensure_speculative_buffers();

    std::vector<int32_t> h_token_seq_ids(M, 0);
    std::vector<int32_t> h_token_positions(M);
    for (int i = 0; i < M; ++i) h_token_positions[i] = start_pos + i;
    int32_t h_seq_starts[2] = {0, M};
    int32_t h_state_slots[1] = {slot};
    uint8_t h_has_init[1] = {static_cast<uint8_t>(start_pos > 0 ? 1 : 0)};
    std::vector<int32_t> h_loop_counts(M, k);

    std::vector<int32_t> h_loop_rows(static_cast<size_t>(k + 1) * M, 0);
    for (int loop = 0; loop < k; ++loop) {
        int32_t row = Dory2Config::loop_table_row(k, loop);
        std::fill_n(h_loop_rows.data() + static_cast<size_t>(loop) * M, M, row);
    }
    std::fill_n(h_loop_rows.data() + static_cast<size_t>(k) * M, M, Dory2Config::loop_table_row(k, k));

    d_token_ids_.upload(tokens.data(), M * sizeof(int32_t), stream_);
    d_token_seq_ids_.upload(h_token_seq_ids.data(), M * sizeof(int32_t), stream_);
    d_token_positions_.upload(h_token_positions.data(), M * sizeof(int32_t), stream_);
    d_seq_starts_.upload(h_seq_starts, 2 * sizeof(int32_t), stream_);
    d_state_slots_.upload(h_state_slots, sizeof(int32_t), stream_);
    d_has_init_state_.upload(h_has_init, sizeof(uint8_t), stream_);
    d_loop_counts_.upload(h_loop_counts.data(), M * sizeof(int32_t), stream_);
    d_loop_rows_.upload(h_loop_rows.data(), h_loop_rows.size() * sizeof(int32_t), stream_);

    if (!opts_.enable_hip_graph) {
        run_graph_body(M, 1, M, k, save_verify_steps);
    } else {
        uint64_t gkey = (save_verify_steps ? (1ULL << 63) : (1ULL << 62)) |
                        (static_cast<uint64_t>(M) << 8) | static_cast<uint64_t>(k);
        auto& entry = decode_graphs_[gkey];
        if (entry.stage == 0) {
            run_graph_body(M, 1, M, k, save_verify_steps);
            entry.stage = 1;
        } else if (entry.stage == 1) {
            D2S_HIP_CHECK(hipStreamSynchronize(stream_));
            D2S_HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeRelaxed));
            run_graph_body(M, 1, M, k, save_verify_steps);
            D2S_HIP_CHECK(hipStreamEndCapture(stream_, &entry.graph));
            D2S_HIP_CHECK(hipGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0));
            D2S_HIP_CHECK(hipGraphLaunch(entry.exec, stream_));
            entry.stage = 2;
        } else {
            D2S_HIP_CHECK(hipGraphLaunch(entry.exec, stream_));
        }
    }

    std::vector<int32_t> preds(M);
    d_argmax_ids_.download(preds.data(), M * sizeof(int32_t), stream_);
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));
    return preds;
}

SpeculativeStepResult Dory2ModelHip::speculative_step_greedy(int slot, int cur_pos, int target_K,
                                                             int32_t cur_tok, int draft_k,
                                                             int draft_len) {
    SpeculativeStepResult res;
    const int k_tgt = std::clamp(target_K, 1, cfg_.n_recurrent_loops);
    const int k_dft = std::clamp(draft_k, 1, cfg_.n_recurrent_loops);
    int eff_draft = std::min(draft_len, kMaxDraftSteps);
    eff_draft = std::min(eff_draft, opts_.max_seq_len - cur_pos - 2);

    if (eff_draft <= 0 || k_dft >= k_tgt) {
        auto out = forward_greedy({{slot, cur_pos, k_tgt, {cur_tok}}});
        res.emitted_tokens = {out[0]};
        res.accepted_draft = 0;
        res.drafted = 0;
        return res;
    }

    ensure_speculative_buffers();

    // 1. Snapshot K_draft GDP conv+SSM states before drafting (single batched GPU copy, ~0.35ms)
    snapshot_gdp_for_k(slot, k_dft);

    // 2. Draft `eff_draft` tokens autoregressively at K_draft (uses HIP Graph + Sink(64)+Window(4096) + Matryoshka 4-bit!)
    //    Step 4 verifies against FULL 5-bit Q5H and FULL 256K KV.
    std::vector<int32_t> verify_toks;
    verify_toks.reserve(eff_draft + 1);
    verify_toks.push_back(cur_tok);
    int32_t dt = cur_tok;
    {
        struct DraftGuard {
            int& win;
            bool& mat;
            ~DraftGuard() { win = 0; mat = false; }
        } guard{active_draft_kv_window_, active_draft_matryoshka_};
        active_draft_kv_window_ = (cur_pos > 4200) ? 4096 : 0;
        active_draft_matryoshka_ = (opts_.weight_quant == WeightQuantMode::Q5H ||
                                    opts_.weight_quant == WeightQuantMode::Q5H_HQ);
        for (int d = 0; d < eff_draft; ++d) {
            auto out = forward_greedy({{slot, cur_pos + d, k_dft, {dt}}});
            dt = out[0];
            verify_toks.push_back(dt);
        }
    }

    // 3. Restore K_draft GDP states back to post-(cur_pos - 1) before parallel verification
    restore_gdp_for_k(slot, k_dft);

    // 4. Parallel verify [cur_tok, draft_0, ..., draft_{D-1}] at K_target (HIP Graph + GDP step checkpoints!)
    //    Note: Attention KV positions [cur_pos .. cur_pos + D] are overwritten cleanly before being read.
    auto preds = forward_verify_greedy(slot, cur_pos, k_tgt, verify_toks, /*save_verify_steps=*/true);

    // 5. Accept longest matching prefix + bonus/correction token, rollback GDP state if rejected early
    int accepted = 0;
    res.emitted_tokens.reserve(eff_draft + 1);
    for (int d = 0; d < eff_draft; ++d) {
        if (preds[d] == verify_toks[d + 1]) {
            res.emitted_tokens.push_back(preds[d]);
            ++accepted;
        } else {
            res.emitted_tokens.push_back(preds[d]);
            break;
        }
    }
    if (accepted == eff_draft) {
        res.emitted_tokens.push_back(preds[eff_draft]);
    } else {
        rollback_gdp_verify_step(slot, k_tgt, accepted);
    }
    res.accepted_draft = accepted;
    res.drafted = eff_draft;
    return res;
}

SpeculativeStepResult Dory2ModelHip::speculative_verify_draft_greedy(
    int slot, int cur_pos, int target_K, int32_t cur_tok,
    const std::vector<int32_t>& draft_tokens) {
    SpeculativeStepResult res;
    const int k_tgt = std::clamp(target_K, 1, cfg_.n_recurrent_loops);
    int eff_draft = std::min(static_cast<int>(draft_tokens.size()), kMaxDraftSteps);
    eff_draft = std::min(eff_draft, opts_.max_seq_len - cur_pos - 2);

    if (eff_draft <= 0) {
        auto out = forward_greedy({{slot, cur_pos, k_tgt, {cur_tok}}});
        res.emitted_tokens = {out[0]};
        res.accepted_draft = 0;
        res.drafted = 0;
        return res;
    }

    ensure_speculative_buffers();

    std::vector<int32_t> verify_toks;
    verify_toks.reserve(eff_draft + 1);
    verify_toks.push_back(cur_tok);
    for (int d = 0; d < eff_draft; ++d) {
        verify_toks.push_back(draft_tokens[d]);
    }

    // Parallel verify [cur_tok, draft_0, ..., draft_{D-1}] at K_target with zero draft forward passes
    auto preds = forward_verify_greedy(slot, cur_pos, k_tgt, verify_toks, /*save_verify_steps=*/true);

    int accepted = 0;
    res.emitted_tokens.reserve(eff_draft + 1);
    for (int d = 0; d < eff_draft; ++d) {
        if (preds[d] == verify_toks[d + 1]) {
            res.emitted_tokens.push_back(preds[d]);
            ++accepted;
        } else {
            res.emitted_tokens.push_back(preds[d]);
            break;
        }
    }
    if (accepted == eff_draft) {
        res.emitted_tokens.push_back(preds[eff_draft]);
    } else {
        rollback_gdp_verify_step(slot, k_tgt, accepted);
    }
    res.accepted_draft = accepted;
    res.drafted = eff_draft;
    return res;
}

ForwardOutput Dory2ModelHip::forward(const std::vector<BatchSeqInput>& batch,
                                     bool capture_diagnostics,
                                     bool profile_step,
                                     bool compute_logits) {
    if (batch.empty()) throw std::runtime_error("Dory2ModelHip::forward: empty batch");
    const int num_seqs = static_cast<int>(batch.size());
    if (num_seqs > opts_.max_seqs) throw std::runtime_error("Dory2ModelHip::forward: batch exceeds max_seqs");

    std::vector<int32_t> h_token_ids;
    std::vector<int32_t> h_token_seq_ids;
    std::vector<int32_t> h_token_positions;
    std::vector<int32_t> h_seq_starts(num_seqs + 1, 0);
    std::vector<int32_t> h_state_slots(num_seqs, 0);
    std::vector<uint8_t> h_has_init(num_seqs, 0);
    std::vector<int32_t> h_loop_counts;
    std::vector<int32_t> h_adapter_ids;
    bool any_lora = false;
    int max_K = 1;
    int max_q_len = 0;

    for (int s = 0; s < num_seqs; ++s) {
        const auto& seq = batch[s];
        if (seq.slot < 0 || seq.slot >= opts_.max_seqs) {
            throw std::runtime_error("Dory2ModelHip::forward: invalid slot");
        }
        int k = std::clamp(seq.num_loops, 1, cfg_.n_recurrent_loops);
        int aid = (seq.adapter_id > 0 && seq.adapter_id < lora_num_slots_) ? seq.adapter_id : 0;
        if (aid > 0) any_lora = true;
        max_K = std::max(max_K, k);
        max_q_len = std::max(max_q_len, static_cast<int>(seq.tokens.size()));
        h_seq_starts[s] = static_cast<int32_t>(h_token_ids.size());
        h_state_slots[s] = seq.slot;
        h_has_init[s] = (seq.start_pos > 0) ? 1 : 0;
        for (size_t i = 0; i < seq.tokens.size(); ++i) {
            int pos = seq.start_pos + static_cast<int>(i);
            if (pos >= opts_.max_seq_len) {
                throw std::runtime_error("Dory2ModelHip::forward: token position exceeds max_seq_len");
            }
            h_token_ids.push_back(seq.tokens[i]);
            h_token_seq_ids.push_back(s);
            h_token_positions.push_back(pos);
            h_loop_counts.push_back(k);
            h_adapter_ids.push_back(aid);
        }
    }
    batch_has_lora_ = any_lora;
    h_seq_starts[num_seqs] = static_cast<int32_t>(h_token_ids.size());

    const int T = static_cast<int>(h_token_ids.size());
    if (T == 0 || T > opts_.max_batch_tokens) {
        throw std::runtime_error("Dory2ModelHip::forward: invalid total token count " + std::to_string(T));
    }

    // Precompute per-token loop_table rows for loops 0..max_K-1 plus output block (index max_K)
    std::vector<int32_t> h_loop_rows(static_cast<size_t>(max_K + 1) * T, 0);
    for (int loop = 0; loop < max_K; ++loop) {
        int32_t* dst = h_loop_rows.data() + static_cast<size_t>(loop) * T;
        for (int t = 0; t < T; ++t) {
            int k = h_loop_counts[t];
            int step = std::min(loop, k - 1);
            dst[t] = Dory2Config::loop_table_row(k, step);
        }
    }
    {
        int32_t* dst = h_loop_rows.data() + static_cast<size_t>(max_K) * T;
        for (int t = 0; t < T; ++t) {
            int k = h_loop_counts[t];
            dst[t] = Dory2Config::loop_table_row(k, k);
        }
    }

    // Async H2D metadata upload
    d_token_ids_.upload(h_token_ids.data(), T * sizeof(int32_t), stream_);
    d_token_seq_ids_.upload(h_token_seq_ids.data(), T * sizeof(int32_t), stream_);
    d_token_positions_.upload(h_token_positions.data(), T * sizeof(int32_t), stream_);
    d_seq_starts_.upload(h_seq_starts.data(), (num_seqs + 1) * sizeof(int32_t), stream_);
    d_state_slots_.upload(h_state_slots.data(), num_seqs * sizeof(int32_t), stream_);
    d_has_init_state_.upload(h_has_init.data(), num_seqs * sizeof(uint8_t), stream_);
    d_loop_counts_.upload(h_loop_counts.data(), T * sizeof(int32_t), stream_);
    d_loop_rows_.upload(h_loop_rows.data(), h_loop_rows.size() * sizeof(int32_t), stream_);
    if (any_lora) {
        d_token_adapter_ids_.upload(h_adapter_ids.data(), T * sizeof(int32_t), stream_);
    }

    const int H = cfg_.hidden_size;
    const size_t hidden_bytes = static_cast<size_t>(T) * H * sizeof(hip_bfloat16);

    ForwardOutput out;
    StepProfile* prof = profile_step ? &out.profile : nullptr;
    auto time_stage = [&](double* accum, auto&& fn) {
        if (!prof) { fn(); return; }
        hipEvent_t e0, e1;
        D2S_HIP_CHECK(hipEventCreate(&e0));
        D2S_HIP_CHECK(hipEventCreate(&e1));
        D2S_HIP_CHECK(hipEventRecord(e0, stream_));
        fn();
        D2S_HIP_CHECK(hipEventRecord(e1, stream_));
        D2S_HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0.0f;
        D2S_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        *accum += static_cast<double>(ms);
        (void)hipEventDestroy(e0);
        (void)hipEventDestroy(e1);
    };

    auto record_norm = [&](const DeviceBuffer& buf) {
        if (!capture_diagnostics) return;
        D2S_HIP_CHECK(hipStreamSynchronize(stream_));
        std::vector<uint16_t> tmp(static_cast<size_t>(H));
        // L2 norm of last token
        size_t last_off = static_cast<size_t>(T - 1) * H * sizeof(uint16_t);
        D2S_HIP_CHECK(hipMemcpy(tmp.data(), static_cast<const uint8_t*>(buf.ptr) + last_off,
                                H * sizeof(uint16_t), hipMemcpyDeviceToHost));
        double ss = 0.0;
        for (uint16_t b : tmp) {
            double v = bf16_bits_to_f32(b);
            ss += v * v;
        }
        out.stage_l2_norms.push_back(static_cast<float>(std::sqrt(ss)));
    };

    // === Stage 1: Embedding + Input Block (layers 0..13) ===
    time_stage(prof ? &prof->embed_norm_ms : nullptr, [&] {
        launch_embed_lookup_bf16(embed_w_.as<hip_bfloat16>(), d_token_ids_.as<int32_t>(),
                                 d_hidden_.as<hip_bfloat16>(), T, H, stream_);
    });
    for (int i = 0; i < cfg_.n_input_layers; ++i) {
        const bool has_next = (i + 1 < cfg_.n_input_layers);
        run_layer(i, 0, T, num_seqs, max_q_len, d_hidden_.as<hip_bfloat16>(), nullptr, nullptr,
                  &h_seq_starts, &h_state_slots, &h_has_init, prof, false,
                  /*prenorm_done=*/(i > 0),
                  has_next ? layers_[i + 1].norm_w.as<hip_bfloat16>() : nullptr,
                  nullptr, d_normed_.as<hip_bfloat16>());
    }
    record_norm(d_hidden_);

    // Copy input_h = hidden, state = hidden (matches Dory2Model._run!)
    D2S_HIP_CHECK(hipMemcpyAsync(d_input_h_.ptr, d_hidden_.ptr, hidden_bytes, hipMemcpyDeviceToDevice, stream_));
    D2S_HIP_CHECK(hipMemcpyAsync(d_state_.ptr, d_hidden_.ptr, hidden_bytes, hipMemcpyDeviceToDevice, stream_));

    // === Stage 2: Recurrent Block (layers 14..37) x max_K ===
    const int rec_begin = cfg_.n_input_layers;
    const int rec_end = rec_begin + cfg_.n_recurrent_layers;
    for (int loop = 0; loop < max_K; ++loop) {
        const int32_t* d_rows = d_loop_rows_.as<int32_t>() + static_cast<size_t>(loop) * T;

        time_stage(prof ? &prof->loop_seam_ms : nullptr, [&] {
            launch_loop_entry_seam_bf16(d_state_.as<hip_bfloat16>(),
                                        d_input_h_.as<hip_bfloat16>(),
                                        seam_entry_norm_w_.as<hip_bfloat16>(),
                                        seam_table_.as<float>(),
                                        d_rows,
                                        d_loop_input_.as<hip_bfloat16>(),
                                        d_hidden_.as<hip_bfloat16>(),
                                        T, H, cfg_.rms_norm_eps, loop, stream_);
        });

        for (int i = rec_begin; i < rec_end; ++i) {
            const bool has_next = (i + 1 < rec_end);
            run_layer(i, loop, T, num_seqs, max_q_len, d_hidden_.as<hip_bfloat16>(),
                      d_rows, d_loop_counts_.as<int32_t>(),
                      &h_seq_starts, &h_state_slots, &h_has_init, prof, false,
                      /*prenorm_done=*/(i > rec_begin),
                      has_next ? layers_[i + 1].norm_w.as<hip_bfloat16>() : nullptr,
                      has_next ? layers_[i + 1].cond_table.as<float>() : nullptr,
                      d_normed_.as<hip_bfloat16>());
        }

        // State update proj(loop_input) + bias -> fused state_update + exit_gate + active mask
        time_stage(prof ? &prof->loop_seam_ms : nullptr, [&] {
            run_linear(d_loop_input_.as<hip_bfloat16>(),
                       state_proj_w_,
                       d_mixer_out_.as<hip_bfloat16>(),
                       T, H, H, 1.0f, 0.0f,
                       state_proj_b_.as<hip_bfloat16>());
            launch_state_update_exit_bf16(d_state_.as<hip_bfloat16>(),
                                          d_hidden_.as<hip_bfloat16>(),
                                          d_mixer_out_.as<hip_bfloat16>(),
                                          state_base_alpha_.as<hip_bfloat16>(),
                                          seam_table_.as<float>(),
                                          d_rows,
                                          d_loop_counts_.as<int32_t>(),
                                          T, H, loop, stream_);
        });
        record_norm(d_state_);
    }

    // === Stage 3: Output Block (layers 38..51) + Final RMSNorm (with Stateless L50/L51 Prefill Early-Exit) ===
    const int32_t* d_out_rows = d_loop_rows_.as<int32_t>() + static_cast<size_t>(max_K) * T;
    const bool has_stateless_tail = (!capture_diagnostics &&
                                     last_stateful_layer_ >= rec_end &&
                                     last_stateful_layer_ < cfg_.num_hidden_layers - 1);
    const bool skip_stateless_all = has_stateless_tail && !compute_logits;
    const bool compact_stateless_tail = has_stateless_tail && compute_logits && (T > num_seqs);

    if (skip_stateless_all) {
        // Non-final chunked prefill: stop immediately after last stateful layer (Layer 50).
        for (int i = rec_end; i <= last_stateful_layer_; ++i) {
            const bool has_next = (i + 1 <= last_stateful_layer_);
            run_layer(i, 0, T, num_seqs, max_q_len, d_state_.as<hip_bfloat16>(), d_out_rows, nullptr,
                      &h_seq_starts, &h_state_slots, &h_has_init, prof, false,
                      /*prenorm_done=*/(i > rec_end),
                      has_next ? layers_[i + 1].norm_w.as<hip_bfloat16>() : nullptr,
                      has_next ? layers_[i + 1].cond_table.as<float>() : nullptr,
                      d_normed_.as<hip_bfloat16>());
        }
    } else if (compact_stateless_tail) {
        // Final prefill chunk (T > num_seqs): run stateful layers 38..50 on T tokens, then compact to
        // ONLY the `num_seqs` final tokens for stateless tail MLP (Layer 51) + norm_f.
        for (int i = rec_end; i <= last_stateful_layer_; ++i) {
            const bool has_next = (i + 1 <= last_stateful_layer_);
            run_layer(i, 0, T, num_seqs, max_q_len, d_state_.as<hip_bfloat16>(), d_out_rows, nullptr,
                      &h_seq_starts, &h_state_slots, &h_has_init, prof, false,
                      /*prenorm_done=*/(i > rec_end),
                      has_next ? layers_[i + 1].norm_w.as<hip_bfloat16>() : nullptr,
                      has_next ? layers_[i + 1].cond_table.as<float>() : nullptr,
                      d_normed_.as<hip_bfloat16>());
        }
        std::vector<int32_t> h_tail_rows(num_seqs, 0);
        std::vector<int32_t> h_tail_aids(num_seqs, 0);
        for (int s = 0; s < num_seqs; ++s) {
            int last_tok = h_seq_starts[s + 1] - 1;
            h_tail_rows[s] = h_loop_rows[static_cast<size_t>(max_K) * T + last_tok];
            h_tail_aids[s] = h_adapter_ids[last_tok];
            D2S_HIP_CHECK(hipMemcpyAsync(
                d_last_hidden_.as<hip_bfloat16>() + static_cast<size_t>(s) * H,
                d_state_.as<hip_bfloat16>() + static_cast<size_t>(last_tok) * H,
                H * sizeof(hip_bfloat16), hipMemcpyDeviceToDevice, stream_));
        }
        d_loop_rows_.upload(h_tail_rows.data(), num_seqs * sizeof(int32_t), stream_);
        if (any_lora) {
            d_token_adapter_ids_.upload(h_tail_aids.data(), num_seqs * sizeof(int32_t), stream_);
        }
        for (int i = last_stateful_layer_ + 1; i < cfg_.num_hidden_layers; ++i) {
            const bool has_next = (i + 1 < cfg_.num_hidden_layers);
            run_layer(i, 0, num_seqs, num_seqs, 1, d_last_hidden_.as<hip_bfloat16>(),
                      d_loop_rows_.as<int32_t>(), nullptr,
                      nullptr, nullptr, nullptr, prof, false,
                      /*prenorm_done=*/(i > last_stateful_layer_ + 1),
                      has_next ? layers_[i + 1].norm_w.as<hip_bfloat16>() : norm_f_w_.as<hip_bfloat16>(),
                      has_next ? layers_[i + 1].cond_table.as<float>() : nullptr,
                      has_next ? d_normed_.as<hip_bfloat16>() : d_hidden_.as<hip_bfloat16>());
        }
    } else {
        for (int i = rec_end; i < cfg_.num_hidden_layers; ++i) {
            const bool has_next = (i + 1 < cfg_.num_hidden_layers);
            run_layer(i, 0, T, num_seqs, max_q_len, d_state_.as<hip_bfloat16>(), d_out_rows, nullptr,
                      &h_seq_starts, &h_state_slots, &h_has_init, prof, false,
                      /*prenorm_done=*/(i > rec_end),
                      has_next ? layers_[i + 1].norm_w.as<hip_bfloat16>() : norm_f_w_.as<hip_bfloat16>(),
                      has_next ? layers_[i + 1].cond_table.as<float>() : nullptr,
                      has_next ? d_normed_.as<hip_bfloat16>() : d_hidden_.as<hip_bfloat16>());
        }
    }
    record_norm(d_hidden_);

    if (compute_logits) {
        // === Stage 4: Gather last token per sequence + LM Head (FP32 logits) + GPU Argmax ===
        time_stage(prof ? &prof->lm_head_ms : nullptr, [&] {
            const hip_bfloat16* lm_in = d_last_hidden_.as<hip_bfloat16>();
            if (compact_stateless_tail) {
                // d_hidden_[0..num_seqs-1] already holds final norm_f outputs!
                lm_in = d_hidden_.as<hip_bfloat16>();
            } else {
                for (int s = 0; s < num_seqs; ++s) {
                    int last_tok = h_seq_starts[s + 1] - 1;
                    D2S_HIP_CHECK(hipMemcpyAsync(
                        d_last_hidden_.as<hip_bfloat16>() + static_cast<size_t>(s) * H,
                        d_hidden_.as<hip_bfloat16>() + static_cast<size_t>(last_tok) * H,
                        H * sizeof(hip_bfloat16), hipMemcpyDeviceToDevice, stream_));
                }
            }
            run_linear_to_f32(lm_in,
                              lm_head_w_,
                              d_logits_.as<float>(),
                              num_seqs, cfg_.vocab_size, H);
            launch_argmax_f32(d_logits_.as<float>(), d_argmax_ids_.as<int32_t>(),
                              num_seqs, cfg_.vocab_size, stream_, d_nan_flags_.as<int32_t>());
        });

        out.last_logits.resize(static_cast<size_t>(num_seqs) * cfg_.vocab_size);
        out.greedy_tokens.resize(num_seqs);
        std::vector<int32_t> h_nan(num_seqs, 0);
        d_logits_.download(out.last_logits.data(), out.last_logits.size() * sizeof(float), stream_);
        d_argmax_ids_.download(out.greedy_tokens.data(), num_seqs * sizeof(int32_t), stream_);
        d_nan_flags_.download(h_nan.data(), num_seqs * sizeof(int32_t), stream_);
        D2S_HIP_CHECK(hipStreamSynchronize(stream_));
        check_nan_flags(h_nan, "forward");
    } else {
        D2S_HIP_CHECK(hipStreamSynchronize(stream_));
    }
    if (prof) {
        prof->total_ms = prof->embed_norm_ms + prof->linear_gemm_ms + prof->gdp_conv_ms +
                         prof->gdp_core_ms + prof->gdp_norm_ms + prof->attn_kv_ms +
                         prof->attn_core_ms + prof->loop_seam_ms + prof->lm_head_ms;
    }
    return out;
}

int32_t Dory2ModelHip::argmax_token(const ForwardOutput& out, int seq_idx) const {
    const float* logits = out.last_logits.data() + static_cast<size_t>(seq_idx) * cfg_.vocab_size;
    int32_t best_id = 0;
    float best_val = logits[0];
    for (int i = 1; i < cfg_.vocab_size; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_id = i;
        }
    }
    return best_id;
}

// -----------------------------------------------------------------------------
// Asymmetric Prefill/Decode K + Split-K State Copy & Radix Prefix Cache (GPU VRAM)
// -----------------------------------------------------------------------------

void Dory2ModelHip::copy_loop_states(int slot, int cur_pos, int src_loop, int dst_loop_begin, int dst_loop_end) {
    if (slot < 0 || slot >= opts_.max_seqs) return;
    if (src_loop < 0 || src_loop >= cfg_.n_recurrent_loops) return;
    const int rec_begin = cfg_.n_input_layers;
    const int rec_end = rec_begin + cfg_.n_recurrent_layers;

    // 1. Copy GDP conv + SSM states for every recurrent GDP layer from src_loop -> [dst_loop_begin .. dst_loop_end)
    for (int l = rec_begin; l < rec_end; ++l) {
        if (cfg_.layer_types[l] != LayerType::LinearAttention) continue;
        int src_ci = gdp_cache_index(l, src_loop);
        const void* src_conv = static_cast<const uint8_t*>(gdp_conv_states_[src_ci].ptr) +
                               static_cast<size_t>(slot) * gdp_conv_slot_bytes_;
        const void* src_ssm = static_cast<const uint8_t*>(gdp_ssm_states_[src_ci].ptr) +
                              static_cast<size_t>(slot) * gdp_ssm_slot_bytes_;
        for (int dl = dst_loop_begin; dl < dst_loop_end && dl < cfg_.n_recurrent_loops; ++dl) {
            int dst_ci = gdp_cache_index(l, dl);
            void* dst_conv = static_cast<uint8_t*>(gdp_conv_states_[dst_ci].ptr) +
                             static_cast<size_t>(slot) * gdp_conv_slot_bytes_;
            void* dst_ssm = static_cast<uint8_t*>(gdp_ssm_states_[dst_ci].ptr) +
                            static_cast<size_t>(slot) * gdp_ssm_slot_bytes_;
            D2S_HIP_CHECK(hipMemcpyAsync(dst_conv, src_conv, gdp_conv_slot_bytes_, hipMemcpyDeviceToDevice, stream_));
            D2S_HIP_CHECK(hipMemcpyAsync(dst_ssm, src_ssm, gdp_ssm_slot_bytes_, hipMemcpyDeviceToDevice, stream_));
        }
    }

    // 2. In per_loop mode, also copy recurrent Attention KV [0..cur_pos) from src_loop -> [dst_loop_begin .. dst_loop_end)
    if (opts_.kv_mode == RecurrentKvCacheMode::PerLoop && cur_pos > 0) {
        const size_t n_kvh = static_cast<size_t>(cfg_.num_key_value_heads);
        const size_t hd = static_cast<size_t>(cfg_.head_dim);
        const size_t kv_dim = n_kvh * hd;
        const bool use_q4h_kv = (opts_.kv_quant == KvQuantMode::Q4H);
        const bool use_hnd_kv = (opts_.kv_quant == KvQuantMode::Q8 || use_q4h_kv);
        const size_t hd_bytes = use_q4h_kv ? (hd / 2) : hd;

        for (int l = rec_begin; l < rec_end; ++l) {
            if (cfg_.layer_types[l] != LayerType::FullAttention) continue;
            int src_ci = attn_cache_index(l, src_loop);
            for (int dl = dst_loop_begin; dl < dst_loop_end && dl < cfg_.n_recurrent_loops; ++dl) {
                int dst_ci = attn_cache_index(l, dl);
                if (use_hnd_kv) {
                    const size_t pitch_kv = static_cast<size_t>(kv_stride_) * hd_bytes;
                    const size_t width_kv = static_cast<size_t>(cur_pos) * hd_bytes;
                    const size_t slot_kv_off = static_cast<size_t>(slot) * n_kvh * pitch_kv;
                    const size_t pitch_sc = static_cast<size_t>(kv_stride_) * sizeof(uint16_t);
                    const size_t width_sc = static_cast<size_t>(cur_pos) * sizeof(uint16_t);
                    const size_t slot_sc_off = static_cast<size_t>(slot) * n_kvh * pitch_sc;
                    D2S_HIP_CHECK(hipMemcpy2DAsync(
                        static_cast<uint8_t*>(attn_k_caches_[dst_ci].ptr) + slot_kv_off, pitch_kv,
                        static_cast<const uint8_t*>(attn_k_caches_[src_ci].ptr) + slot_kv_off, pitch_kv,
                        width_kv, n_kvh, hipMemcpyDeviceToDevice, stream_));
                    D2S_HIP_CHECK(hipMemcpy2DAsync(
                        static_cast<uint8_t*>(attn_v_caches_[dst_ci].ptr) + slot_kv_off, pitch_kv,
                        static_cast<const uint8_t*>(attn_v_caches_[src_ci].ptr) + slot_kv_off, pitch_kv,
                        width_kv, n_kvh, hipMemcpyDeviceToDevice, stream_));
                    D2S_HIP_CHECK(hipMemcpy2DAsync(
                        static_cast<uint8_t*>(attn_k_scales_[dst_ci].ptr) + slot_sc_off, pitch_sc,
                        static_cast<const uint8_t*>(attn_k_scales_[src_ci].ptr) + slot_sc_off, pitch_sc,
                        width_sc, n_kvh, hipMemcpyDeviceToDevice, stream_));
                    D2S_HIP_CHECK(hipMemcpy2DAsync(
                        static_cast<uint8_t*>(attn_v_scales_[dst_ci].ptr) + slot_sc_off, pitch_sc,
                        static_cast<const uint8_t*>(attn_v_scales_[src_ci].ptr) + slot_sc_off, pitch_sc,
                        width_sc, n_kvh, hipMemcpyDeviceToDevice, stream_));
                } else {
                    const size_t kv_row_bytes = kv_dim * sizeof(hip_bfloat16);
                    const size_t slot_kv_off = static_cast<size_t>(slot) * opts_.max_seq_len * kv_row_bytes;
                    const size_t copy_kv_bytes = static_cast<size_t>(cur_pos) * kv_row_bytes;
                    D2S_HIP_CHECK(hipMemcpyAsync(
                        static_cast<uint8_t*>(attn_k_caches_[dst_ci].ptr) + slot_kv_off,
                        static_cast<const uint8_t*>(attn_k_caches_[src_ci].ptr) + slot_kv_off,
                        copy_kv_bytes, hipMemcpyDeviceToDevice, stream_));
                    D2S_HIP_CHECK(hipMemcpyAsync(
                        static_cast<uint8_t*>(attn_v_caches_[dst_ci].ptr) + slot_kv_off,
                        static_cast<const uint8_t*>(attn_v_caches_[src_ci].ptr) + slot_kv_off,
                        copy_kv_bytes, hipMemcpyDeviceToDevice, stream_));
                }
            }
        }
    }
}

void Dory2ModelHip::clear_prefix_cache() {
    radix_root_.reset();
    radix_clock_ = 0;
    radix_used_bytes_ = 0;
    radix_num_nodes_ = 0;
    radix_hits_ = 0;
    radix_misses_ = 0;
    radix_saved_tokens_ = 0;
}

PrefixCacheStats Dory2ModelHip::prefix_cache_stats() const {
    PrefixCacheStats s;
    s.num_nodes = radix_num_nodes_;
    s.used_bytes = radix_used_bytes_;
    s.max_bytes = opts_.prefix_cache_mb * 1024ULL * 1024ULL;
    s.hits = radix_hits_;
    s.misses = radix_misses_;
    s.saved_tokens = radix_saved_tokens_;
    return s;
}

int Dory2ModelHip::try_restore_prefix(int slot, const std::vector<int32_t>& prompt_ids, int eff_k, int max_pos) {
    if (prompt_ids.size() <= 1 || opts_.prefix_cache_mb == 0) {
        ++radix_misses_;
        return 0;
    }
    RadixNode* hit = radix_find_longest(prompt_ids, eff_k, std::min(max_pos, static_cast<int>(prompt_ids.size()) - 1));
    if (hit && hit->end_pos > 0) {
        radix_restore(slot, hit);
        ++radix_hits_;
        radix_saved_tokens_ += static_cast<size_t>(hit->end_pos);
        return hit->end_pos;
    }
    ++radix_misses_;
    return 0;
}

void Dory2ModelHip::save_prefix_checkpoint(int slot, const std::vector<int32_t>& prompt_ids, int end_pos, int eff_k) {
    if (end_pos <= 0 || opts_.prefix_cache_mb == 0 || end_pos > static_cast<int>(prompt_ids.size())) return;
    RadixNode* parent = radix_find_longest(prompt_ids, eff_k, end_pos);
    int start_pos = parent ? parent->end_pos : 0;
    if (end_pos > start_pos) {
        (void)radix_insert(slot, parent, prompt_ids, start_pos, end_pos, eff_k);
    }
}

uint64_t Dory2ModelHip::hash_token_span(const int32_t* data, size_t len, int eff_k) {
    uint64_t h = 14695981039346656037ULL ^ (static_cast<uint64_t>(eff_k) * 0x9e3779b97f4a7c15ULL);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(data[i]));
        h *= 1099511628211ULL;
    }
    return h;
}

Dory2ModelHip::RadixNode* Dory2ModelHip::radix_find_longest(
    const std::vector<int32_t>& prompt_ids, int eff_k, int max_pos) const {
    if (!radix_root_ || prompt_ids.size() <= 1 || max_pos <= 0) return nullptr;
    RadixNode* cur = radix_root_.get();
    RadixNode* best = nullptr;
    const int max_usable = std::min(static_cast<int>(prompt_ids.size()) - 1, max_pos);

    while (cur != nullptr) {
        RadixNode* next = nullptr;
        for (const auto& [hk, child_ptr] : cur->children) {
            RadixNode* c = child_ptr.get();
            if (c->eff_k != eff_k) continue;
            if (c->end_pos > max_usable) continue;
            const size_t seg_len = c->tokens.size();
            if (std::memcmp(c->tokens.data(), prompt_ids.data() + c->start_pos, seg_len * sizeof(int32_t)) == 0) {
                if (next == nullptr || c->end_pos > next->end_pos) {
                    next = c;
                }
            }
        }
        if (!next) break;
        best = next;
        cur = next;
    }
    return best;
}

void Dory2ModelHip::radix_restore(int slot, RadixNode* node) {
    if (!node || node->end_pos <= 0) return;

    // Collect ancestor chain [root->child .. node] so delta KV segments restore in order
    std::vector<RadixNode*> chain;
    for (RadixNode* p = node; p != nullptr && p->parent != nullptr; p = p->parent) {
        chain.push_back(p);
    }
    std::reverse(chain.begin(), chain.end());

    const uint64_t now = ++radix_clock_;
    const size_t n_kvh = static_cast<size_t>(cfg_.num_key_value_heads);
    const size_t hd = static_cast<size_t>(cfg_.head_dim);
    const bool use_q4h_kv = (opts_.kv_quant == KvQuantMode::Q4H);
    const bool use_hnd_kv = (opts_.kv_quant == KvQuantMode::Q8 || use_q4h_kv);
    const size_t hd_bytes = use_q4h_kv ? (hd / 2) : hd;

    for (RadixNode* seg : chain) {
        seg->last_used = now;
        const size_t seg_toks = static_cast<size_t>(seg->end_pos - seg->start_pos);
        if (use_hnd_kv) {
            const size_t dst_pitch_kv = static_cast<size_t>(kv_stride_) * hd_bytes;
            const size_t src_pitch_kv = seg_toks * hd_bytes;
            const size_t dst_kv_off = (static_cast<size_t>(slot) * n_kvh * kv_stride_ + seg->start_pos) * hd_bytes;
            const size_t dst_pitch_sc = static_cast<size_t>(kv_stride_) * sizeof(uint16_t);
            const size_t src_pitch_sc = seg_toks * sizeof(uint16_t);
            const size_t dst_sc_off = (static_cast<size_t>(slot) * n_kvh * kv_stride_ + seg->start_pos) * sizeof(uint16_t);
            for (int ci = 0; ci < num_attn_cache_layers_; ++ci) {
                D2S_HIP_CHECK(hipMemcpy2DAsync(
                    static_cast<uint8_t*>(attn_k_caches_[ci].ptr) + dst_kv_off, dst_pitch_kv,
                    seg->kv_k[ci].ptr, src_pitch_kv,
                    src_pitch_kv, n_kvh, hipMemcpyDeviceToDevice, stream_));
                D2S_HIP_CHECK(hipMemcpy2DAsync(
                    static_cast<uint8_t*>(attn_v_caches_[ci].ptr) + dst_kv_off, dst_pitch_kv,
                    seg->kv_v[ci].ptr, src_pitch_kv,
                    src_pitch_kv, n_kvh, hipMemcpyDeviceToDevice, stream_));
                D2S_HIP_CHECK(hipMemcpy2DAsync(
                    static_cast<uint8_t*>(attn_k_scales_[ci].ptr) + dst_sc_off, dst_pitch_sc,
                    seg->sc_k[ci].ptr, src_pitch_sc,
                    src_pitch_sc, n_kvh, hipMemcpyDeviceToDevice, stream_));
                D2S_HIP_CHECK(hipMemcpy2DAsync(
                    static_cast<uint8_t*>(attn_v_scales_[ci].ptr) + dst_sc_off, dst_pitch_sc,
                    seg->sc_v[ci].ptr, src_pitch_sc,
                    src_pitch_sc, n_kvh, hipMemcpyDeviceToDevice, stream_));
            }
        } else {
            const size_t kv_row_bytes = n_kvh * hd * sizeof(hip_bfloat16);
            const size_t kv_off = (static_cast<size_t>(slot) * opts_.max_seq_len + seg->start_pos) * kv_row_bytes;
            const size_t copy_kv = seg_toks * kv_row_bytes;
            for (int ci = 0; ci < num_attn_cache_layers_; ++ci) {
                D2S_HIP_CHECK(hipMemcpyAsync(
                    static_cast<uint8_t*>(attn_k_caches_[ci].ptr) + kv_off,
                    seg->kv_k[ci].ptr, copy_kv, hipMemcpyDeviceToDevice, stream_));
                D2S_HIP_CHECK(hipMemcpyAsync(
                    static_cast<uint8_t*>(attn_v_caches_[ci].ptr) + kv_off,
                    seg->kv_v[ci].ptr, copy_kv, hipMemcpyDeviceToDevice, stream_));
            }
        }
    }

    // Restore exact GDP conv + SSM state at node->end_pos (only active eff_k GDP layers saved)
    for (size_t idx = 0; idx < node->gdp_layer_indices.size(); ++idx) {
        int ci = node->gdp_layer_indices[idx];
        void* dst_conv = static_cast<uint8_t*>(gdp_conv_states_[ci].ptr) + static_cast<size_t>(slot) * gdp_conv_slot_bytes_;
        void* dst_ssm  = static_cast<uint8_t*>(gdp_ssm_states_[ci].ptr)  + static_cast<size_t>(slot) * gdp_ssm_slot_bytes_;
        D2S_HIP_CHECK(hipMemcpyAsync(dst_conv, node->gdp_conv[idx].ptr, gdp_conv_slot_bytes_, hipMemcpyDeviceToDevice, stream_));
        D2S_HIP_CHECK(hipMemcpyAsync(dst_ssm,  node->gdp_ssm[idx].ptr,  gdp_ssm_slot_bytes_,  hipMemcpyDeviceToDevice, stream_));
    }
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));
}

void Dory2ModelHip::radix_evict_if_needed(size_t incoming_bytes, const RadixNode* protect) {
    const size_t max_bytes = opts_.prefix_cache_mb * 1024ULL * 1024ULL;
    if (max_bytes == 0 || !radix_root_) return;

    while (radix_used_bytes_ + incoming_bytes > max_bytes && radix_num_nodes_ > 0) {
        // Find LRU leaf node that is not on `protect`'s ancestor chain
        RadixNode* victim = nullptr;
        auto is_protected = [&](const RadixNode* n) {
            for (const RadixNode* p = protect; p != nullptr; p = p->parent) {
                if (p == n) return true;
            }
            return false;
        };
        std::vector<RadixNode*> stack = {radix_root_.get()};
        while (!stack.empty()) {
            RadixNode* u = stack.back();
            stack.pop_back();
            if (u != radix_root_.get() && u->children.empty() && !is_protected(u)) {
                if (!victim || u->last_used < victim->last_used) victim = u;
            }
            for (const auto& [k, ch] : u->children) stack.push_back(ch.get());
        }
        if (!victim || !victim->parent) break;
        radix_used_bytes_ -= victim->vram_bytes;
        --radix_num_nodes_;
        RadixNode* par = victim->parent;
        for (auto it = par->children.begin(); it != par->children.end(); ++it) {
            if (it->second.get() == victim) {
                par->children.erase(it);
                break;
            }
        }
    }
}

Dory2ModelHip::RadixNode* Dory2ModelHip::radix_insert(
    int slot, RadixNode* parent, const std::vector<int32_t>& prompt_ids,
    int start_pos, int end_pos, int eff_k) {
    if (end_pos <= start_pos || opts_.prefix_cache_mb == 0) return parent;
    if (!radix_root_) radix_root_ = std::make_unique<RadixNode>();
    if (!parent) parent = radix_root_.get();

    const size_t seg_toks = static_cast<size_t>(end_pos - start_pos);
    const uint64_t key = hash_token_span(prompt_ids.data() + start_pos, seg_toks, eff_k);

    auto it = parent->children.find(key);
    if (it != parent->children.end() && it->second->eff_k == eff_k &&
        it->second->tokens.size() == seg_toks &&
        std::memcmp(it->second->tokens.data(), prompt_ids.data() + start_pos, seg_toks * sizeof(int32_t)) == 0) {
        it->second->last_used = ++radix_clock_;
        return it->second.get();
    }

    const size_t n_kvh = static_cast<size_t>(cfg_.num_key_value_heads);
    const size_t hd = static_cast<size_t>(cfg_.head_dim);
    const bool use_q4h_kv = (opts_.kv_quant == KvQuantMode::Q4H);
    const bool use_hnd_kv = (opts_.kv_quant == KvQuantMode::Q8 || use_q4h_kv);
    const size_t hd_bytes = use_q4h_kv ? (hd / 2) : (use_hnd_kv ? hd : (hd * sizeof(hip_bfloat16)));
    const size_t kv_row_bytes = n_kvh * hd_bytes;
    const size_t sc_row_bytes = n_kvh * sizeof(uint16_t);
    const size_t copy_kv = seg_toks * kv_row_bytes;
    const size_t copy_sc = seg_toks * sc_row_bytes;

    // Collect only active GDP layers for eff_k (in + eff_k*rec + out: 23/34/45/56 layers instead of always 56!)
    std::vector<int> active_gdp;
    active_gdp.reserve(num_gdp_cache_layers_);
    const int n_in = cfg_.n_input_layers;
    const int n_rec = cfg_.n_recurrent_layers;
    for (int l = 0; l < n_in; ++l) {
        if (cfg_.layer_types[l] == LayerType::LinearAttention) active_gdp.push_back(gdp_cache_index(l, 0));
    }
    for (int lp = 0; lp < eff_k && lp < cfg_.n_recurrent_loops; ++lp) {
        for (int l = n_in; l < n_in + n_rec; ++l) {
            if (cfg_.layer_types[l] == LayerType::LinearAttention) active_gdp.push_back(gdp_cache_index(l, lp));
        }
    }
    for (int l = n_in + n_rec; l < cfg_.num_hidden_layers; ++l) {
        if (cfg_.layer_types[l] == LayerType::LinearAttention) active_gdp.push_back(gdp_cache_index(l, 0));
    }

    size_t node_bytes = static_cast<size_t>(num_attn_cache_layers_) * (2 * copy_kv + (use_hnd_kv ? 2 * copy_sc : 0)) +
                        active_gdp.size() * (gdp_conv_slot_bytes_ + gdp_ssm_slot_bytes_);
    const size_t max_bytes = opts_.prefix_cache_mb * 1024ULL * 1024ULL;
    if (node_bytes > max_bytes) return parent;

    radix_evict_if_needed(node_bytes, parent);
    // Strict budget enforcement: if protected ancestor chain fills budget, skip inserting instead of overflowing!
    if (radix_used_bytes_ + node_bytes > max_bytes) return parent;

    auto node = std::make_unique<RadixNode>();
    node->tokens.assign(prompt_ids.begin() + start_pos, prompt_ids.begin() + end_pos);
    node->start_pos = start_pos;
    node->end_pos = end_pos;
    node->eff_k = eff_k;
    node->last_used = ++radix_clock_;
    node->vram_bytes = node_bytes;
    node->parent = parent;

    node->kv_k.resize(num_attn_cache_layers_);
    node->kv_v.resize(num_attn_cache_layers_);
    if (use_hnd_kv) {
        node->sc_k.resize(num_attn_cache_layers_);
        node->sc_v.resize(num_attn_cache_layers_);
        const size_t src_pitch_kv = static_cast<size_t>(kv_stride_) * hd_bytes;
        const size_t dst_pitch_kv = seg_toks * hd_bytes;
        const size_t src_kv_off = (static_cast<size_t>(slot) * n_kvh * kv_stride_ + start_pos) * hd_bytes;
        const size_t src_pitch_sc = static_cast<size_t>(kv_stride_) * sizeof(uint16_t);
        const size_t dst_pitch_sc = seg_toks * sizeof(uint16_t);
        const size_t src_sc_off = (static_cast<size_t>(slot) * n_kvh * kv_stride_ + start_pos) * sizeof(uint16_t);
        for (int ci = 0; ci < num_attn_cache_layers_; ++ci) {
            node->kv_k[ci].allocate(copy_kv);
            node->kv_v[ci].allocate(copy_kv);
            node->sc_k[ci].allocate(copy_sc);
            node->sc_v[ci].allocate(copy_sc);
            D2S_HIP_CHECK(hipMemcpy2DAsync(
                node->kv_k[ci].ptr, dst_pitch_kv,
                static_cast<const uint8_t*>(attn_k_caches_[ci].ptr) + src_kv_off, src_pitch_kv,
                dst_pitch_kv, n_kvh, hipMemcpyDeviceToDevice, stream_));
            D2S_HIP_CHECK(hipMemcpy2DAsync(
                node->kv_v[ci].ptr, dst_pitch_kv,
                static_cast<const uint8_t*>(attn_v_caches_[ci].ptr) + src_kv_off, src_pitch_kv,
                dst_pitch_kv, n_kvh, hipMemcpyDeviceToDevice, stream_));
            D2S_HIP_CHECK(hipMemcpy2DAsync(
                node->sc_k[ci].ptr, dst_pitch_sc,
                static_cast<const uint8_t*>(attn_k_scales_[ci].ptr) + src_sc_off, src_pitch_sc,
                dst_pitch_sc, n_kvh, hipMemcpyDeviceToDevice, stream_));
            D2S_HIP_CHECK(hipMemcpy2DAsync(
                node->sc_v[ci].ptr, dst_pitch_sc,
                static_cast<const uint8_t*>(attn_v_scales_[ci].ptr) + src_sc_off, src_pitch_sc,
                dst_pitch_sc, n_kvh, hipMemcpyDeviceToDevice, stream_));
        }
    } else {
        const size_t slot_kv_off = (static_cast<size_t>(slot) * opts_.max_seq_len + start_pos) * kv_row_bytes;
        for (int ci = 0; ci < num_attn_cache_layers_; ++ci) {
            node->kv_k[ci].allocate(copy_kv);
            node->kv_v[ci].allocate(copy_kv);
            D2S_HIP_CHECK(hipMemcpyAsync(node->kv_k[ci].ptr,
                                         static_cast<const uint8_t*>(attn_k_caches_[ci].ptr) + slot_kv_off,
                                         copy_kv, hipMemcpyDeviceToDevice, stream_));
            D2S_HIP_CHECK(hipMemcpyAsync(node->kv_v[ci].ptr,
                                         static_cast<const uint8_t*>(attn_v_caches_[ci].ptr) + slot_kv_off,
                                         copy_kv, hipMemcpyDeviceToDevice, stream_));
        }
    }

    node->gdp_layer_indices = std::move(active_gdp);
    node->gdp_conv.resize(node->gdp_layer_indices.size());
    node->gdp_ssm.resize(node->gdp_layer_indices.size());
    for (size_t idx = 0; idx < node->gdp_layer_indices.size(); ++idx) {
        int ci = node->gdp_layer_indices[idx];
        node->gdp_conv[idx].allocate(gdp_conv_slot_bytes_);
        node->gdp_ssm[idx].allocate(gdp_ssm_slot_bytes_);
        const void* src_conv = static_cast<const uint8_t*>(gdp_conv_states_[ci].ptr) + static_cast<size_t>(slot) * gdp_conv_slot_bytes_;
        const void* src_ssm  = static_cast<const uint8_t*>(gdp_ssm_states_[ci].ptr)  + static_cast<size_t>(slot) * gdp_ssm_slot_bytes_;
        D2S_HIP_CHECK(hipMemcpyAsync(node->gdp_conv[idx].ptr, src_conv, gdp_conv_slot_bytes_, hipMemcpyDeviceToDevice, stream_));
        D2S_HIP_CHECK(hipMemcpyAsync(node->gdp_ssm[idx].ptr,  src_ssm,  gdp_ssm_slot_bytes_,  hipMemcpyDeviceToDevice, stream_));
    }
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));

    RadixNode* raw = node.get();
    parent->children[key] = std::move(node);
    radix_used_bytes_ += node_bytes;
    ++radix_num_nodes_;
    return raw;
}

PrefillResult Dory2ModelHip::prefill_prompt(int slot, const std::vector<int32_t>& prompt_ids,
                                            int target_k, const PrefillOptions& p_opts) {
    PrefillResult res;
    const int N = static_cast<int>(prompt_ids.size());
    if (N <= 0) throw std::runtime_error("prefill_prompt: empty prompt");
    const int eff_pf_k = (p_opts.prefill_k > 0 && p_opts.tail_tokens < N) ? std::clamp(p_opts.prefill_k, 1, target_k) : target_k;
    const bool split_tail = (eff_pf_k < target_k && p_opts.tail_tokens > 0 && p_opts.tail_tokens < N);
    const int split_pos = split_tail ? (N - p_opts.tail_tokens) : N;

    reset_slot(slot);
    int cur_pos = 0;
    RadixNode* cur_node = nullptr;

    // 1. Radix Prefix Cache Lookup & Restore
    if (p_opts.use_prefix_cache) {
        RadixNode* hit = radix_find_longest(prompt_ids, eff_pf_k, std::min(N - 1, split_pos));
        if (hit && hit->end_pos > 0) {
            auto t0 = std::chrono::steady_clock::now();
            radix_restore(slot, hit);
            res.cache_restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            cur_pos = hit->end_pos;
            cur_node = hit;
            res.cached_prefix_tokens = cur_pos;
            ++radix_hits_;
            radix_saved_tokens_ += static_cast<size_t>(cur_pos);
        } else {
            ++radix_misses_;
        }
    }

    // Helper: run a slice [beg..end) at loop count `k` using Chunked Prefill (<= eff_chunk tokens/step)
    const int eff_chunk = (p_opts.chunk_size > 0)
        ? std::min(p_opts.chunk_size, opts_.max_batch_tokens)
        : opts_.max_batch_tokens;
    StepProfile accum_prof{};
    auto add_prof = [](StepProfile& dst, const StepProfile& src) {
        dst.embed_norm_ms  += src.embed_norm_ms;
        dst.linear_gemm_ms += src.linear_gemm_ms;
        dst.gdp_conv_ms    += src.gdp_conv_ms;
        dst.gdp_core_ms    += src.gdp_core_ms;
        dst.gdp_norm_ms    += src.gdp_norm_ms;
        dst.attn_kv_ms     += src.attn_kv_ms;
        dst.attn_core_ms   += src.attn_core_ms;
        dst.loop_seam_ms   += src.loop_seam_ms;
        dst.lm_head_ms     += src.lm_head_ms;
        dst.total_ms       += src.total_ms;
    };
    auto run_slice = [&](int beg, int end, int k, bool is_final) {
        for (int p0 = beg; p0 < end; p0 += eff_chunk) {
            int p1 = std::min(end, p0 + eff_chunk);
            bool last_chunk = (p1 == end);
            bool need_logits = is_final && last_chunk;
            std::vector<int32_t> chunk(prompt_ids.begin() + p0, prompt_ids.begin() + p1);
            res.output = forward({{slot, p0, k, chunk}},
                                 need_logits && p_opts.capture_diagnostics,
                                 p_opts.profile_step,
                                 need_logits);
            if (p_opts.profile_step) add_prof(accum_prof, res.output.profile);
        }
        if (p_opts.profile_step) res.output.profile = accum_prof;
    };

    // 2. Prefix phase [cur_pos .. split_pos) at eff_pf_k (with optional Radix checkpoints)
    if (cur_pos < split_pos) {
        std::vector<int> checkpoints;
        if (p_opts.use_prefix_cache) {
            // Optional explicit boundary (e.g. end of system prompt)
            if (p_opts.prefix_cache_boundary > cur_pos && p_opts.prefix_cache_boundary < split_pos) {
                checkpoints.push_back(p_opts.prefix_cache_boundary);
            }
            // Periodic adaptive checkpoints so long prefixes (64K-256K) don't explode GDP state count
            const int cp_step = (split_pos >= 65536) ? 16384 : ((split_pos >= 16384) ? 4096 : 1024);
            if (split_pos - cur_pos >= cp_step * 2) {
                for (int cp = ((cur_pos / cp_step) + 1) * cp_step; cp < split_pos; cp += cp_step) {
                    checkpoints.push_back(cp);
                }
            }
            // Cache up to split_pos (if split_tail) OR floor((N-1)/64)*64 (leaves >=1 token for final logits)
            int end_cp = split_tail ? split_pos : (((N - 1) / 64) * 64);
            if (end_cp > cur_pos && end_cp <= split_pos) {
                checkpoints.push_back(end_cp);
            }
            std::sort(checkpoints.begin(), checkpoints.end());
            checkpoints.erase(std::unique(checkpoints.begin(), checkpoints.end()), checkpoints.end());
        }

        for (int cp : checkpoints) {
            if (cp <= cur_pos) continue;
            bool is_final = (!split_tail && cp == N);
            run_slice(cur_pos, cp, eff_pf_k, is_final);
            if (eff_pf_k < target_k) res.prefix_cheap_tokens += (cp - cur_pos);
            else res.tail_full_tokens += (cp - cur_pos);

            auto ts0 = std::chrono::steady_clock::now();
            cur_node = radix_insert(slot, cur_node, prompt_ids, cur_pos, cp, eff_pf_k);
            res.cache_save_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            cur_pos = cp;
        }

        if (cur_pos < split_pos) {
            bool is_final = !split_tail;
            run_slice(cur_pos, split_pos, eff_pf_k, is_final);
            if (eff_pf_k < target_k) res.prefix_cheap_tokens += (split_pos - cur_pos);
            else res.tail_full_tokens += (split_pos - cur_pos);
            cur_pos = split_pos;
        }
    }

    // 3. Asymmetric K transition: warm higher-loop GDP (and per_loop KV) states from eff_pf_k - 1 -> [eff_pf_k .. target_k)
    if (eff_pf_k < target_k) {
        copy_loop_states(slot, cur_pos, eff_pf_k - 1, eff_pf_k, target_k);
        D2S_HIP_CHECK(hipStreamSynchronize(stream_));
    }

    // 4. Tail phase [cur_pos .. N) at full target_k (if split_tail)
    if (cur_pos < N) {
        run_slice(cur_pos, N, target_k, /*is_final=*/true);
        res.tail_full_tokens += (N - cur_pos);
        cur_pos = N;
    }

    return res;
}

EvalPplResult Dory2ModelHip::eval_ppl(int slot, const std::vector<int32_t>& token_ids,
                                      int num_loops, int eval_start, int chunk_size,
                                      int max_sampled_positions) {
    EvalPplResult res;
    const int N = static_cast<int>(token_ids.size());
    if (N < 2) throw std::runtime_error("eval_ppl: need at least 2 tokens");
    if (N > opts_.max_seq_len) throw std::runtime_error("eval_ppl: token_ids exceeds max_seq_len");
    const int k = std::clamp(num_loops, 1, cfg_.n_recurrent_loops);
    const int V = cfg_.vocab_size;
    const int H = cfg_.hidden_size;
    const int eff_start = std::clamp(eval_start, 1, N - 1);
    const int eff_chunk = (chunk_size > 0) ? std::min(chunk_size, opts_.max_batch_tokens) : opts_.max_batch_tokens;

    // Pick evenly spaced prediction positions p in [eff_start - 1 .. N - 2] for logit comparison
    const int total_preds = (N - 1) - (eff_start - 1);
    std::unordered_set<int> sample_set;
    if (max_sampled_positions > 0 && total_preds > 0) {
        int n_samp = std::min(max_sampled_positions, total_preds);
        for (int i = 0; i < n_samp; ++i) {
            int p = (eff_start - 1) + static_cast<int>((static_cast<int64_t>(i) * (total_preds - 1)) / std::max(1, n_samp - 1));
            sample_set.insert(p);
        }
    }

    reset_slot(slot);
    const int lm_batch = 16; // 16 * 131072 * 4 = 8 MiB temporary logits buffer
    DeviceBuffer d_eval_logits;
    d_eval_logits.allocate(static_cast<size_t>(lm_batch) * V * sizeof(float));
    std::vector<float> h_logits(static_cast<size_t>(lm_batch) * V);

    double sum_nll = 0.0;
    int eval_cnt = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (int p0 = 0; p0 < N - 1; p0 += eff_chunk) {
        int p1 = std::min(N - 1, p0 + eff_chunk);
        int T = p1 - p0;
        std::vector<int32_t> chunk(token_ids.begin() + p0, token_ids.begin() + p1);
        // Run transformer body only (leaves final RMSNorm'd states in d_hidden_[0..T-1, H])
        (void)forward({{slot, p0, k, chunk}}, false, false, /*compute_logits=*/false);

        // Compute lm_head in lm_batch-row strips over predictions [p0 .. p1-1]
        int local_begin = std::max(0, (eff_start - 1) - p0);
        for (int lt = local_begin; lt < T; lt += lm_batch) {
            int m = std::min(lm_batch, T - lt);
            const hip_bfloat16* x_ptr = d_hidden_.as<hip_bfloat16>() + static_cast<size_t>(lt) * H;
            run_linear_to_f32(x_ptr, lm_head_w_, d_eval_logits.as<float>(), m, V, H);
            d_eval_logits.download(h_logits.data(), static_cast<size_t>(m) * V * sizeof(float), stream_);
            D2S_HIP_CHECK(hipStreamSynchronize(stream_));

            for (int r = 0; r < m; ++r) {
                int pred_pos = p0 + lt + r;
                int32_t target_id = token_ids[pred_pos + 1];
                const float* row = h_logits.data() + static_cast<size_t>(r) * V;
                float max_v = -1e38f;
                for (int v = 0; v < V; ++v) {
                    if (std::isfinite(row[v]) && row[v] > max_v) max_v = row[v];
                }
                double sum_exp = 0.0;
                for (int v = 0; v < V; ++v) {
                    if (std::isfinite(row[v])) sum_exp += std::exp(static_cast<double>(row[v] - max_v));
                }
                double lse = static_cast<double>(max_v) + std::log(std::max(sum_exp, 1e-30));
                double tgt = (target_id >= 0 && target_id < V && std::isfinite(row[target_id]))
                                 ? static_cast<double>(row[target_id]) : static_cast<double>(max_v - 50.0f);
                sum_nll += (lse - tgt);
                ++eval_cnt;

                if (sample_set.count(pred_pos)) {
                    res.sampled_positions.push_back(pred_pos);
                    res.sampled_logits.insert(res.sampled_logits.end(), row, row + V);
                }
            }
        }
    }

    res.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    res.num_tokens = N;
    res.eval_tokens = eval_cnt;
    res.mean_nll = (eval_cnt > 0) ? (sum_nll / eval_cnt) : 0.0;
    res.ppl = std::exp(res.mean_nll);
    return res;
}

// -----------------------------------------------------------------------------
// Multi-LoRA GPU Adapter Loading, Pointer Table Sync & Kernel Parity Verification
// -----------------------------------------------------------------------------

void Dory2ModelHip::sync_lora_pointer_tables() {
    destroy_decode_graphs();
    lora_num_slots_ = static_cast<int>(h_lora_ranks_.size());
    d_lora_ranks_.upload(h_lora_ranks_.data(), h_lora_ranks_.size() * sizeof(int32_t), stream_);
    d_lora_scales_.upload(h_lora_scales_.data(), h_lora_scales_.size() * sizeof(float), stream_);
    if (lora_max_rank_ > 0) {
        d_lora_mid_.ensure(static_cast<size_t>(opts_.max_batch_tokens) * lora_max_rank_ * sizeof(float));
    }

    auto sync_lw = [&](LinearWeight& w) {
        if (static_cast<int>(w.h_lora_a_ptrs.size()) < lora_num_slots_) {
            w.h_lora_a_ptrs.resize(static_cast<size_t>(lora_num_slots_), nullptr);
            w.h_lora_bt_ptrs.resize(static_cast<size_t>(lora_num_slots_), nullptr);
        }
        bool any = false;
        for (int i = 1; i < lora_num_slots_; ++i) {
            if (w.h_lora_a_ptrs[i] != nullptr && w.h_lora_bt_ptrs[i] != nullptr) {
                any = true;
                break;
            }
        }
        w.lora_has_any = any;
        if (any) {
            w.d_lora_a_ptrs.upload(w.h_lora_a_ptrs.data(), w.h_lora_a_ptrs.size() * sizeof(const hip_bfloat16*), stream_);
            w.d_lora_bt_ptrs.upload(w.h_lora_bt_ptrs.data(), w.h_lora_bt_ptrs.size() * sizeof(const hip_bfloat16*), stream_);
        }
    };

    for (auto& lw : layers_) {
        if (lw.type == LayerType::LinearAttention) {
            sync_lw(lw.in_proj_w);
            sync_lw(lw.out_proj_w);
        } else if (lw.type == LayerType::FullAttention) {
            sync_lw(lw.qkv_proj_w);
            sync_lw(lw.o_proj_w);
        } else {
            sync_lw(lw.up_proj_w);
            sync_lw(lw.down_proj_w);
        }
    }
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));
}

int Dory2ModelHip::load_synthetic_lora_adapter(const std::string& name, int rank,
                                               float alpha, uint64_t seed, float init_std) {
    if (name.empty() || rank <= 0 || rank > 64) {
        throw std::runtime_error("load_synthetic_lora_adapter: invalid name or rank (1..64)");
    }
    if (auto it = lora_name_to_id_.find(name); it != lora_name_to_id_.end()) {
        return it->second;
    }

    const int aid = static_cast<int>(h_lora_ranks_.size());
    h_lora_ranks_.push_back(rank);
    h_lora_scales_.push_back(alpha / static_cast<float>(rank));
    lora_max_rank_ = std::max(lora_max_rank_, rank);
    lora_name_to_id_[name] = aid;

    LoadedLoraStorage st;
    st.id = aid;
    st.name = name;
    st.rank = rank;
    st.scale = alpha / static_cast<float>(rank);

    auto splitmix64_host = [](uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    };
    uint64_t rng = seed ^ (static_cast<uint64_t>(aid) * 0x517cc1b727220a95ULL);
    auto fill_bf16 = [&](std::vector<hip_bfloat16>& buf, float scale) {
        for (size_t i = 0; i < buf.size(); ++i) {
            rng = splitmix64_host(rng);
            float u = (static_cast<float>(static_cast<int32_t>(rng >> 40) - 8388608)) * (1.0f / 8388608.0f);
            buf[i] = f32_to_bf16_host(u * scale);
        }
    };

    auto attach_proj = [&](LinearWeight& lw_w, int N, int K) {
        std::vector<hip_bfloat16> hA(static_cast<size_t>(rank) * K);
        std::vector<hip_bfloat16> hBT(static_cast<size_t>(rank) * N);
        fill_bf16(hA, init_std);
        fill_bf16(hBT, init_std);
        DeviceBuffer dA, dBT;
        dA.upload(hA.data(), hA.size() * sizeof(hip_bfloat16), stream_);
        dBT.upload(hBT.data(), hBT.size() * sizeof(hip_bfloat16), stream_);
        if (static_cast<int>(lw_w.h_lora_a_ptrs.size()) <= aid) {
            lw_w.h_lora_a_ptrs.resize(static_cast<size_t>(aid + 1), nullptr);
            lw_w.h_lora_bt_ptrs.resize(static_cast<size_t>(aid + 1), nullptr);
        }
        lw_w.h_lora_a_ptrs[aid] = dA.as<hip_bfloat16>();
        lw_w.h_lora_bt_ptrs[aid] = dBT.as<hip_bfloat16>();
        st.buffers.push_back(std::move(dA));
        st.buffers.push_back(std::move(dBT));
    };

    const int H = cfg_.hidden_size;
    const int in_proj_dim = cfg_.gdp_in_proj_dim();
    const int qkv_dim = (cfg_.num_attention_heads + 2 * cfg_.num_key_value_heads) * cfg_.head_dim;
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& lw = layers_[i];
        if (lw.type == LayerType::LinearAttention) {
            attach_proj(lw.in_proj_w, in_proj_dim, H);
            attach_proj(lw.out_proj_w, H, H);
        } else if (lw.type == LayerType::FullAttention) {
            attach_proj(lw.qkv_proj_w, qkv_dim, H);
            attach_proj(lw.o_proj_w, H, H);
        } else {
            attach_proj(lw.up_proj_w, cfg_.intermediate_size, H);
            attach_proj(lw.down_proj_w, H, cfg_.intermediate_size);
        }
    }

    lora_adapters_.push_back(std::move(st));
    sync_lora_pointer_tables();
    return aid;
}

int Dory2ModelHip::load_lora_adapter(const std::string& name, const std::string& path,
                                     int default_rank, float default_alpha) {
    if (name.empty()) throw std::runtime_error("load_lora_adapter: empty adapter name");
    if (auto it = lora_name_to_id_.find(name); it != lora_name_to_id_.end()) {
        return it->second;
    }

    int rank = default_rank;
    float alpha = default_alpha;

    // Support both direct .safetensors path and PEFT directory (containing adapter_model.safetensors + adapter_config.json)
    std::string st_path = path;
    std::string cfg_path;
    {
        std::string cand_st = path + "/adapter_model.safetensors";
        std::ifstream f_cand(cand_st, std::ios::binary);
        if (f_cand.good()) {
            st_path = cand_st;
            cfg_path = path + "/adapter_config.json";
        } else {
            auto slash = path.find_last_of('/');
            if (slash != std::string::npos) cfg_path = path.substr(0, slash) + "/adapter_config.json";
        }
    }
    if (!cfg_path.empty()) {
        std::ifstream cfs(cfg_path);
        if (cfs.good()) {
            std::string ctext((std::istreambuf_iterator<char>(cfs)), std::istreambuf_iterator<char>());
            auto cj = JsonParser::parse(ctext);
            if (cj.is_object()) {
                if (cj.contains("r")) rank = static_cast<int>(cj.at("r").as_int(rank));
                if (cj.contains("lora_alpha")) alpha = static_cast<float>(cj.at("lora_alpha").as_double(alpha));
            }
        }
    }

    SafetensorsStore st_file;
    st_file.open(st_path);

    // Infer rank from first lora_A tensor if present
    for (const auto& tname : st_file.tensor_names()) {
        if (tname.find("lora_A") != std::string::npos) {
            const auto& tv = st_file.get(tname);
            if (tv.shape.size() == 2) {
                rank = static_cast<int>(tv.shape[0]);
                break;
            }
        }
    }

    if (rank <= 0 || rank > 64 || !std::isfinite(alpha)) {
        throw std::runtime_error("Invalid LoRA rank or alpha (supported ranks: 1..64)");
    }
    const int aid = static_cast<int>(h_lora_ranks_.size());
    h_lora_ranks_.push_back(rank);
    h_lora_scales_.push_back(alpha / static_cast<float>(std::max(1, rank)));
    lora_max_rank_ = std::max(lora_max_rank_, rank);
    lora_name_to_id_[name] = aid;

    LoadedLoraStorage st;
    st.id = aid;
    st.name = name;
    st.rank = rank;
    st.scale = alpha / static_cast<float>(std::max(1, rank));

    auto to_bf16_vec = [](const TensorView& tv) {
        auto f = tensor_to_f32_host(tv);
        std::vector<hip_bfloat16> out(f.size());
        for (size_t i = 0; i < f.size(); ++i) out[i] = f32_to_bf16_host(f[i]);
        return out;
    };

    auto try_attach = [&](const std::string& key_stem, LinearWeight& lw_w, int N, int K) {
        std::string ka, kb;
        for (const auto& pfx : {std::string("base_model.model."), std::string("")}) {
            std::string cand_a = pfx + key_stem + ".lora_A.weight";
            std::string cand_b = pfx + key_stem + ".lora_B.weight";
            if (st_file.has(cand_a) && st_file.has(cand_b)) {
                ka = cand_a;
                kb = cand_b;
                break;
            }
        }
        if (ka.empty()) return;
        const auto& tvA = st_file.get(ka);
        const auto& tvB = st_file.get(kb);
        if (tvA.shape.size() != 2 || tvB.shape.size() != 2 ||
            static_cast<int>(tvA.shape[0]) != rank || static_cast<int>(tvA.shape[1]) != K ||
            static_cast<int>(tvB.shape[0]) != N || static_cast<int>(tvB.shape[1]) != rank) {
            throw std::runtime_error("Incompatible LoRA tensor shapes for " + key_stem);
        }
        auto hA = to_bf16_vec(tvA);
        auto hB_raw = to_bf16_vec(tvB); // [N, rank] -> transpose to B_T [rank, N]
        std::vector<hip_bfloat16> hBT(static_cast<size_t>(rank) * N);
        for (int n = 0; n < N; ++n) {
            for (int r = 0; r < rank; ++r) {
                hBT[static_cast<size_t>(r) * N + n] = hB_raw[static_cast<size_t>(n) * rank + r];
            }
        }
        DeviceBuffer dA, dBT;
        dA.upload(hA.data(), hA.size() * sizeof(hip_bfloat16), stream_);
        dBT.upload(hBT.data(), hBT.size() * sizeof(hip_bfloat16), stream_);
        if (static_cast<int>(lw_w.h_lora_a_ptrs.size()) <= aid) {
            lw_w.h_lora_a_ptrs.resize(static_cast<size_t>(aid + 1), nullptr);
            lw_w.h_lora_bt_ptrs.resize(static_cast<size_t>(aid + 1), nullptr);
        }
        lw_w.h_lora_a_ptrs[aid] = dA.as<hip_bfloat16>();
        lw_w.h_lora_bt_ptrs[aid] = dBT.as<hip_bfloat16>();
        st.buffers.push_back(std::move(dA));
        st.buffers.push_back(std::move(dBT));
    };

    const int H = cfg_.hidden_size;
    const int in_proj_dim = cfg_.gdp_in_proj_dim();
    const int qkv_dim = (cfg_.num_attention_heads + 2 * cfg_.num_key_value_heads) * cfg_.head_dim;
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& lw = layers_[i];
        std::string pfx = "model.layers." + std::to_string(i) + ".mixer.";
        if (lw.type == LayerType::LinearAttention) {
            try_attach(pfx + "in_proj", lw.in_proj_w, in_proj_dim, H);
            try_attach(pfx + "out_proj", lw.out_proj_w, H, H);
        } else if (lw.type == LayerType::FullAttention) {
            try_attach(pfx + "qkv_proj", lw.qkv_proj_w, qkv_dim, H);
            try_attach(pfx + "o_proj", lw.o_proj_w, H, H);
        } else {
            try_attach(pfx + "up_proj", lw.up_proj_w, cfg_.intermediate_size, H);
            try_attach(pfx + "down_proj", lw.down_proj_w, H, cfg_.intermediate_size);
        }
    }

    if (st.buffers.empty()) throw std::runtime_error("No compatible LoRA tensors in " + path);
    lora_adapters_.push_back(std::move(st));
    sync_lora_pointer_tables();
    return aid;
}

bool Dory2ModelHip::verify_multi_lora_kernel_parity() const {
    // Direct GPU vs CPU exact reference check for heterogeneous ranks {0(base), 8, 16, 32} in ONE batch!
    constexpr int T = 8;
    constexpr int K = 3072;
    constexpr int N = 3072;
    constexpr int kNumAdapters = 4; // 0 = base, 1 = r8, 2 = r16, 3 = r32
    constexpr int kMaxRank = 32;
    const int32_t h_ranks[kNumAdapters] = {0, 8, 16, 32};
    const float h_scales[kNumAdapters] = {0.0f, 2.0f, 1.5f, 0.5f};
    const int32_t h_tok_aids[T] = {0, 1, 2, 3, 2, 0, 3, 1};

    auto gen_val = [](size_t idx, float s) {
        uint64_t x = (idx + 1) * 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        return static_cast<float>(static_cast<int32_t>(x >> 40) - 8388608) * (s / 8388608.0f);
    };

    std::vector<hip_bfloat16> hX(T * K), hY_init(T * N);
    for (size_t i = 0; i < hX.size(); ++i) hX[i] = f32_to_bf16_host(gen_val(i, 0.5f));
    for (size_t i = 0; i < hY_init.size(); ++i) hY_init[i] = f32_to_bf16_host(gen_val(i + 7777, 1.0f));

    std::vector<std::vector<hip_bfloat16>> hA(kNumAdapters), hBT(kNumAdapters);
    std::vector<DeviceBuffer> dA_bufs(kNumAdapters), dBT_bufs(kNumAdapters);
    std::vector<const hip_bfloat16*> h_a_ptrs(kNumAdapters, nullptr), h_bt_ptrs(kNumAdapters, nullptr);

    for (int a = 1; a < kNumAdapters; ++a) {
        int r = h_ranks[a];
        hA[a].resize(static_cast<size_t>(r) * K);
        hBT[a].resize(static_cast<size_t>(r) * N);
        for (size_t i = 0; i < hA[a].size(); ++i) hA[a][i] = f32_to_bf16_host(gen_val(i + a * 1000000ULL, 0.1f));
        for (size_t i = 0; i < hBT[a].size(); ++i) hBT[a][i] = f32_to_bf16_host(gen_val(i + a * 2000000ULL, 0.1f));
        dA_bufs[a].upload(hA[a].data(), hA[a].size() * sizeof(hip_bfloat16), stream_);
        dBT_bufs[a].upload(hBT[a].data(), hBT[a].size() * sizeof(hip_bfloat16), stream_);
        h_a_ptrs[a] = dA_bufs[a].as<hip_bfloat16>();
        h_bt_ptrs[a] = dBT_bufs[a].as<hip_bfloat16>();
    }

    DeviceBuffer dX, dY, dMid, dAPtrs, dBTPtrs, dRanks, dScales, dTokAids;
    dX.upload(hX.data(), hX.size() * sizeof(hip_bfloat16), stream_);
    dY.upload(hY_init.data(), hY_init.size() * sizeof(hip_bfloat16), stream_);
    dMid.allocate(static_cast<size_t>(T) * kMaxRank * sizeof(float));
    dAPtrs.upload(h_a_ptrs.data(), h_a_ptrs.size() * sizeof(const hip_bfloat16*), stream_);
    dBTPtrs.upload(h_bt_ptrs.data(), h_bt_ptrs.size() * sizeof(const hip_bfloat16*), stream_);
    dRanks.upload(h_ranks, sizeof(h_ranks), stream_);
    dScales.upload(h_scales, sizeof(h_scales), stream_);
    dTokAids.upload(h_tok_aids, sizeof(h_tok_aids), stream_);

    launch_multi_lora_bgmv_bf16(dX.as<hip_bfloat16>(),
                                dAPtrs.as<const hip_bfloat16* const>(),
                                dBTPtrs.as<const hip_bfloat16* const>(),
                                dRanks.as<int32_t>(),
                                dScales.as<float>(),
                                dTokAids.as<int32_t>(),
                                dMid.as<float>(),
                                dY.as<hip_bfloat16>(),
                                T, N, K, kMaxRank, kNumAdapters, stream_);

    std::vector<hip_bfloat16> hY_gpu(T * N);
    dY.download(hY_gpu.data(), hY_gpu.size() * sizeof(hip_bfloat16), stream_);
    D2S_HIP_CHECK(hipStreamSynchronize(stream_));

    // Exact FP32 CPU reference
    auto hbf_to_f = [](hip_bfloat16 b) { return bf16_bits_to_f32(b.data); };
    float max_abs_err = 0.0f;
    for (int t = 0; t < T; ++t) {
        int a = h_tok_aids[t];
        if (a == 0) {
            for (int n = 0; n < N; ++n) {
                float diff = std::fabs(hbf_to_f(hY_gpu[t * N + n]) - hbf_to_f(hY_init[t * N + n]));
                max_abs_err = std::max(max_abs_err, diff);
            }
            continue;
        }
        int r = h_ranks[a];
        float sc = h_scales[a];
        std::vector<float> mid(r, 0.0f);
        for (int ri = 0; ri < r; ++ri) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(hbf_to_f(hX[t * K + k])) *
                       static_cast<double>(hbf_to_f(hA[a][ri * K + k]));
            }
            mid[ri] = static_cast<float>(acc) * sc;
        }
        for (int n = 0; n < N; ++n) {
            double delta = 0.0;
            for (int ri = 0; ri < r; ++ri) {
                delta += static_cast<double>(mid[ri]) *
                         static_cast<double>(hbf_to_f(hBT[a][ri * N + n]));
            }
            float ref = hbf_to_f(f32_to_bf16_host(hbf_to_f(hY_init[t * N + n]) + static_cast<float>(delta)));
            float got = hbf_to_f(hY_gpu[t * N + n]);
            max_abs_err = std::max(max_abs_err, std::fabs(got - ref));
        }
    }
    std::printf("[verify-lora] bgmv_kernel_cpu_vs_gpu (mixed r=0/8/16/32, T=%d, N=%d, K=%d): max_abs_err=%.6f %s\n",
                T, N, K, max_abs_err, (max_abs_err <= 1e-2f) ? "PASS" : "FAIL");
    return max_abs_err <= 1e-2f;
}

} // namespace d2s

#endif // D2S_USE_HIP
