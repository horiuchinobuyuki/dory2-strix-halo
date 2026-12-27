#include "d2s/hip_runtime.hpp"
#include "d2s/kernels_hip.hpp"
#include "d2s/train_blas.hpp"
#include "d2s/train_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if D2S_USE_HIP

using namespace d2s;

namespace {

static std::mt19937_64 g_rng(20261227ULL);

static inline float bf2f(hip_bfloat16 v) {
    uint32_t u = static_cast<uint32_t>(v.data) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline hip_bfloat16 f2bf(float f) {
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

static std::vector<float> rand_f32(size_t n, float scale = 0.5f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(g_rng);
    return v;
}

static std::vector<hip_bfloat16> to_bf16(const std::vector<float>& f) {
    std::vector<hip_bfloat16> b(f.size());
    for (size_t i = 0; i < f.size(); ++i) b[i] = f2bf(f[i]);
    return b;
}

static std::vector<float> from_bf16(const std::vector<hip_bfloat16>& b) {
    std::vector<float> f(b.size());
    for (size_t i = 0; i < b.size(); ++i) f[i] = bf2f(b[i]);
    return f;
}

static double dot_bf16(const std::vector<hip_bfloat16>& a, const std::vector<float>& w) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += static_cast<double>(bf2f(a[i])) * w[i];
    return s;
}

struct CheckStats {
    double cos_sim = 0.0;
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    bool passed = false;
};

static CheckStats compare_vecs(const std::vector<double>& ana, const std::vector<double>& num,
                               double min_cos = 0.995, double max_rel = 0.08) {
    double dot = 0.0, na = 0.0, nn = 0.0, diff2 = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < ana.size(); ++i) {
        dot += ana[i] * num[i];
        na += ana[i] * ana[i];
        nn += num[i] * num[i];
        double d = std::abs(ana[i] - num[i]);
        diff2 += d * d;
        max_abs = std::max(max_abs, d);
    }
    CheckStats st;
    st.cos_sim = (na > 0 && nn > 0) ? (dot / (std::sqrt(na) * std::sqrt(nn))) : 1.0;
    st.max_abs = max_abs;
    st.rel_l2 = (nn > 0) ? (std::sqrt(diff2) / std::sqrt(nn)) : std::sqrt(diff2);
    st.passed = (st.cos_sim >= min_cos && st.rel_l2 <= max_rel);
    return st;
}

static bool report(const char* name, const CheckStats& st) {
    std::printf("  [%-38s] cos=%.6f  rel_l2=%.5f  max_abs=%.5f  %s\n",
                name, st.cos_sim, st.rel_l2, st.max_abs, st.passed ? "PASS" : "FAIL");
    return st.passed;
}

// =============================================================================
// 1. Chunked CE + KL Loss Gradcheck
// =============================================================================
static bool check_ce_kl_loss(hipStream_t stream) {
    constexpr int C = 4, V = 1024;
    auto h_logits_f = rand_f32(C * V, 1.5f);
    auto h_ref_f = rand_f32(C * V, 1.5f);
    auto h_logits = to_bf16(h_logits_f);
    auto h_ref = to_bf16(h_ref_f);
    std::vector<int32_t> h_tgts = {17, 513, -100, 999};
    std::vector<float> h_tw = {1.0f / 3.0f, 1.0f / 3.0f, 0.0f, 1.0f / 3.0f};
    const float kl_w = 0.2f / 3.0f;

    DeviceBuffer d_l, d_r, d_t, d_w, d_lp, d_kl;
    d_t.upload(h_tgts.data(), h_tgts.size() * sizeof(int32_t), stream);
    d_w.upload(h_tw.data(), h_tw.size() * sizeof(float), stream);
    d_r.upload(h_ref.data(), h_ref.size() * sizeof(hip_bfloat16), stream);
    d_lp.allocate(C * sizeof(float));
    d_kl.allocate(C * sizeof(float));

    auto eval_loss = [&](const std::vector<hip_bfloat16>& l_in, bool do_kl) -> double {
        d_l.upload(l_in.data(), l_in.size() * sizeof(hip_bfloat16), stream);
        launch_train_ce_kl_bwd_bf16(d_l.as<hip_bfloat16>(), do_kl ? d_r.as<hip_bfloat16>() : nullptr,
                                    d_t.as<int32_t>(), d_w.as<float>(),
                                    d_lp.as<float>(), d_kl.as<float>(),
                                    C, V, do_kl ? kl_w : 0.0f, false, stream);
        std::vector<float> lp(C), kl(C);
        d_lp.download(lp.data(), C * sizeof(float), stream);
        d_kl.download(kl.data(), C * sizeof(float), stream);
        D2S_HIP_CHECK(hipStreamSynchronize(stream));
        double tot = 0.0;
        for (int i = 0; i < C; ++i) {
            if (h_tgts[i] >= 0) {
                tot += -static_cast<double>(lp[i]) * h_tw[i];
                if (do_kl) tot += static_cast<double>(kl[i]) * kl_w;
            }
        }
        return tot;
    };

    bool ok = true;
    for (int mode = 0; mode < 2; ++mode) {
        bool do_kl = (mode == 1);
        d_l.upload(h_logits.data(), h_logits.size() * sizeof(hip_bfloat16), stream);
        launch_train_ce_kl_bwd_bf16(d_l.as<hip_bfloat16>(), do_kl ? d_r.as<hip_bfloat16>() : nullptr,
                                    d_t.as<int32_t>(), d_w.as<float>(),
                                    d_lp.as<float>(), d_kl.as<float>(),
                                    C, V, do_kl ? kl_w : 0.0f, true, stream);
        std::vector<hip_bfloat16> h_grad(C * V);
        d_l.download(h_grad.data(), h_grad.size() * sizeof(hip_bfloat16), stream);
        D2S_HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<double> ana, num;
        const float eps = 0.05f; // BF16-safe finite diff step
        int probes[] = {17, 18, 50, V + 513, V + 514, 2 * V + 10, 3 * V + 999, 3 * V + 0};
        for (int idx : probes) {
            ana.push_back(bf2f(h_grad[idx]));
            auto lp = h_logits; lp[idx] = f2bf(bf2f(h_logits[idx]) + eps);
            auto lm = h_logits; lm[idx] = f2bf(bf2f(h_logits[idx]) - eps);
            double actual_2eps = bf2f(lp[idx]) - bf2f(lm[idx]);
            num.push_back((eval_loss(lp, do_kl) - eval_loss(lm, do_kl)) / actual_2eps);
        }
        ok &= report(do_kl ? "chunked_ce_kl_bwd_bf16 (CE+KL)" : "chunked_ce_bwd_vec8_bf16 (CE)",
                     compare_vecs(ana, num, 0.999, 0.03));
    }
    return ok;
}

// =============================================================================
// 2. RMSNorm + Loop FiLM Backward Gradcheck
// =============================================================================
static bool check_rmsnorm_film(hipStream_t stream) {
    constexpr int T = 4, H = 3072, R = 256;
    const int stride = 3 * H + R;
    auto h_x = to_bf16(rand_f32(T * H, 1.0f));
    auto h_w = to_bf16(rand_f32(H, 1.0f));
    auto h_tbl = rand_f32(2 * stride, 1.0f);
    auto h_dy_f = rand_f32(T * H, 1.0f);
    auto h_dy = to_bf16(h_dy_f);
    std::vector<int32_t> h_rows(T, 1);

    DeviceBuffer d_x, d_w, d_tbl, d_rows, d_out, d_dy, d_dx;
    d_w.upload(h_w.data(), h_w.size() * sizeof(hip_bfloat16), stream);
    d_tbl.upload(h_tbl.data(), h_tbl.size() * sizeof(float), stream);
    d_rows.upload(h_rows.data(), h_rows.size() * sizeof(int32_t), stream);
    d_dy.upload(h_dy.data(), h_dy.size() * sizeof(hip_bfloat16), stream);
    d_out.allocate(T * H * sizeof(hip_bfloat16));
    d_dx.allocate(T * H * sizeof(hip_bfloat16));

    auto eval_f = [&](const std::vector<hip_bfloat16>& xin) -> double {
        d_x.upload(xin.data(), xin.size() * sizeof(hip_bfloat16), stream);
        launch_rmsnorm_film_bf16(d_x.as<hip_bfloat16>(), d_w.as<hip_bfloat16>(),
                                 d_tbl.as<float>(), d_rows.as<int32_t>(),
                                 d_out.as<hip_bfloat16>(), T, H, stride, 1e-5f, stream);
        std::vector<hip_bfloat16> ho(T * H);
        d_out.download(ho.data(), ho.size() * sizeof(hip_bfloat16), stream);
        D2S_HIP_CHECK(hipStreamSynchronize(stream));
        return dot_bf16(ho, from_bf16(h_dy));
    };

    d_x.upload(h_x.data(), h_x.size() * sizeof(hip_bfloat16), stream);
    launch_train_rmsnorm_film_bwd_bf16(d_dy.as<hip_bfloat16>(), d_x.as<hip_bfloat16>(),
                                       d_w.as<hip_bfloat16>(), d_tbl.as<float>(), 1, stride,
                                       d_dx.as<hip_bfloat16>(), T, H, 1e-5f, false, stream);
    std::vector<hip_bfloat16> h_dx(T * H);
    d_dx.download(h_dx.data(), h_dx.size() * sizeof(hip_bfloat16), stream);
    D2S_HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<double> ana, num;
    const float eps = 0.05f;
    for (int i = 0; i < 16; ++i) {
        int idx = (i * 571) % (T * H);
        ana.push_back(bf2f(h_dx[idx]));
        auto xp = h_x; xp[idx] = f2bf(bf2f(h_x[idx]) + eps);
        auto xm = h_x; xm[idx] = f2bf(bf2f(h_x[idx]) - eps);
        double d2 = bf2f(xp[idx]) - bf2f(xm[idx]);
        num.push_back((eval_f(xp) - eval_f(xm)) / d2);
    }
    return report("rmsnorm_film_bwd_bf16", compare_vecs(ana, num, 0.995, 0.08));
}

// =============================================================================
// 3. Loop Entry Seam & State Update + Exit Seam Gradchecks
// =============================================================================
static bool check_loop_seams(hipStream_t stream) {
    constexpr int T = 4, H = 512;
    auto h_st = to_bf16(rand_f32(T * H, 1.0f));
    auto h_ih = to_bf16(rand_f32(T * H, 1.0f));
    auto h_enw = to_bf16(rand_f32(H, 1.0f));
    auto h_stbl = rand_f32(2 * 4 * H, 0.8f);
    auto h_dx = to_bf16(rand_f32(T * H, 1.0f));
    auto h_dlp = to_bf16(rand_f32(T * H, 1.0f));

    DeviceBuffer d_st, d_ih, d_enw, d_stbl, d_li, d_xo, d_dx, d_dlp, d_dst, d_dih;
    d_enw.upload(h_enw.data(), h_enw.size() * sizeof(hip_bfloat16), stream);
    d_stbl.upload(h_stbl.data(), h_stbl.size() * sizeof(float), stream);
    d_dx.upload(h_dx.data(), h_dx.size() * sizeof(hip_bfloat16), stream);
    d_dlp.upload(h_dlp.data(), h_dlp.size() * sizeof(hip_bfloat16), stream);
    d_li.allocate(T * H * sizeof(hip_bfloat16));
    d_xo.allocate(T * H * sizeof(hip_bfloat16));
    d_dst.allocate(T * H * sizeof(hip_bfloat16));
    d_dih.allocate(T * H * sizeof(hip_bfloat16));

    bool ok = true;
    // Loop Entry Seam (loop=1)
    {
        auto eval_f = [&](const std::vector<hip_bfloat16>& st, const std::vector<hip_bfloat16>& ih) -> double {
            d_st.upload(st.data(), st.size() * sizeof(hip_bfloat16), stream);
            d_ih.upload(ih.data(), ih.size() * sizeof(hip_bfloat16), stream);
            launch_train_loop_entry_seam_fwd_bf16(d_st.as<hip_bfloat16>(), d_ih.as<hip_bfloat16>(),
                                                  d_enw.as<hip_bfloat16>(), d_stbl.as<float>(), 1,
                                                  d_li.as<hip_bfloat16>(), d_xo.as<hip_bfloat16>(),
                                                  T, H, 1e-5f, 1, stream);
            std::vector<hip_bfloat16> hli(T * H), hxo(T * H);
            d_li.download(hli.data(), hli.size() * sizeof(hip_bfloat16), stream);
            d_xo.download(hxo.data(), hxo.size() * sizeof(hip_bfloat16), stream);
            D2S_HIP_CHECK(hipStreamSynchronize(stream));
            return dot_bf16(hxo, from_bf16(h_dx)) + dot_bf16(hli, from_bf16(h_dlp));
        };

        d_st.upload(h_st.data(), h_st.size() * sizeof(hip_bfloat16), stream);
        d_ih.upload(h_ih.data(), h_ih.size() * sizeof(hip_bfloat16), stream);
        launch_train_loop_entry_seam_fwd_bf16(d_st.as<hip_bfloat16>(), d_ih.as<hip_bfloat16>(),
                                              d_enw.as<hip_bfloat16>(), d_stbl.as<float>(), 1,
                                              d_li.as<hip_bfloat16>(), d_xo.as<hip_bfloat16>(),
                                              T, H, 1e-5f, 1, stream);
        d_dst.zero(stream);
        d_dih.zero(stream);
        launch_train_loop_entry_seam_bwd_bf16(d_dx.as<hip_bfloat16>(), d_dlp.as<hip_bfloat16>(),
                                              d_li.as<hip_bfloat16>(), d_enw.as<hip_bfloat16>(),
                                              d_stbl.as<float>(), 1,
                                              d_dst.as<hip_bfloat16>(), d_dih.as<hip_bfloat16>(),
                                              T, H, 1e-5f, 1, stream);
        std::vector<hip_bfloat16> h_dst(T * H), h_dih(T * H);
        d_dst.download(h_dst.data(), h_dst.size() * sizeof(hip_bfloat16), stream);
        d_dih.download(h_dih.data(), h_dih.size() * sizeof(hip_bfloat16), stream);
        D2S_HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<double> ana, num;
        const float eps = 0.05f;
        for (int i = 0; i < 12; ++i) {
            int idx = (i * 173) % (T * H);
            ana.push_back(bf2f(h_dst[idx]));
            auto sp = h_st; sp[idx] = f2bf(bf2f(h_st[idx]) + eps);
            auto sm = h_st; sm[idx] = f2bf(bf2f(h_st[idx]) - eps);
            num.push_back((eval_f(sp, h_ih) - eval_f(sm, h_ih)) /
                          (bf2f(sp[idx]) - bf2f(sm[idx])));

            ana.push_back(bf2f(h_dih[idx]));
            auto ip = h_ih; ip[idx] = f2bf(bf2f(h_ih[idx]) + eps);
            auto im = h_ih; im[idx] = f2bf(bf2f(h_ih[idx]) - eps);
            num.push_back((eval_f(h_st, ip) - eval_f(h_st, im)) /
                          (bf2f(ip[idx]) - bf2f(im[idx])));
        }
        ok &= report("loop_entry_seam_bwd_bf16 (loop=1)", compare_vecs(ana, num, 0.995, 0.08));
    }

    // State Update + Exit Seam
    {
        auto h_x = to_bf16(rand_f32(T * H, 1.0f));
        auto h_lg = to_bf16(rand_f32(T * H, 1.0f));
        auto h_ba = to_bf16(rand_f32(H, 1.0f));
        auto h_dso = to_bf16(rand_f32(T * H, 1.0f));

        DeviceBuffer d_x, d_lg, d_ba, d_so, d_dso, d_dxo, d_dsti, d_dlg;
        d_ba.upload(h_ba.data(), h_ba.size() * sizeof(hip_bfloat16), stream);
        d_dso.upload(h_dso.data(), h_dso.size() * sizeof(hip_bfloat16), stream);
        d_so.allocate(T * H * sizeof(hip_bfloat16));
        d_dxo.allocate(T * H * sizeof(hip_bfloat16));
        d_dsti.allocate(T * H * sizeof(hip_bfloat16));
        d_dlg.allocate(T * H * sizeof(hip_bfloat16));

        auto eval_f = [&](const std::vector<hip_bfloat16>& st,
                          const std::vector<hip_bfloat16>& x,
                          const std::vector<hip_bfloat16>& lg) -> double {
            d_st.upload(st.data(), st.size() * sizeof(hip_bfloat16), stream);
            d_x.upload(x.data(), x.size() * sizeof(hip_bfloat16), stream);
            d_lg.upload(lg.data(), lg.size() * sizeof(hip_bfloat16), stream);
            launch_train_state_update_exit_fwd_bf16(d_st.as<hip_bfloat16>(), d_x.as<hip_bfloat16>(),
                                                    d_lg.as<hip_bfloat16>(), d_ba.as<hip_bfloat16>(),
                                                    d_stbl.as<float>(), 1, d_so.as<hip_bfloat16>(),
                                                    T, H, stream);
            std::vector<hip_bfloat16> hso(T * H);
            d_so.download(hso.data(), hso.size() * sizeof(hip_bfloat16), stream);
            D2S_HIP_CHECK(hipStreamSynchronize(stream));
            return dot_bf16(hso, from_bf16(h_dso));
        };

        d_st.upload(h_st.data(), h_st.size() * sizeof(hip_bfloat16), stream);
        d_x.upload(h_x.data(), h_x.size() * sizeof(hip_bfloat16), stream);
        d_lg.upload(h_lg.data(), h_lg.size() * sizeof(hip_bfloat16), stream);
        launch_train_state_update_exit_bwd_bf16(d_dso.as<hip_bfloat16>(), d_st.as<hip_bfloat16>(),
                                                d_x.as<hip_bfloat16>(), d_lg.as<hip_bfloat16>(),
                                                d_ba.as<hip_bfloat16>(), d_stbl.as<float>(), 1,
                                                d_dxo.as<hip_bfloat16>(), d_dsti.as<hip_bfloat16>(),
                                                d_dlg.as<hip_bfloat16>(), T, H, stream);
        std::vector<hip_bfloat16> h_dxo(T * H), h_dsti(T * H), h_dlg(T * H);
        d_dxo.download(h_dxo.data(), h_dxo.size() * sizeof(hip_bfloat16), stream);
        d_dsti.download(h_dsti.data(), h_dsti.size() * sizeof(hip_bfloat16), stream);
        d_dlg.download(h_dlg.data(), h_dlg.size() * sizeof(hip_bfloat16), stream);
        D2S_HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<double> ana, num;
        const float eps = 0.05f;
        for (int i = 0; i < 12; ++i) {
            int idx = (i * 197) % (T * H);
            ana.push_back(bf2f(h_dxo[idx]));
            auto xp = h_x; xp[idx] = f2bf(bf2f(h_x[idx]) + eps);
            auto xm = h_x; xm[idx] = f2bf(bf2f(h_x[idx]) - eps);
            num.push_back((eval_f(h_st, xp, h_lg) - eval_f(h_st, xm, h_lg)) /
                          (bf2f(xp[idx]) - bf2f(xm[idx])));

            ana.push_back(bf2f(h_dsti[idx]));
            auto sp = h_st; sp[idx] = f2bf(bf2f(h_st[idx]) + eps);
            auto sm = h_st; sm[idx] = f2bf(bf2f(h_st[idx]) - eps);
            num.push_back((eval_f(sp, h_x, h_lg) - eval_f(sm, h_x, h_lg)) /
                          (bf2f(sp[idx]) - bf2f(sm[idx])));

            ana.push_back(bf2f(h_dlg[idx]));
            auto lp = h_lg; lp[idx] = f2bf(bf2f(h_lg[idx]) + eps);
            auto lm = h_lg; lm[idx] = f2bf(bf2f(h_lg[idx]) - eps);
            num.push_back((eval_f(h_st, h_x, lp) - eval_f(h_st, h_x, lm)) /
                          (bf2f(lp[idx]) - bf2f(lm[idx])));
        }
        ok &= report("state_update_exit_bwd_bf16", compare_vecs(ana, num, 0.998, 0.05));
    }
    return ok;
}

// =============================================================================
// 4. NoPE 3:1 GQA Causal FlashAttention-2 Forward & Zero-Atomic Backward
//    Verified against exact FP64 CPU reference (zero BF16 finite-diff ULP noise!)
// =============================================================================
static bool check_nope_gqa_fa2(hipStream_t stream) {
    constexpr int B = 2, S = 40, H_q = 24, H_kv = 8, D = 128;
    constexpr int M = B * S;
    constexpr int qkv_stride = (H_q + 2 * H_kv) * D; // 5120
    auto h_qkv = to_bf16(rand_f32(static_cast<size_t>(M) * qkv_stride, 0.4f));
    auto h_dO = to_bf16(rand_f32(static_cast<size_t>(M) * H_q * D, 0.4f));

    std::vector<int32_t> h_doc_ids(M);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < S; ++t) h_doc_ids[b * S + t] = (t < 20) ? 0 : 1;
    }

    DeviceBuffer d_qkv, d_O, d_dO, d_LSE, d_Dvec, d_dqkv, d_doc;
    d_qkv.upload(h_qkv.data(), h_qkv.size() * sizeof(hip_bfloat16), stream);
    d_dO.upload(h_dO.data(), h_dO.size() * sizeof(hip_bfloat16), stream);
    d_doc.upload(h_doc_ids.data(), h_doc_ids.size() * sizeof(int32_t), stream);
    d_O.allocate(static_cast<size_t>(M) * H_q * D * sizeof(hip_bfloat16));
    d_LSE.allocate(static_cast<size_t>(M) * H_q * sizeof(float));
    d_Dvec.allocate(static_cast<size_t>(M) * H_q * sizeof(float));
    d_dqkv.allocate(static_cast<size_t>(M) * qkv_stride * sizeof(hip_bfloat16));

    launch_train_nope_gqa_fa2_fwd_bf16(d_qkv.as<hip_bfloat16>(), qkv_stride,
                                       d_O.as<hip_bfloat16>(), d_LSE.as<float>(),
                                       d_doc.as<int32_t>(), B, S, H_q, H_kv, stream);
    launch_train_nope_gqa_fa2_bwd_bf16(d_qkv.as<hip_bfloat16>(), qkv_stride,
                                       d_O.as<hip_bfloat16>(), d_dO.as<hip_bfloat16>(),
                                       d_LSE.as<float>(), d_Dvec.as<float>(),
                                       d_dqkv.as<hip_bfloat16>(), d_doc.as<int32_t>(),
                                       B, S, H_q, H_kv, stream);
    std::vector<hip_bfloat16> h_O(static_cast<size_t>(M) * H_q * D);
    std::vector<hip_bfloat16> h_dqkv(static_cast<size_t>(M) * qkv_stride);
    d_O.download(h_O.data(), h_O.size() * sizeof(hip_bfloat16), stream);
    d_dqkv.download(h_dqkv.data(), h_dqkv.size() * sizeof(hip_bfloat16), stream);
    D2S_HIP_CHECK(hipStreamSynchronize(stream));

    // Exact FP64 CPU Reference (Forward + Backward)
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    std::vector<double> ref_O(static_cast<size_t>(M) * H_q * D, 0.0);
    std::vector<double> ref_dqkv(static_cast<size_t>(M) * qkv_stride, 0.0);
    const int grp = H_q / H_kv;

    for (int b = 0; b < B; ++b) {
        size_t sbase = static_cast<size_t>(b) * S;
        for (int h = 0; h < H_q; ++h) {
            int kvh = h / grp;
            int qcol = h * D;
            int kcol = H_q * D + kvh * D;
            int vcol = (H_q + H_kv) * D + kvh * D;
            std::vector<double> P(static_cast<size_t>(S) * S, 0.0);
            for (int q = 0; q < S; ++q) {
                double mx = -1e30;
                std::vector<double> sc(S, -1e30);
                for (int k = 0; k <= q; ++k) {
                    if (h_doc_ids[sbase + q] != h_doc_ids[sbase + k]) continue;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += static_cast<double>(bf2f(h_qkv[(sbase + q) * qkv_stride + qcol + d])) *
                               static_cast<double>(bf2f(h_qkv[(sbase + k) * qkv_stride + kcol + d]));
                    }
                    sc[k] = dot * scale;
                    mx = std::max(mx, sc[k]);
                }
                double sm = 0.0;
                for (int k = 0; k <= q; ++k) {
                    if (sc[k] > -1e29) { P[q * S + k] = std::exp(sc[k] - mx); sm += P[q * S + k]; }
                }
                for (int k = 0; k <= q; ++k) P[q * S + k] /= sm;
                for (int d = 0; d < D; ++d) {
                    double ov = 0.0;
                    for (int k = 0; k <= q; ++k) {
                        ov += P[q * S + k] * static_cast<double>(bf2f(h_qkv[(sbase + k) * qkv_stride + vcol + d]));
                    }
                    ref_O[((sbase + q) * H_q + h) * D + d] = ov;
                }
                // Backward
                double dvec = 0.0;
                for (int d = 0; d < D; ++d) {
                    dvec += ref_O[((sbase + q) * H_q + h) * D + d] *
                            static_cast<double>(bf2f(h_dO[((sbase + q) * H_q + h) * D + d]));
                }
                for (int k = 0; k <= q; ++k) {
                    double p = P[q * S + k];
                    if (p == 0.0) continue;
                    double dp = 0.0;
                    for (int d = 0; d < D; ++d) {
                        double dov = static_cast<double>(bf2f(h_dO[((sbase + q) * H_q + h) * D + d]));
                        double vv = static_cast<double>(bf2f(h_qkv[(sbase + k) * qkv_stride + vcol + d]));
                        dp += dov * vv;
                        ref_dqkv[(sbase + k) * qkv_stride + vcol + d] += p * dov;
                    }
                    double ds = p * (dp - dvec) * scale;
                    for (int d = 0; d < D; ++d) {
                        double qv = static_cast<double>(bf2f(h_qkv[(sbase + q) * qkv_stride + qcol + d]));
                        double kv = static_cast<double>(bf2f(h_qkv[(sbase + k) * qkv_stride + kcol + d]));
                        ref_dqkv[(sbase + q) * qkv_stride + qcol + d] += ds * kv;
                        ref_dqkv[(sbase + k) * qkv_stride + kcol + d] += ds * qv;
                    }
                }
            }
        }
    }

    auto check_slice = [&](const char* label, const std::vector<hip_bfloat16>& gpu_v,
                           const std::vector<double>& ref_v, int stride, int col0, int ncols) -> bool {
        std::vector<double> a, r;
        a.reserve(static_cast<size_t>(M) * ncols);
        r.reserve(static_cast<size_t>(M) * ncols);
        for (int t = 0; t < M; ++t) {
            for (int c = 0; c < ncols; ++c) {
                size_t idx = static_cast<size_t>(t) * stride + col0 + c;
                a.push_back(static_cast<double>(bf2f(gpu_v[idx])));
                r.push_back(ref_v[idx]);
            }
        }
        return report(label, compare_vecs(a, r, 0.999, 0.03));
    };

    bool ok = true;
    ok &= check_slice("nope_gqa_fa2_fwd O  (vs FP64 ref)", h_O, ref_O, H_q * D, 0, H_q * D);
    ok &= check_slice("nope_gqa_fa2_bwd dQ (vs FP64 ref)", h_dqkv, ref_dqkv, qkv_stride, 0, H_q * D);
    ok &= check_slice("nope_gqa_fa2_bwd dK (vs FP64 ref)", h_dqkv, ref_dqkv, qkv_stride, H_q * D, H_kv * D);
    ok &= check_slice("nope_gqa_fa2_bwd dV (vs FP64 ref)", h_dqkv, ref_dqkv, qkv_stride, (H_q + H_kv) * D, H_kv * D);
    return ok;
}

// =============================================================================
// 5. GDP Causal Conv1d+SiLU, Gated Group RMSNorm & GDP Core (m=3) Gradchecks
// =============================================================================
static bool check_gdp_all(hipStream_t stream) {
    bool ok = true;

    // 5a. GDP Conv1d + SiLU (with doc_ids)
    {
        constexpr int B = 2, S = 24, conv_dim = 256, in_stride = 384, col_off = 64;
        constexpr int M = B * S;
        auto h_ip = to_bf16(rand_f32(M * in_stride, 0.6f));
        auto h_cw = to_bf16(rand_f32(conv_dim * 4, 0.5f));
        auto h_dco = to_bf16(rand_f32(M * conv_dim, 0.6f));
        std::vector<int32_t> h_doc(M);
        for (int b = 0; b < B; ++b)
            for (int t = 0; t < S; ++t) h_doc[b * S + t] = (t < 12) ? 0 : 1;

        DeviceBuffer d_ip, d_cw, d_co, d_dco, d_dip, d_doc;
        d_cw.upload(h_cw.data(), h_cw.size() * sizeof(hip_bfloat16), stream);
        d_dco.upload(h_dco.data(), h_dco.size() * sizeof(hip_bfloat16), stream);
        d_doc.upload(h_doc.data(), h_doc.size() * sizeof(int32_t), stream);
        d_co.allocate(M * conv_dim * sizeof(hip_bfloat16));
        d_dip.allocate(M * in_stride * sizeof(hip_bfloat16));

        auto eval_f = [&](const std::vector<hip_bfloat16>& ip_in) -> double {
            d_ip.upload(ip_in.data(), ip_in.size() * sizeof(hip_bfloat16), stream);
            launch_train_gdp_conv1d_silu_fwd_bf16(d_ip.as<hip_bfloat16>(), in_stride, col_off,
                                                  d_cw.as<hip_bfloat16>(), d_co.as<hip_bfloat16>(),
                                                  d_doc.as<int32_t>(), B, S, conv_dim, stream);
            std::vector<hip_bfloat16> hco(M * conv_dim);
            d_co.download(hco.data(), hco.size() * sizeof(hip_bfloat16), stream);
            D2S_HIP_CHECK(hipStreamSynchronize(stream));
            return dot_bf16(hco, from_bf16(h_dco));
        };

        d_ip.upload(h_ip.data(), h_ip.size() * sizeof(hip_bfloat16), stream);
        d_dip.zero(stream);
        launch_train_gdp_conv1d_silu_bwd_bf16(d_dco.as<hip_bfloat16>(), d_ip.as<hip_bfloat16>(),
                                              in_stride, col_off, d_cw.as<hip_bfloat16>(),
                                              d_dip.as<hip_bfloat16>(), d_doc.as<int32_t>(),
                                              B, S, conv_dim, stream);
        std::vector<hip_bfloat16> h_dip(M * in_stride);
        d_dip.download(h_dip.data(), h_dip.size() * sizeof(hip_bfloat16), stream);
        D2S_HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<double> ana, num;
        const float eps = 0.05f;
        for (int i = 0; i < 16; ++i) {
            int tok = (i * 5 + 1) % M;
            int c = (i * 37 + 3) % conv_dim;
            size_t idx = static_cast<size_t>(tok) * in_stride + col_off + c;
            ana.push_back(bf2f(h_dip[idx]));
            auto pp = h_ip; pp[idx] = f2bf(bf2f(h_ip[idx]) + eps);
            auto pm = h_ip; pm[idx] = f2bf(bf2f(h_ip[idx]) - eps);
            num.push_back((eval_f(pp) - eval_f(pm)) /
                          (bf2f(pp[idx]) - bf2f(pm[idx])));
        }
        ok &= report("gdp_conv1d_silu_bwd_bf16 (doc_ids)", compare_vecs(ana, num, 0.998, 0.05));
    }

    // 5b. GDP Gated Group RMSNorm (group_size=384)
    {
        constexpr int T = 4, vdim = 3072, gsz = 384, in_stride = 14720;
        auto h_x = to_bf16(rand_f32(T * vdim, 0.8f));
        auto h_ip = to_bf16(rand_f32(T * in_stride, 0.8f));
        auto h_w = to_bf16(rand_f32(vdim, 1.0f));
        auto h_do = to_bf16(rand_f32(T * vdim, 0.8f));

        DeviceBuffer d_x, d_ip, d_w, d_out, d_do, d_dx, d_dip;
        d_w.upload(h_w.data(), h_w.size() * sizeof(hip_bfloat16), stream);
        d_do.upload(h_do.data(), h_do.size() * sizeof(hip_bfloat16), stream);
        d_out.allocate(T * vdim * sizeof(hip_bfloat16));
        d_dx.allocate(T * vdim * sizeof(hip_bfloat16));
        d_dip.allocate(T * in_stride * sizeof(hip_bfloat16));

        auto eval_f = [&](const std::vector<hip_bfloat16>& x_in,
                          const std::vector<hip_bfloat16>& ip_in) -> double {
            d_x.upload(x_in.data(), x_in.size() * sizeof(hip_bfloat16), stream);
            d_ip.upload(ip_in.data(), ip_in.size() * sizeof(hip_bfloat16), stream);
            launch_gdp_gated_group_rmsnorm(d_x.as<hip_bfloat16>(), d_ip.as<hip_bfloat16>(),
                                           in_stride, d_w.as<hip_bfloat16>(),
                                           d_out.as<hip_bfloat16>(), T, vdim, gsz, 1e-5f, stream);
            std::vector<hip_bfloat16> ho(T * vdim);
            d_out.download(ho.data(), ho.size() * sizeof(hip_bfloat16), stream);
            D2S_HIP_CHECK(hipStreamSynchronize(stream));
            return dot_bf16(ho, from_bf16(h_do));
        };

        d_x.upload(h_x.data(), h_x.size() * sizeof(hip_bfloat16), stream);
        d_ip.upload(h_ip.data(), h_ip.size() * sizeof(hip_bfloat16), stream);
        d_dip.zero(stream);
        launch_train_gdp_gated_group_rmsnorm_bwd_bf16(
            d_do.as<hip_bfloat16>(), d_x.as<hip_bfloat16>(), d_ip.as<hip_bfloat16>(),
            in_stride, d_w.as<hip_bfloat16>(), d_dx.as<hip_bfloat16>(),
            d_dip.as<hip_bfloat16>(), T, vdim, gsz, 1e-5f, stream);
        std::vector<hip_bfloat16> h_dx(T * vdim), h_dip(T * in_stride);
        d_dx.download(h_dx.data(), h_dx.size() * sizeof(hip_bfloat16), stream);
        d_dip.download(h_dip.data(), h_dip.size() * sizeof(hip_bfloat16), stream);
        D2S_HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<double> ana, num;
        auto eval_f64 = [&](const std::vector<double>& xf, const std::vector<double>& ipf) -> double {
            double tot = 0.0;
            int ng = vdim / gsz;
            for (int t = 0; t < T; ++t) {
                for (int g = 0; g < ng; ++g) {
                    int c0 = g * gsz;
                    double y2 = 0.0;
                    double yv[gsz];
                    for (int i = 0; i < gsz; ++i) {
                        double z = ipf[static_cast<size_t>(t) * in_stride + c0 + i];
                        double sz = z / (1.0 + std::exp(-z));
                        yv[i] = xf[static_cast<size_t>(t) * vdim + c0 + i] * sz;
                        y2 += yv[i] * yv[i];
                    }
                    double rstd = 1.0 / std::sqrt(y2 / gsz + 1e-5);
                    for (int i = 0; i < gsz; ++i) {
                        double wv = bf2f(h_w[c0 + i]);
                        double dov = bf2f(h_do[static_cast<size_t>(t) * vdim + c0 + i]);
                        tot += yv[i] * rstd * wv * dov;
                    }
                }
            }
            return tot;
        };
        std::vector<double> xf(h_x.size()), ipf(h_ip.size());
        for (size_t i = 0; i < h_x.size(); ++i) xf[i] = bf2f(h_x[i]);
        for (size_t i = 0; i < h_ip.size(); ++i) ipf[i] = bf2f(h_ip[i]);
        const double eps64 = 1e-6;
        for (int i = 0; i < 16; ++i) {
            int t = i % T;
            int col = (i * 293 + 11) % vdim;
            size_t xidx = static_cast<size_t>(t) * vdim + col;
            size_t zidx = static_cast<size_t>(t) * in_stride + col;
            ana.push_back(bf2f(h_dx[xidx]));
            double orig = xf[xidx];
            xf[xidx] = orig + eps64; double fp = eval_f64(xf, ipf);
            xf[xidx] = orig - eps64; double fm = eval_f64(xf, ipf);
            xf[xidx] = orig;
            num.push_back((fp - fm) / (2.0 * eps64));

            ana.push_back(bf2f(h_dip[zidx]));
            orig = ipf[zidx];
            ipf[zidx] = orig + eps64; fp = eval_f64(xf, ipf);
            ipf[zidx] = orig - eps64; fm = eval_f64(xf, ipf);
            ipf[zidx] = orig;
            num.push_back((fp - fm) / (2.0 * eps64));
        }
        ok &= report("gdp_gated_group_rmsnorm_bwd (dX, dZ)", compare_vecs(ana, num, 0.999, 0.02));
    }

    // 5c. GDP Core (HV=96, DV=32, HK=8, DK=64, M_hh=3) Multi-Chunk (S=36 > 16) + doc_ids!
    {
        constexpr int B = 1, S = 36, HV = 96, HK = 8, M_hh = 3;
        constexpr int vdim = HV * 32; // 3072
        constexpr int kdim = HK * 64; // 512
        constexpr int conv_dim = M_hh * vdim + (M_hh + 1) * kdim; // 11264
        constexpr int in_stride = vdim + conv_dim + (M_hh + 1) * HV; // 14720
        constexpr int b_off = vdim + conv_dim;
        constexpr int a_off = b_off + M_hh * HV;
        constexpr int num_chunks = (S + kGdpBwdChunk - 1) / kGdpBwdChunk;

        auto h_co = to_bf16(rand_f32(static_cast<size_t>(B) * S * conv_dim, 0.5f));
        auto h_ip = to_bf16(rand_f32(static_cast<size_t>(B) * S * in_stride, 0.5f));
        auto h_Alog = to_bf16(rand_f32(HV, 0.5f));
        auto h_dtb = to_bf16(rand_f32(HV, 0.5f));
        auto h_dco_out = to_bf16(rand_f32(static_cast<size_t>(B) * S * vdim, 0.5f));
        std::vector<int32_t> h_doc(B * S);
        for (int t = 0; t < S; ++t) h_doc[t] = (t < 20) ? 0 : 1;

        DeviceBuffer d_co, d_ip, d_Alog, d_dtb, d_out, d_ckpt, d_schunk, d_dkq, d_dco, d_dip, d_dout, d_doc;
        d_Alog.upload(h_Alog.data(), h_Alog.size() * sizeof(hip_bfloat16), stream);
        d_dtb.upload(h_dtb.data(), h_dtb.size() * sizeof(hip_bfloat16), stream);
        d_dout.upload(h_dco_out.data(), h_dco_out.size() * sizeof(hip_bfloat16), stream);
        d_doc.upload(h_doc.data(), h_doc.size() * sizeof(int32_t), stream);
        d_out.allocate(static_cast<size_t>(B) * S * vdim * sizeof(hip_bfloat16));
        d_ckpt.allocate(static_cast<size_t>(B) * num_chunks * HV * 64 * 32 * sizeof(float));
        d_schunk.allocate(static_cast<size_t>(B) * HV * kGdpBwdChunk * 64 * 32 * sizeof(float));
        d_dkq.allocate(static_cast<size_t>(B) * S * (M_hh + 1) * HV * 64 * sizeof(hip_bfloat16));
        d_dco.allocate(static_cast<size_t>(B) * S * conv_dim * sizeof(hip_bfloat16));
        d_dip.allocate(static_cast<size_t>(B) * S * in_stride * sizeof(hip_bfloat16));

        auto eval_f = [&](const std::vector<hip_bfloat16>& co_in,
                          const std::vector<hip_bfloat16>& ip_in) -> double {
            d_co.upload(co_in.data(), co_in.size() * sizeof(hip_bfloat16), stream);
            d_ip.upload(ip_in.data(), ip_in.size() * sizeof(hip_bfloat16), stream);
            launch_train_gdp_core_fwd_bf16(d_co.as<hip_bfloat16>(), d_ip.as<hip_bfloat16>(),
                                           in_stride, b_off, a_off,
                                           d_Alog.as<hip_bfloat16>(), d_dtb.as<hip_bfloat16>(),
                                           d_out.as<hip_bfloat16>(), nullptr,
                                           d_doc.as<int32_t>(), B, S, HV, HK, M_hh, stream);
            std::vector<hip_bfloat16> ho(static_cast<size_t>(B) * S * vdim);
            d_out.download(ho.data(), ho.size() * sizeof(hip_bfloat16), stream);
            D2S_HIP_CHECK(hipStreamSynchronize(stream));
            return dot_bf16(ho, from_bf16(h_dco_out));
        };

        d_co.upload(h_co.data(), h_co.size() * sizeof(hip_bfloat16), stream);
        d_ip.upload(h_ip.data(), h_ip.size() * sizeof(hip_bfloat16), stream);
        d_dco.zero(stream);
        d_dip.zero(stream);
        launch_train_gdp_core_fwd_bf16(d_co.as<hip_bfloat16>(), d_ip.as<hip_bfloat16>(),
                                       in_stride, b_off, a_off,
                                       d_Alog.as<hip_bfloat16>(), d_dtb.as<hip_bfloat16>(),
                                       d_out.as<hip_bfloat16>(), d_ckpt.as<float>(),
                                       d_doc.as<int32_t>(), B, S, HV, HK, M_hh, stream);
        launch_train_gdp_core_bwd_bf16(d_dout.as<hip_bfloat16>(),
                                       d_co.as<hip_bfloat16>(), d_ip.as<hip_bfloat16>(),
                                       in_stride, b_off, a_off,
                                       d_Alog.as<hip_bfloat16>(), d_dtb.as<hip_bfloat16>(),
                                       d_ckpt.as<float>(), d_schunk.as<float>(), d_dkq.as<hip_bfloat16>(),
                                       d_dco.as<hip_bfloat16>(), d_dip.as<hip_bfloat16>(),
                                       d_doc.as<int32_t>(), B, S, HV, HK, M_hh, stream);
        std::vector<hip_bfloat16> h_dco(static_cast<size_t>(B) * S * conv_dim);
        std::vector<hip_bfloat16> h_dip(static_cast<size_t>(B) * S * in_stride);
        d_dco.download(h_dco.data(), h_dco.size() * sizeof(hip_bfloat16), stream);
        d_dip.download(h_dip.data(), h_dip.size() * sizeof(hip_bfloat16), stream);
        D2S_HIP_CHECK(hipStreamSynchronize(stream));

        // Exact FP64 CPU Forward for exact central finite-difference (eps = 1e-6, ZERO BF16 ULP noise!)
        auto eval_gdp_f64 = [&](const std::vector<double>& co64, const std::vector<double>& ip64,
                                int only_hv = -1, int only_kh = -1) -> double {
            double tot = 0.0;
            int hv_beg = (only_hv >= 0) ? only_hv : (only_kh >= 0 ? only_kh * (HV / HK) : 0);
            int hv_end = (only_hv >= 0) ? (only_hv + 1) : (only_kh >= 0 ? (only_kh + 1) * (HV / HK) : HV);
            for (int hv = hv_beg; hv < hv_end; ++hv) {
                int kh = hv / (HV / HK);
                double neg_A = -std::exp(static_cast<double>(bf2f(h_Alog[hv])));
                double dt_b = static_cast<double>(bf2f(h_dtb[hv]));
                double S_mat[32][64] = {};
                int prev_doc = -999;
                for (int t = 0; t < S; ++t) {
                    if (t > 0 && h_doc[t] != prev_doc) {
                        for (int vv = 0; vv < 32; ++vv)
                            for (int dd = 0; dd < 64; ++dd) S_mat[vv][dd] = 0.0;
                    }
                    prev_doc = h_doc[t];
                    double a_val = ip64[static_cast<size_t>(t) * in_stride + a_off + hv];
                    double sp = (a_val + dt_b > 20.0) ? (a_val + dt_b) : std::log1p(std::exp(a_val + dt_b));
                    double dec = std::exp(neg_A * sp);
                    for (int vv = 0; vv < 32; ++vv)
                        for (int dd = 0; dd < 64; ++dd) S_mat[vv][dd] *= dec;
                    for (int s = 0; s < M_hh; ++s) {
                        double kn[64], n2 = 0.0;
                        for (int dd = 0; dd < 64; ++dd) {
                            kn[dd] = co64[static_cast<size_t>(t) * conv_dim + M_hh * vdim + s * kdim + kh * 64 + dd];
                            n2 += kn[dd] * kn[dd];
                        }
                        double r = 1.0 / std::sqrt(n2 + 1e-6);
                        for (int dd = 0; dd < 64; ++dd) kn[dd] *= r;
                        double beta = 1.0 / (1.0 + std::exp(-ip64[static_cast<size_t>(t) * in_stride + b_off + s * HV + hv]));
                        for (int vv = 0; vv < 32; ++vv) {
                            double pred = 0.0;
                            for (int dd = 0; dd < 64; ++dd) pred += S_mat[vv][dd] * kn[dd];
                            double v_val = co64[static_cast<size_t>(t) * conv_dim + s * vdim + hv * 32 + vv];
                            double delta = beta * (v_val - pred);
                            for (int dd = 0; dd < 64; ++dd) S_mat[vv][dd] += delta * kn[dd];
                        }
                    }
                    double qn[64], qn2 = 0.0;
                    for (int dd = 0; dd < 64; ++dd) {
                        qn[dd] = co64[static_cast<size_t>(t) * conv_dim + M_hh * vdim + M_hh * kdim + kh * 64 + dd];
                        qn2 += qn[dd] * qn[dd];
                    }
                    double qr = (1.0 / std::sqrt(qn2 + 1e-6)) * 0.125;
                    for (int dd = 0; dd < 64; ++dd) qn[dd] *= qr;
                    for (int vv = 0; vv < 32; ++vv) {
                        double ov = 0.0;
                        for (int dd = 0; dd < 64; ++dd) ov += S_mat[vv][dd] * qn[dd];
                        tot += ov * static_cast<double>(bf2f(h_dco_out[static_cast<size_t>(t) * vdim + hv * 32 + vv]));
                    }
                }
            }
            return tot;
        };

        std::vector<double> co64(h_co.size()), ip64(h_ip.size());
        for (size_t i = 0; i < h_co.size(); ++i) co64[i] = bf2f(h_co[i]);
        for (size_t i = 0; i < h_ip.size(); ++i) ip64[i] = bf2f(h_ip[i]);
        const double eps64 = 1e-6;

        auto probe_co = [&](const char* label, int col_base, int col_span, bool is_v) -> bool {
            std::vector<double> ana, num;
            // Explicitly probe doc-boundary predecessor (tok=19) and boundary start (tok=20) as well!
            static constexpr int kProbeToks[12] = {2, 8, 14, 15, 16, 18, 19, 20, 21, 26, 31, 35};
            for (int i = 0; i < 12; ++i) {
                int tok = kProbeToks[i] % S;
                int col = col_base + ((i * 73 + 5) % col_span);
                size_t idx = static_cast<size_t>(tok) * conv_dim + col;
                int hv_only = is_v ? ((col % vdim) / 32) : -1;
                int kh_only = is_v ? -1 : ((col - M_hh * vdim) % kdim) / 64;
                ana.push_back(bf2f(h_dco[idx]));
                double orig = co64[idx];
                co64[idx] = orig + eps64; double fp = eval_gdp_f64(co64, ip64, hv_only, kh_only);
                co64[idx] = orig - eps64; double fm = eval_gdp_f64(co64, ip64, hv_only, kh_only);
                co64[idx] = orig;
                num.push_back((fp - fm) / (2.0 * eps64));
            }
            return report(label, compare_vecs(ana, num, 0.999, 0.02));
        };
        auto probe_ip = [&](const char* label, int col_base, int col_span) -> bool {
            std::vector<double> ana, num;
            static constexpr int kProbeToks[12] = {2, 8, 14, 15, 16, 18, 19, 20, 21, 26, 31, 35};
            for (int i = 0; i < 12; ++i) {
                int tok = kProbeToks[i] % S;
                int off_local = (i * 19 + 3) % col_span;
                int col = col_base + off_local;
                int hv_only = off_local % HV;
                size_t idx = static_cast<size_t>(tok) * in_stride + col;
                ana.push_back(bf2f(h_dip[idx]));
                double orig = ip64[idx];
                ip64[idx] = orig + eps64; double fp = eval_gdp_f64(co64, ip64, hv_only, -1);
                ip64[idx] = orig - eps64; double fm = eval_gdp_f64(co64, ip64, hv_only, -1);
                ip64[idx] = orig;
                num.push_back((fp - fm) / (2.0 * eps64));
            }
            return report(label, compare_vecs(ana, num, 0.999, 0.02));
        };

        ok &= probe_co("gdp_core_bwd dV (vs FP64 FD+doc)", 0, M_hh * vdim, true);
        ok &= probe_co("gdp_core_bwd dK_raw (vs FP64 FD+doc)", M_hh * vdim, M_hh * kdim, false);
        ok &= probe_co("gdp_core_bwd dQ_raw (vs FP64 FD+doc)", M_hh * vdim + M_hh * kdim, kdim, false);
        ok &= probe_ip("gdp_core_bwd d_b_raw (vs FP64 FD+doc)", b_off, M_hh * HV);
        ok &= probe_ip("gdp_core_bwd d_a_raw (vs FP64 FD+doc)", a_off, HV);
    }

    return ok;
}

} // namespace

int main() {
    std::printf("=== d2s-gradcheck: Per-Kernel Exact Finite-Difference Parity Suite (gfx1151) ===\n");
    hipStream_t stream = nullptr;
    D2S_HIP_CHECK(hipStreamCreate(&stream));

    bool all_ok = true;
    all_ok &= check_ce_kl_loss(stream);
    all_ok &= check_rmsnorm_film(stream);
    all_ok &= check_loop_seams(stream);
    all_ok &= check_nope_gqa_fa2(stream);
    all_ok &= check_gdp_all(stream);

    D2S_HIP_CHECK(hipStreamDestroy(stream));
    std::printf("=== Result: %s ===\n", all_ok ? "ALL KERNEL GRADCHECKS PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}

#else
int main() {
    std::printf("d2s-gradcheck requires D2S_HIP=ON\n");
    return 0;
}
#endif
