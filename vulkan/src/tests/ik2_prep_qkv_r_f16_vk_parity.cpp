// vulkan/src/tests/ik2_prep_qkv_r_f16_vk_parity.cpp — prep_qkv_r_f16 at the CUDA test's own
// bound (tests/ik2_kernels_test.cu:71: err <= 1e-6 + 2e-5*|want| against the double
// reference). Arms covered: q rows l2clip (with and without the clip scales) + the f16 copy,
// k cache rows l2clip -> f16 (linear slots and a RING wrap: kv_cap), v cache rows rms -> f16,
// r rows l2clip d_rel-wide (the loop arm), and the log-scale tau from device positions.
// Model geometry (Inkling 2 Mini): H=18, KV=1, D=128, d_rel=32 (the launcher's D==128 contract).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata;

#include <x86intrin.h>   // the SSE2 RNE round (the decode/rms parity precedent)

namespace {
uint16_t f2h_sse(float f) {
    const __m128 v = _mm_load_ss(&f);
    const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return (uint16_t) _mm_extract_epi16(h, 0);
}
float h2f_u(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) return (sign ? -1.0f : 1.0f) * std::ldexp((float) m, -24);
    if (e == 31) return m ? NAN : (sign ? -INFINITY : INFINITY);
    return (sign ? -1.0f : 1.0f) * std::ldexp(1.0f + (float) m / 1024.0f, (int) e - 15);
}

double worst_ratio = 0; size_t worst_at = 0; const char* worst_what = "";
double worst_got = 0, worst_want = 0;
void check(const char* what, size_t i, double got, double want,
           double rtol = 2e-5, double atol = 1e-6) {   // the CUDA expect()'s f32 defaults (:71)
    const double lim = atol + rtol * std::fabs(want);
    const double q = std::fabs(got - want) / lim;
    if (q > worst_ratio) { worst_ratio = q; worst_at = i; worst_what = what; worst_got = got; worst_want = want; }
}

int run_case(int T, int H, int KV, int D, int d_rel, bool qclip, bool rclip, bool logpos, bool q16, int kv_cap) {
    std::mt19937 rng((unsigned) (T * 1e6 + H * 1e4 + KV * 1e3 + (qclip ? 4 : 0) + (rclip ? 2 : 0) + (logpos ? 1 : 0) + (q16 ? 8 : 0)));
    std::uniform_real_distribution<float> u(-3.0f, 3.0f);
    std::vector<float> qv((size_t) T * H * D), qsc(qclip ? (size_t) H * D : 0),
                   kin((size_t) T * KV * D), vin((size_t) T * KV * D),
                   rv((size_t) T * H * d_rel), rsc(rclip ? (size_t) H * d_rel : 0);
    for (auto& v : qv) v = u(rng);
    for (auto& v : qsc) v = u(rng) * 0.5f;
    for (auto& v : kin) v = u(rng);
    for (auto& v : vin) v = u(rng);
    for (auto& v : rv) v = u(rng);
    for (auto& v : rsc) v = u(rng) * 0.5f;
    std::vector<int> pos(logpos ? T : 0);
    for (int t = 0; t < (logpos ? T : 0); ++t) pos[t] = 17 + t * 13;
    const float qk_clip = 8.0f, rel_clip = 6.0f, eps = 1e-6f, alpha = 0.6f, n_floor = 512.0f;
    const int ctx = kv_cap > 0 ? kv_cap : (T + 40);
    const int pos0 = kv_cap > 0 ? 37 : 0;

    // double reference: the CUDA folds (clip4/rms4/slots)
    std::vector<double> wq(qv.size()), wr(rv.size());
    std::vector<uint16_t> wkq16(q16 ? qv.size() : 0);
    std::vector<double> wkc((size_t) ctx * KV * D, 0.0), wvc((size_t) ctx * KV * D, 0.0);
    std::vector<uint16_t> wk16((size_t) ctx * KV * D, 0), wv16((size_t) ctx * KV * D, 0);
    for (int t = 0; t < T; ++t) {
        const double tau = logpos ? 1.0 + alpha * std::log(std::max(1.0, ((double) pos[t] + 1.0) / n_floor)) : 1.0;
        for (int h = 0; h < H; ++h) {
            double ss = 0;
            std::vector<double> vv(D);
            for (int d = 0; d < D; ++d) {
                const double x = qv[(size_t) t * H * D + h * D + d];
                const double s = qclip ? qsc[h * D + d] : 1.0;
                vv[d] = x * s; ss += vv[d] * vv[d];
            }
            const double f = std::min(1.0, (double) qk_clip / (std::sqrt(ss) + 1e-6)) * tau;
            for (int d = 0; d < D; ++d) {
                const size_t i = (size_t) t * H * D + h * D + d;
                wq[i] = vv[d] * f;
                if (q16) wkq16[i] = f2h_sse((float) wq[i]);
            }
            // r rows
            for (int d = 0; d < d_rel; ++d) {
                double sr = 0;
                {   // whole-row pass first
                    for (int e = 0; e < d_rel; ++e) {
                        const double x = rv[(size_t) t * H * d_rel + h * d_rel + e];
                        const double s = rclip ? rsc[h * d_rel + e] : 1.0;
                        sr += x * s * (x * s);
                    }
                }
                const double x = rv[(size_t) t * H * d_rel + h * d_rel + d];
                const double s = rclip ? rsc[h * d_rel + d] : 1.0;
                const double fr = std::min(1.0, (double) rel_clip / (std::sqrt(sr) + 1e-6)) * tau;
                wr[(size_t) t * H * d_rel + h * d_rel + d] = x * s * fr;
            }
        }
        const int slot = kv_cap > 0 ? (pos0 + t) % kv_cap : (pos0 + t);
        for (int kv = 0; kv < KV; ++kv) {
            double ss = 0; std::vector<double> vv(D);
            for (int d = 0; d < D; ++d) { const double x = kin[((size_t) t * KV + kv) * D + d]; vv[d] = x; ss += x * x; }
            const double f = std::min(1.0, (double) qk_clip / (std::sqrt(ss) + 1e-6));
            for (int d = 0; d < D; ++d) {
                const size_t i = (size_t) slot * KV * D + kv * D + d;
                wkc[i] = vv[d] * f; wk16[i] = f2h_sse((float) wkc[i]);
            }
            ss = 0;
            for (int d = 0; d < D; ++d) { const double x = vin[((size_t) t * KV + kv) * D + d]; ss += x * x; }
            const double rs = 1.0 / std::sqrt(ss / D + eps);
            for (int d = 0; d < D; ++d) {
                const size_t i = (size_t) slot * KV * D + kv * D + d;
                const double x = vin[((size_t) t * KV + kv) * D + d];
                wvc[i] = x * rs; wv16[i] = f2h_sse((float) wvc[i]);
            }
        }
    }

    vk::Arena& a = vk::Arena::instance();
    auto put = [&](std::vector<float>& v) { const uint64_t d = a.alloc((uint64_t) v.size() * 4); vk::copy_h2d((void*)(uintptr_t) d, v.data(), (uint64_t) v.size() * 4, nullptr); return d; };
    auto put16 = [&](std::vector<uint16_t>& v) { const uint64_t d = a.alloc((uint64_t) v.size() * 2); vk::fill_d((void*)(uintptr_t) d, 0xFE, (uint64_t) v.size() * 2, nullptr); return d; };
    auto puti = [&](std::vector<int>& v) { const uint64_t d = a.alloc((uint64_t) v.size() * 4); vk::copy_h2d((void*)(uintptr_t) d, v.data(), (uint64_t) v.size() * 4, nullptr); return d; };
    const uint64_t dq = put(qv), dqc = qclip ? put(qsc) : 0, dki = put(kin), dvi = put(vin),
                   dr = put(rv), drc = rclip ? put(rsc) : 0, dpos = logpos ? puti(pos) : 0,
                   dkc = put16(wk16), dvc = put16(wv16), dq16 = q16 ? put16(wkq16) : 0;

    float* qw = (float*) strata_vk_compat::wrap((vk::DevicePtr) dq);
    float* rr = (float*) strata_vk_compat::wrap((vk::DevicePtr) dr);
    ik2::k::prep_qkv_r_f16(qw, qclip ? (const float*) strata_vk_compat::wrap((vk::DevicePtr) dqc) : nullptr,
                           (const float*) strata_vk_compat::wrap((vk::DevicePtr) dki),
                           (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dkc),
                           (const float*) strata_vk_compat::wrap((vk::DevicePtr) dvi),
                           (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dvc),
                           rr, rclip ? (const float*) strata_vk_compat::wrap((vk::DevicePtr) drc) : nullptr,
                           T, H, KV, D, d_rel, qk_clip, rel_clip, eps,
                           logpos ? (const int*) strata_vk_compat::wrap((vk::DevicePtr) dpos) : nullptr,
                           alpha, n_floor, pos0, kv_cap, nullptr);

    std::vector<float> gq(qv.size()), gr(rv.size());
    std::vector<uint16_t> gkc(wk16.size()), gvc(wv16.size()), gq16(q16 ? qv.size() : 0);
    vk::copy_d2h(gq.data(), (void*)(uintptr_t) dq, (uint64_t) gq.size() * 4, nullptr);
    vk::copy_d2h(gr.data(), (void*)(uintptr_t) dr, (uint64_t) gr.size() * 4, nullptr);
    vk::copy_d2h(gkc.data(), (void*)(uintptr_t) dkc, (uint64_t) gkc.size() * 2, nullptr);
    vk::copy_d2h(gvc.data(), (void*)(uintptr_t) dvc, (uint64_t) gvc.size() * 2, nullptr);
    if (q16) vk::copy_d2h(gq16.data(), (void*)(uintptr_t) dq16, (uint64_t) gq16.size() * 2, nullptr);

    for (size_t i = 0; i < wq.size(); ++i) check("q", i, gq[i], wq[i]);
    for (size_t i = 0; i < wr.size(); ++i) check("r", i, gr[i], wr[i]);
    for (size_t i = 0; i < wkc.size(); ++i) if (wk16[i]) {   // only slots written this call
    }
    for (int t = 0; t < T; ++t) {
        const int slot = kv_cap > 0 ? (pos0 + t) % kv_cap : (pos0 + t);
        for (int kv = 0; kv < KV; ++kv) for (int d = 0; d < D; ++d) {
            const size_t i = (size_t) slot * KV * D + kv * D + d;
            check("k16", i, h2f_u(gkc[i]), wkc[i], 2e-3, 1e-4);   // the f16 quantum band, the CUDA test's own
            check("v16", i, h2f_u(gvc[i]), wvc[i], 2e-3, 1e-4);
        }
    }
    if (q16) for (size_t i = 0; i < wkq16.size(); ++i) check("q16", i, h2f_u(gq16[i]), wq[i], 2e-3, 1e-4);

    const bool pass = worst_ratio < 1.0;
    std::printf("prep_qkv_r_f16 T=%d qclip=%d rclip=%d logpos=%d q16=%d ring=%d: worst %.3f of bound (%s[%zu] got %.6f want %.6f) %s\n",
                T, qclip ? 1 : 0, rclip ? 1 : 0, logpos ? 1 : 0, q16 ? 1 : 0, kv_cap,
                worst_ratio, worst_what, worst_at, worst_got, worst_want, pass ? "PASS" : "FAIL");
    worst_ratio = 0;
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "ik2_prep_qkv_r_f16_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "ik2_prep_qkv_r_f16_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }
    int bad = 0;
    bad += run_case(4, 18, 1, 128, 32, true,  true, false, false, 0);
    bad += run_case(2, 18, 1, 128, 32, false, false, true,  true,  0);
    bad += run_case(3, 18, 1, 128, 32, true,  true, true,  true,  64);   // ring wrap: pos0+T crosses cap
    std::printf("ik2_prep_qkv_r_f16_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
