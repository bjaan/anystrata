// vulkan/src/tests/ik2_attn_probs_vk_parity.cpp — ik2::k::attn_probs_f16 /
// attn_probs_bias_f16 at the CUDA test's own bands (tests/ik2_kernels_test.cu:280-371:
// the double-reference softmax over the visible keys + the sink, scored 2e-4/1e-9 on the
// f16-converted values; the bias-table arm compares against the SAME reference — its bias
// rows are built from the same r . proj the r-dot arm computes live).
//
// Shapes from the CUDA test's case table: windowed (j_lo/j_hi) and full, with masking
// before j_lo and after j_hi, plus an edge case where the window cuts mid-row.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <x86intrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata;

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

double worst_ratio = 0; const char* worst_what = ""; size_t worst_at = 0;
double worst_got = 0, worst_want = 0;
void check(const char* what, size_t i, double got, double want) {
    // the CUDA test's band for the f16 OUTPUT rows: expect(nm, got, want, 2e-3, 1e-4)
    // (tests/ik2_kernels_test.cu:357/:374 — the 2e-4/1e-9 pair belongs to the F32 attn_probs arm)
    const double lim = 1e-4 + 2e-3 * std::fabs(want);
    const double q = std::fabs(got - want) / lim;
    if (q > worst_ratio) { worst_ratio = q; worst_what = what; worst_at = i; worst_got = got; worst_want = want; }
}

int run_case(int H, int Tq, int nk, int qpos0, int kpos0, int extent, int window, int d_rel, bool bias_arm) {
    std::mt19937 rng((unsigned) (H * 1e6 + Tq * 1e4 + nk * 13 + window + (bias_arm ? 7 : 3)));
    std::uniform_real_distribution<float> u(-4.0f, 4.0f);
    std::vector<float> lg((size_t) H * Tq * nk), r((size_t) Tq * H * d_rel),
                   proj((size_t) extent * d_rel), sink((size_t) Tq * H);
    for (auto& v : lg) v = u(rng);
    for (auto& v : r) v = u(rng) * 0.2f;
    for (auto& v : proj) v = u(rng) * 0.1f;
    for (auto& v : sink) v = u(rng);
    const float scale = 1.0f / std::sqrt(128.0f);

    // the bias table (arm 0's input): row i*H+h, column the distance
    std::vector<float> bias((size_t) Tq * H * extent);
    for (int i = 0; i < Tq; ++i)
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < extent; ++d) {
                double b = 0;
                for (int e = 0; e < d_rel; ++e) b += (double) r[((size_t) i * H + h) * d_rel + e] * proj[(size_t) d * d_rel + e];
                bias[((size_t) i * H + h) * extent + d] = (float) b;
            }

    // double reference: per (h, i): the visible window [j_lo, j_hi), masked elsewhere = 0
    std::vector<double> want((size_t) H * Tq * nk, 0.0);
    for (int hh = 0; hh < H; ++hh)
        for (int i = 0; i < Tq; ++i) {
            const int qp = qpos0 + i;
            const int j_lo = std::min(nk, std::max(0, qp - kpos0 - window + 1));
            const int j_hi = std::max(j_lo, std::min(nk, qp - kpos0 + 1));
            std::vector<double> l(nk + 1, -INFINITY);   // masked keys are -INF, not 0 (the CUDA reference)
            double m = -1e300;
            for (int j = j_lo; j < j_hi; ++j) {
                double v = (double) lg[((size_t) hh * Tq + i) * nk + j] * scale;
                const int dist = qp - (kpos0 + j);
                if (dist < extent)
                    for (int e = 0; e < d_rel; ++e)
                        v += (double) r[((size_t) i * H + hh) * d_rel + e] * proj[(size_t) dist * d_rel + e];
                l[j] = v; m = std::max(m, v);
            }
            l[nk] = sink[(size_t) i * H + hh]; m = std::max(m, l[nk]);
            double sum = 0;
            for (int j = 0; j <= nk; ++j) if (l[j] > -1e299) sum += std::exp(l[j] - m);
            for (int j = j_lo; j < j_hi; ++j) want[((size_t) hh * Tq + i) * nk + j] = std::exp(l[j] - m) / sum;
        }

    vk::Arena& a = vk::Arena::instance();
    const uint64_t lg_sz = (uint64_t) lg.size() * 4;
    const uint64_t dlg = a.alloc(lg_sz), dout = a.alloc(((lg_sz + 1) / 2)), dr = a.alloc((uint64_t) r.size() * 4),
                   dpr = a.alloc((uint64_t) proj.size() * 4), dbi = a.alloc((uint64_t) bias.size() * 4),
                   dsk = a.alloc((uint64_t) sink.size() * 4);
    vk::copy_h2d((void*)(uintptr_t) dlg, lg.data(), lg_sz, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dr, r.data(), (uint64_t) r.size() * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dpr, proj.data(), (uint64_t) proj.size() * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dbi, bias.data(), (uint64_t) bias.size() * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dsk, sink.data(), (uint64_t) sink.size() * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) dout, 0xFE, ((lg_sz + 1) / 2), nullptr);

    uint16_t* ow = (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dout);
    const float* lgp = (const float*) strata_vk_compat::wrap((vk::DevicePtr) dlg);
    const float* skp = (const float*) strata_vk_compat::wrap((vk::DevicePtr) dsk);
    if (bias_arm)
        ik2::k::attn_probs_bias_f16(lgp, ow, H, Tq, nk, qpos0, kpos0, scale,
                                    (const float*) strata_vk_compat::wrap((vk::DevicePtr) dbi),
                                    extent, window, skp, nullptr);
    else
        ik2::k::attn_probs_f16(lgp, ow, H, Tq, nk, qpos0, kpos0, scale,
                               (const float*) strata_vk_compat::wrap((vk::DevicePtr) dr), d_rel,
                               (const float*) strata_vk_compat::wrap((vk::DevicePtr) dpr),
                               extent, window, skp, nullptr);

    std::vector<uint16_t> got(want.size());
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dout, ((lg_sz + 1) / 2), nullptr);
    for (size_t x = 0; x < got.size(); ++x) check(bias_arm ? "bias" : "rdot", x, h2f_u(got[x]), want[x]);
    const bool pass = worst_ratio < 1.0;
    std::printf("attn_probs_%s H=%d Tq=%d nk=%d win=%d: worst %.3f of bound (%s[%zu] got %.6g want %.6g) %s\n",
                bias_arm ? "bias_f16" : "f16    ", H, Tq, nk, window, worst_ratio, worst_what, worst_at, worst_got, worst_want,
                pass ? "PASS" : "FAIL");
    worst_ratio = 0;
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "ik2_attn_probs_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "ik2_attn_probs_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }
    const int H = 18, d_rel = 32, extent = 1024;   // the model's
    int bad = 0;
    bad += run_case(H, 4,  256, 100, 0,    extent, 2048, d_rel, false);  // r-dot, full-ish
    bad += run_case(H, 4,  256, 100, 0,    extent, 2048, d_rel, true);   // bias table, same
    bad += run_case(H, 8, 1056, 1500, 477, extent, 1024, d_rel, true);   // window cuts mid-row
    bad += run_case(H, 2,  64,   3,   0,   extent, 1024, d_rel, true);   // tiny rows
    bad += run_case(H, 2,  29,   28,  0,   extent, 2048, d_rel, true);   // ODD nk: the serve path's short prompt
    bad += run_case(H, 4,  31,   60,  0,   extent, 2048, d_rel, false);  // ODD nk, r-dot arm
    std::printf("ik2_attn_probs_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
