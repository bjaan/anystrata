// vulkan/src/tests/ik2_conv4_vk_parity.cpp — ik2::k::conv4 / conv4_res at the tree's float
// bound (rel 1e-5; the CUDA source's own recurrence in float, the reference here in double —
// the poly parity-test precedent: a recurrence is scored at its tolerance, never loosened).
// Arms: fused (T <= 16, hist updated in place), tiled (T > 16: y from tiles, hist from the
// follow-up conv4_hist launch — the launcher sequences both, exactly as CUDA's conv4_res).
// Coverage: dyn on/off, residual on/off, T = 1, 16, 17, 40 (tile boundary + multi-tile),
// heads = 4/8, C = 128/512. The history seed rows (hist[0..2]) random; xp_at semantics
// (rows < 3 from hist, else from x) are part of the reference.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata;

namespace {

int run_case(int T, int C, int heads, bool dyn, bool res) {
    std::mt19937 rng((unsigned) (T * 1000003u + C * 101u + heads * 7u + (dyn ? 13u : 0u) + (res ? 29u : 0u)));
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);
    std::vector<float> x((size_t) T * C), hist0(3 * (size_t) C), w((size_t) C * 4),
        d(dyn ? (size_t) T * heads * 4 : 4), r(res ? (size_t) T * C : 4);
    for (auto& v : x) v = u(rng);
    for (auto& v : hist0) v = u(rng);
    for (auto& v : w) v = u(rng) * 0.25f;
    for (auto& v : d) v = u(rng) * 0.1f;
    for (auto& v : r) v = u(rng);

    // double reference: the CUDA recurrence (xp_at seeds, the four-tap fold, dyn terms, residual)
    auto xp_at = [&](int row, int c) -> double {
        return row < 3 ? hist0[(size_t) row * C + c] : x[(size_t) (row - 3) * C + c];
    };
    std::vector<double> wy((size_t) T * C);
    for (int c = 0; c < C; ++c) {
        double h0 = hist0[c], h1 = hist0[C + c], h2 = hist0[2 * C + c];
        const float *wc = &w[(size_t) c * 4];
        const int head = c / (C / heads);
        for (int t = 0; t < T; ++t) {
            const double xn = x[(size_t) t * C + c];
            double a = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * xn;
            if (dyn) {
                const float* dc = &d[((size_t) t * heads + head) * 4];
                a += dc[0] * xn + dc[1] * h2 + dc[2] * h1 + dc[3] * h0;
            }
            if (res) a += r[(size_t) t * C + c];
            wy[(size_t) t * C + c] = a;
            h0 = h1; h1 = h2; h2 = xn;
        }
    }
    // the final history: rows T..T+2 of xp (the fused arm's in-place update; the tiled arm's
    // conv4_hist follow-up writes the same three rows)
    std::vector<double> wh(3 * (size_t) C);
    for (int c = 0; c < C; ++c)
        for (int j = 0; j < 3; ++j) wh[(size_t) j * C + c] = xp_at(T + j, c);

    vk::Arena& a = vk::Arena::instance();
    const uint64_t x_sz = (uint64_t) x.size() * 4, h_sz = (uint64_t) hist0.size() * 4,
                   w_sz = (uint64_t) w.size() * 4, d_sz = (uint64_t) d.size() * 4,
                   r_sz = (uint64_t) r.size() * 4;
    const uint64_t dx = a.alloc(x_sz), dh = a.alloc(h_sz), dw = a.alloc(w_sz), dd = a.alloc(d_sz),
                   dr = a.alloc(r_sz), dy = a.alloc(x_sz);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), x_sz, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dh, hist0.data(), h_sz, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dw, w.data(), w_sz, nullptr);
    if (dyn) vk::copy_h2d((void*)(uintptr_t) dd, d.data(), d_sz, nullptr);
    if (res) vk::copy_h2d((void*)(uintptr_t) dr, r.data(), r_sz, nullptr);
    vk::fill_d((void*)(uintptr_t) dy, 0xFE, x_sz, nullptr);

    ik2::k::conv4_res((const float*) strata_vk_compat::wrap((vk::DevicePtr) dx),
                      (float*) strata_vk_compat::wrap((vk::DevicePtr) dh),
                      (const float*) strata_vk_compat::wrap((vk::DevicePtr) dw),
                      dyn ? (const float*) strata_vk_compat::wrap((vk::DevicePtr) dd) : nullptr,
                      heads, T, C,
                      res ? (const float*) strata_vk_compat::wrap((vk::DevicePtr) dr) : nullptr,
                      (float*) strata_vk_compat::wrap((vk::DevicePtr) dy), nullptr);

    std::vector<float> gy(x.size()), gh(hist0.size());
    vk::copy_d2h(gy.data(), (void*)(uintptr_t) dy, x_sz, nullptr);
    vk::copy_d2h(gh.data(), (void*)(uintptr_t) dh, h_sz, nullptr);

    // the CUDA test's own expect() (tests/ik2_kernels_test.cu:71): err <= atol + rtol*|want|,
    // atol 1e-6 rtol 2e-5 — ported verbatim, never loosened.
    double worst = 0; size_t at = 0; bool which = false;   // which: false=y, true=hist
    for (size_t i = 0; i < gy.size(); ++i) {
        const double lim = 1e-6 + 2e-5 * std::fabs(wy[i]);
        const double q = std::fabs((double) gy[i] - wy[i]) / lim;
        if (q > worst) { worst = q; at = i; which = false; }
    }
    for (size_t i = 0; i < gh.size(); ++i) {
        const double lim = 1e-6 + 2e-5 * std::fabs(wh[i]);
        const double q = std::fabs((double) gh[i] - wh[i]) / lim;
        if (q > worst) { worst = q; at = i; which = true; }
    }
    const bool pass = worst < 1.0;   // worst is the fraction OF the tree's own limit
    std::printf("conv4 T=%2d C=%3d heads=%d dyn=%d res=%d: worst %.3f of the 2e-5/1e-6 bound (%s[%zu]) %s\n",
                T, C, heads, dyn ? 1 : 0, res ? 1 : 0, worst, which ? "hist" : "y", at, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "ik2_conv4_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "ik2_conv4_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }
    int bad = 0;
    bad += run_case(1,  128, 4, false, false);   // fused, plain
    bad += run_case(16, 512, 8, true,  true);    // fused boundary, dyn + residual
    bad += run_case(17, 128, 4, true,  false);   // tiled: one tile + hist follow-up
    bad += run_case(40, 512, 8, false, true);    // tiled: multi-tile
    std::printf("ik2_conv4_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
