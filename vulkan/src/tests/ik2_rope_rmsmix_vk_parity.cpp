// vulkan/src/tests/ik2_rope_rmsmix_vk_parity.cpp — ik2::k::rope_neox, rms_multi, mix_rms.
//   rms_multi: the CUDA test's own law (tests/ik2_kernels_test.cu:1228-1235): its values are
//     BIT-IDENTICAL to per-row rms — the launcher's three single-row rms launches make that
//     true by construction; the test still pins it (the contract, not the implementation).
//   rope_neox: the CUDA body (:3937) — inv = 1/powf(theta, 2i/128), ang = pos*inv, sincosf.
//     The reference is the same in double (std::pow/std::sin/std::cos); the band is the
//     head_norm_rope family's rel 1e-5 (the transcendental contract: Cody-Waite + Taylor vs
//     libdevice, both ~2e-8 before the f32 roundings). Positions walk to 1e6 (the resume's
//     large-angle law — a naive v_sin would fail THIS case, which is the point).
//   mix_rms: the double fold at the rms family's 2e-5 (the CUDA test scores rms there; the
//     mix adds one more strided sum, same shape, same tree).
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

namespace {

int run_rms_multi() {
    const int D = 2304, n = 3;
    std::mt19937 rng(601);
    std::uniform_real_distribution<float> u(-3.0f, 3.0f);
    std::vector<float> x((size_t) n * D), w((size_t) n * D);
    for (auto& v : x) v = u(rng);
    for (auto& v : w) v = u(rng) * 0.5f;
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t s = (uint64_t) n * D * 4;
    const uint64_t dx = ar.alloc(s), dw = ar.alloc(s), dya = ar.alloc(s), dyb = ar.alloc(s);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), s, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dw, w.data(), s, nullptr);
    vk::fill_d((void*)(uintptr_t) dya, 0xFE, s, nullptr);
    vk::fill_d((void*)(uintptr_t) dyb, 0xFE, s, nullptr);
    auto W = [&](uint64_t o) { return (float*) strata_vk_compat::wrap((vk::DevicePtr) o); };
    auto X = [&](uint64_t o) { return (const float*) strata_vk_compat::wrap((vk::DevicePtr) o); };
    ik2::k::rms_multi(ik2::k::RmsJobs{{X(dx), X(dx + D * 4), X(dx + 2 * D * 4)},
                                 {X(dw), X(dw + D * 4), X(dw + 2 * D * 4)},
                                 {W(dya), W(dya + D * 4), W(dya + 2 * D * 4)}}, n, D, 1e-6f, nullptr);
    ik2::k::rms(X(dx), X(dw), 1, D, 1e-6f, W(dyb), nullptr);
    ik2::k::rms(X(dx + D * 4), X(dw + D * 4), 1, D, 1e-6f, W(dyb + D * 4), nullptr);
    ik2::k::rms(X(dx + 2 * D * 4), X(dw + 2 * D * 4), 1, D, 1e-6f, W(dyb + 2 * D * 4), nullptr);
    std::vector<float> a((size_t) n * D), b((size_t) n * D);
    vk::copy_d2h(a.data(), (void*)(uintptr_t) dya, s, nullptr);
    vk::copy_d2h(b.data(), (void*)(uintptr_t) dyb, s, nullptr);
    long long diffs = 0;
    for (size_t i = 0; i < a.size(); ++i) if (std::memcmp(&a[i], &b[i], 4) != 0) ++diffs;
    std::printf("rms_multi (bit-exact to rms) %s (%lld diffs)\n", diffs ? "FAIL" : "PASS", diffs);
    return diffs != 0;
}

int run_rope(int rows, int heads, int pos_hi, float theta) {
    const int C = heads * 128;
    std::mt19937 rng(700 + rows * 31 + heads + pos_hi);
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);
    std::vector<float> x((size_t) rows * C);
    for (auto& v : x) v = u(rng);
    std::vector<int> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = (int) ((long long) pos_hi * r / std::max(1, rows - 1));
    const std::vector<float> x0 = x;
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t sx = (uint64_t) x.size() * 4;
    const uint64_t dx = ar.alloc(sx), dp = ar.alloc((uint64_t) rows * 4);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), sx, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dp, pos.data(), (uint64_t) rows * 4, nullptr);
    ik2::k::rope_neox((float*) strata_vk_compat::wrap((vk::DevicePtr) dx), rows, heads,
                      (const int*) strata_vk_compat::wrap((vk::DevicePtr) dp), theta, nullptr);
    std::vector<float> got((size_t) x.size());
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dx, sx, nullptr);
    double worst = 0; size_t at = 0;
    for (int r = 0; r < rows; ++r) {
        const float pf = (float) pos[r];
        for (int h = 0; h < heads; ++h)
            for (int i = 0; i < 64; ++i) {
                // CUDA: inv = 1.0f / powf(theta, (float)(2i)/128) — the launcher's double-pow
                // table rounded once stands for powf (the head_norm_rope law: as good as CUDA
                // gets); the reference must use the SAME f32 inv, then the f32 product, so the
                // only freedom left is the transcendental itself (rel 1e-5, that family's band).
                const float inv = (float) (1.0 / std::pow((double) theta, (double) (2 * i) / 128.0));
                const float ang = pf * inv;
                const double sn = std::sin((double) ang), cs = std::cos((double) ang);
                const size_t base = ((size_t) r * heads + h) * 128;
                const double a = x0[base + i], b = x0[base + i + 64];
                const double w0 = a * cs - b * sn, w1 = b * cs + a * sn;
                for (int arm = 0; arm < 2; ++arm) {
                    const double want = arm ? w1 : w0;
                    const double have = got[base + i + (arm ? 64 : 0)];
                    // the CUDA test family's band shape: 1e-6 absolute + 1e-5 relative (a
                    // rotation pair can cancel: |want| ~ 0 makes a pure relative metric unfair)
                    const double err = std::fabs(have - want);
                    const double bound = 1e-6 + 1e-5 * std::fabs(want);
                    const double rel = err / bound;
                    if (rel > worst) { worst = rel; at = base + i + (arm ? 64 : 0); }
                }
            }
    }
    std::printf("rope_neox rows=%d heads=%d pos<=%d: worst %.3g of band %s (at %zu)\n",
                rows, heads, pos_hi, worst, worst > 1.0 ? "FAIL" : "PASS", at);
    return worst > 1.0;
}

int run_mix(int rows, int C, int n_tap, size_t tap_stride) {
    std::mt19937 rng(800 + rows * 13 + C + n_tap);
    std::uniform_real_distribution<float> u(-3.0f, 3.0f);
    std::vector<float> x((size_t) (n_tap - 1) * tap_stride + (size_t) rows * C);
    for (auto& v : x) v = u(rng);
    std::vector<float> alpha(n_tap), w(C);
    for (auto& v : alpha) v = u(rng) * 0.5f;
    for (auto& v : w) v = u(rng) * 0.5f;
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t sx = (uint64_t) x.size() * 4, so = (uint64_t) rows * C * 4;
    const uint64_t dx = ar.alloc(sx), da = ar.alloc((uint64_t) n_tap * 4),
                   dw = ar.alloc(so > (uint64_t) C * 4 ? (uint64_t) C * 4 : so), dy = ar.alloc(so);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), sx, nullptr);
    vk::copy_h2d((void*)(uintptr_t) da, alpha.data(), (uint64_t) n_tap * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dw, w.data(), (uint64_t) C * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) dy, 0xFE, so, nullptr);
    ik2::k::mix_rms((const float*) strata_vk_compat::wrap((vk::DevicePtr) dx), n_tap, tap_stride, rows, C,
                    (const float*) strata_vk_compat::wrap((vk::DevicePtr) da),
                    (const float*) strata_vk_compat::wrap((vk::DevicePtr) dw), 1e-6f,
                    (float*) strata_vk_compat::wrap((vk::DevicePtr) dy), nullptr);
    std::vector<float> got((size_t) rows * C);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dy, so, nullptr);
    double worst = 0; size_t at = 0;
    for (int r = 0; r < rows; ++r) {
        std::vector<double> m(C);
        double ss = 0;
        for (int c = 0; c < C; ++c) {
            double acc = 0;
            for (int t = 0; t < n_tap; ++t) acc += (double) alpha[t] * x[(size_t) t * tap_stride + (size_t) r * C + c];
            // CUDA rounds m to f32 before squaring: mirror that (the fold's rounding, not the tree's)
            m[c] = (double) (float) acc;
            ss += m[c] * m[c];
        }
        const double rs = 1.0 / std::sqrt(ss / C + 1e-6);
        for (int c = 0; c < C; ++c) {
            const double want = m[c] * rs * w[c];
            const double have = got[(size_t) r * C + c];
            // the CUDA test's own f32 band: 1e-6 absolute + 2e-5 relative (tests/ik2_kernels_test.cu;
            // the tap mix cancels: a pure relative metric on near-zero wants is not the contract)
            const double err = std::fabs(have - want);
            const double rel = err / (1e-6 + 2e-5 * std::fabs(want));
            if (rel > worst) { worst = rel; at = (size_t) r * C + c; }
        }
    }
    std::printf("mix_rms rows=%d C=%d taps=%d: worst %.3g of band %s (at %zu)\n",
                rows, C, n_tap, worst, worst > 1.0 ? "FAIL" : "PASS", at);
    return worst > 1.0;
}

}  // namespace

int main() {
    int bad = 0;
    bad += run_rms_multi();
    bad += run_rope(9, 4, 1000, 1e6f);        // the draft's theta; small positions
    bad += run_rope(7, 8, 1000000, 1e6f);     // the large-angle law (pos to 1e6)
    bad += run_rope(3, 48, 4095, 1e7f);       // a full 48-head q row
    bad += run_mix(5, 2304, 8, (size_t) 5 * 2304);          // the drafter's mix shape (contig)
    bad += run_mix(512, 2304, 8, (size_t) 64 * 2304);       // write_context's: taps at ld*C stride
    std::printf("ik2_rope_rmsmix_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
