// vulkan/src/tests/ik2_mv_vk_parity.cpp — ik2::k::mv_f16 / mv_q8p(+conv) / decode_q8p_f16.
// The CUDA test's own shapes and bands (tests/ik2_kernels_test.cu:1200-1208 mv_f16 at
// 2e-4/1e-3 vs the double fold; :1150-1197 the q8p arms at 2e-4/2e-3; decode_q8p_f16 is
// elementwise quantization: pinned against the host f2h of the same product, bit-exact).
// The conv arm here is the CUDA test's shape: c0 claims rows [HD, HD+KD) of a fused matrix
// with its own y and history roll — compared against the host fold word for word (the
// history too).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif

using namespace strata;

namespace {

uint16_t f2h_rne(float f) {
    const __m128 v = _mm_load_ss(&f);
    const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return (uint16_t) _mm_extract_epi16(h, 0);
}
float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) return (sign ? -1.0f : 1.0f) * std::ldexp((float) m, -24);
    if (e == 31) return m ? NAN : (sign ? -INFINITY : INFINITY);
    return (sign ? -1.0f : 1.0f) * std::ldexp(1.0f + (float) m / 1024.0f, (int) e - 15);
}

int worst_ratio = 0;   // (of band)
double g_worst; size_t g_at; const char* g_what;

void check(const char* what, size_t i, double got, double want, double ab, double rel) {
    const double d = std::fabs(got - want) / (ab + rel * std::fabs(want));
    if (d > g_worst) { g_worst = d; g_at = i; g_what = what; }
}

int run_mv_f16(int N, int K) {
    std::mt19937 rng(7000 + N * 17 + K);
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);
    std::vector<float> x(K), yref(N);
    for (auto& v : x) v = u(rng);
    std::vector<uint16_t> w((size_t) N * K);
    for (auto& v : w) v = f2h_rne(u(rng));
    for (int r = 0; r < N; ++r) {
        double a = 0;
        for (int i = 0; i < K; ++i) a += (double) h2f(w[(size_t) r * K + i]) * x[i];
        yref[r] = (float) a;
    }
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t dw = ar.alloc((uint64_t) w.size() * 2), dx = ar.alloc((uint64_t) K * 4),
                   dy = ar.alloc((uint64_t) N * 4);
    vk::copy_h2d((void*)(uintptr_t) dw, w.data(), (uint64_t) w.size() * 2, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), (uint64_t) K * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) dy, 0xFE, (uint64_t) N * 4, nullptr);
    ik2::k::mv_f16((const uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dw), N, K,
                   (const float*) strata_vk_compat::wrap((vk::DevicePtr) dx),
                   (float*) strata_vk_compat::wrap((vk::DevicePtr) dy), nullptr);
    std::vector<float> got(N);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dy, (uint64_t) N * 4, nullptr);
    g_worst = 0;
    for (int r = 0; r < N; ++r) check("mv_f16", r, got[r], yref[r], 1e-3, 2e-4);   // the CUDA test's band (2e-5 abs? no: expect(x, want, 2e-4, 1e-3))
    std::printf("mv_f16 N=%d K=%d: worst %.3f of bound (%zu) %s\n", N, K, g_worst, g_at,
                g_worst < 1 ? "PASS" : "FAIL");
    return g_worst >= 1;
}

int run_mv_q8p(int N, int K, bool conv, bool alt) {
    std::mt19937 rng(7500 + N * 13 + K + (conv ? 5 : 0) + (alt ? 9 : 0));
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);
    std::vector<float> x(K), xa(K);
    for (auto& v : x) v = u(rng);
    for (auto& v : xa) v = u(rng);
    std::vector<int8_t> q((size_t) N * K);
    for (auto& v : q) v = (int8_t) (rng() & 0xFF);
    std::vector<uint16_t> d((size_t) N * (K >> 5));
    for (auto& v : d) v = f2h_rne(u(rng) * 0.1f);
    // the conv arm: c0 claims rows [0, C) (C = K here for the test) with hist/w/dyn/res
    const int Cn = conv ? K / 4 : 0, heads = conv ? 4 : 1;
    std::vector<float> hist(conv ? 3 * (size_t) Cn : 1), cw(conv ? (size_t) Cn * 4 : 1),
        cdyn(conv ? (size_t) heads * 4 : 1), cres(conv ? (size_t) Cn : 1), cy(conv ? (size_t) Cn : 1);
    for (auto& v : hist) v = u(rng);
    for (auto& v : cw) v = u(rng) * 0.25f;
    for (auto& v : cdyn) v = u(rng) * 0.1f;
    for (auto& v : cres) v = u(rng);
    const std::vector<float> hist0 = hist;
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t dq8 = ar.alloc((uint64_t) q.size()), dd = ar.alloc((uint64_t) d.size() * 2),
                   dx = ar.alloc((uint64_t) K * 4), dxa = ar.alloc((uint64_t) K * 4),
                   dy = ar.alloc((uint64_t) N * 4), dh = ar.alloc((uint64_t) hist.size() * 4),
                   dcw = ar.alloc((uint64_t) cw.size() * 4), dcd = ar.alloc((uint64_t) cdyn.size() * 4),
                   dcr = ar.alloc((uint64_t) cres.size() * 4), dcy = ar.alloc((uint64_t) cy.size() * 4);
    vk::copy_h2d((void*)(uintptr_t) dq8, q.data(), (uint64_t) q.size(), nullptr);
    vk::copy_h2d((void*)(uintptr_t) dd, d.data(), (uint64_t) d.size() * 2, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), (uint64_t) K * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dxa, xa.data(), (uint64_t) K * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dh, hist.data(), (uint64_t) hist.size() * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dcw, cw.data(), (uint64_t) cw.size() * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dcd, cdyn.data(), (uint64_t) cdyn.size() * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dcr, cres.data(), (uint64_t) cres.size() * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) dy, 0xFE, (uint64_t) N * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) dcy, 0xFE, (uint64_t) cy.size() * 4, nullptr);
    auto F = [&](uint64_t o) { return (float*) strata_vk_compat::wrap((vk::DevicePtr) o); };
    ik2::k::MvConv mc{};
    if (conv) mc = {0, Cn, F(dh), (const float*) strata_vk_compat::wrap((vk::DevicePtr) dcw),
                    F(dcd), heads, F(dcr), F(dcy)};
    ik2::k::MvAlt ma{};
    if (alt) ma = {(const float*) strata_vk_compat::wrap((vk::DevicePtr) dxa), N / 2, N - N / 2};
    ik2::k::mv_q8p_conv((const int8_t*) strata_vk_compat::wrap((vk::DevicePtr) dq8),
                        (const uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dd), N, K,
                        F(dx), F(dy), mc, ik2::k::MvConv{}, nullptr, ma, ik2::k::MvAlt{});
    std::vector<float> got(N), gcy(cy.size());
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dy, (uint64_t) N * 4, nullptr);
    if (conv) vk::copy_d2h(gcy.data(), (void*)(uintptr_t) dcy, (uint64_t) cy.size() * 4, nullptr);
    std::vector<float> ghist(hist.size());
    if (conv) vk::copy_d2h(ghist.data(), (void*)(uintptr_t) dh, (uint64_t) hist.size() * 4, nullptr);
    g_worst = 0;
    long long diffs_local = 0;
    for (int r = 0; r < N; ++r) {
        const float* xr = (alt && r >= N / 2) ? xa.data() : x.data();
        double acc = 0;
        for (int blk = 0; blk < K / 32; ++blk) {
            const double dv = h2f(d[(size_t) r * (K >> 5) + blk]);
            double inner = 0;
            for (int i = 0; i < 32; ++i) inner += (double) (int) q[(size_t) r * K + blk * 32 + i] * xr[blk * 32 + i];
            acc += dv * inner;
        }
        if (conv && r < Cn) {   // the conv arm claims it: y[row] untouched, cy + hist written
            const double h0 = hist0[r], h1 = hist0[Cn + r], h2 = hist0[2 * (size_t) Cn + r];
            const float* wc = &cw[(size_t) r * 4];
            double a = (double) wc[0] * h0 + (double) wc[1] * h1 + (double) wc[2] * h2 + (double) wc[3] * acc;
            const float* dc = &cdyn[(size_t) (r / (Cn / heads)) * 4];
            a += (double) dc[0] * acc + (double) dc[1] * h2 + (double) dc[2] * h1 + (double) dc[3] * h0;
            a += cres[r];
            if ((uint32_t) *reinterpret_cast<uint32_t*>(&got[r]) != 0xFEFEFEFEu) {
                std::printf("  claimed row %d: y[row] was written (%g)\n", r, got[r]); ++diffs_local;
            }
            check("mv_q8p_conv cy", r, gcy[r], a, 2e-3, 2e-4);   // the CUDA band: atol 2e-3, rtol 2e-4
            if (ghist[r] != hist0[Cn + r] || ghist[Cn + r] != hist0[2 * (size_t) Cn + r]) ++diffs_local;
            check("mv_q8p_conv hist2", r, ghist[2 * (size_t) Cn + r], acc, 2e-3, 2e-4);
        } else {
            check("mv_q8p", r, got[r], acc, 2e-3, 2e-4);
        }
    }
    std::printf("mv_q8p N=%d K=%d conv=%d alt=%d: worst %.3f of bound (%s[%zu]) %s (%lld extra)\n", N, K, (int) conv,
                (int) alt, g_worst, g_what ? g_what : "?", g_at, (g_worst < 1 && !diffs_local) ? "PASS" : "FAIL",
                diffs_local);
    return (g_worst >= 1) + (diffs_local != 0);
}

int run_decode_q8p(int n) {
    std::mt19937 rng(8000 + n);
    std::uniform_real_distribution<float> u(-4.0f, 4.0f);
    std::vector<int8_t> q(n);
    for (auto& v : q) v = (int8_t) (rng() & 0xFF);
    std::vector<uint16_t> d((size_t) n / 32);
    for (auto& v : d) v = f2h_rne(u(rng) * 0.2f);
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t dq = ar.alloc(n), dd = ar.alloc((uint64_t) d.size() * 2), dout = ar.alloc((uint64_t) n * 2);
    vk::copy_h2d((void*)(uintptr_t) dq, q.data(), n, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dd, d.data(), (uint64_t) d.size() * 2, nullptr);
    vk::fill_d((void*)(uintptr_t) dout, 0xFE, (uint64_t) n * 2, nullptr);
    ik2::k::decode_q8p_f16((const int8_t*) strata_vk_compat::wrap((vk::DevicePtr) dq),
                           (const uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dd), n,
                           (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dout), nullptr);
    std::vector<uint16_t> got(n);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dout, (uint64_t) n * 2, nullptr);
    long long diffs = 0;
    for (int i = 0; i < n; ++i)
        if (got[i] != f2h_rne(h2f(d[i >> 5]) * (float) (int) q[i])) ++diffs;
    std::printf("decode_q8p_f16 n=%d (bit-exact): %s (%lld diffs)\n", n, diffs ? "FAIL" : "PASS", diffs);
    return diffs ? 1 : 0;
}

int run_mv_f16_rows(int N, int K, int T) {
    std::mt19937 rng(7200 + N * 17 + K * 3 + T);
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);
    const int x_ld = K + 8, y_ld = N + 4;   // strided like the block path's scratch
    std::vector<float> x((size_t) T * x_ld, 0.0f);
    for (auto& v : x) v = u(rng);
    std::vector<uint16_t> w((size_t) N * K);
    for (auto& v : w) v = f2h_rne(u(rng));
    std::vector<float> yref((size_t) T * y_ld, 0.0f);
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < N; ++r) {
            double a = 0;
            for (int i = 0; i < K; ++i) a += (double) h2f(w[(size_t) r * K + i]) * x[(size_t) t * x_ld + i];
            yref[(size_t) t * y_ld + r] = (float) a;
        }
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t dw = ar.alloc((uint64_t) w.size() * 2), dx = ar.alloc((uint64_t) x.size() * 4),
                   dy = ar.alloc((uint64_t) yref.size() * 4);
    vk::copy_h2d((void*)(uintptr_t) dw, w.data(), (uint64_t) w.size() * 2, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), (uint64_t) x.size() * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) dy, 0xFE, (uint64_t) yref.size() * 4, nullptr);
    ik2::k::mv_f16_rows((const uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dw), N, K,
                        (const float*) strata_vk_compat::wrap((vk::DevicePtr) dx), x_ld, T,
                        (float*) strata_vk_compat::wrap((vk::DevicePtr) dy), y_ld, nullptr);
    std::vector<float> got(yref.size());
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dy, (uint64_t) got.size() * 4, nullptr);
    g_worst = 0;
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < N; ++r)   // the y_ld padding is never written: compare rows only
            check("mv_f16_rows", (size_t) t * y_ld + r, got[(size_t) t * y_ld + r], yref[(size_t) t * y_ld + r], 1e-3, 2e-4);
    std::printf("mv_f16_rows N=%d K=%d T=%d: worst %.3f of bound (%zu) %s\n", N, K, T, g_worst, g_at,
                g_worst < 1 ? "PASS" : "FAIL");
    return g_worst >= 1;
}

int run_limbs_rows(int T, int C) {
    std::mt19937 rng(7800 + T * 31 + C);
    std::uniform_real_distribution<float> u(-6.0f, 6.0f);
    std::vector<float> x((size_t) T * C);
    for (auto& v : x) v = u(rng);
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t dx = ar.alloc((uint64_t) x.size() * 4), dout = ar.alloc((uint64_t) x.size() * 4);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), (uint64_t) x.size() * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) dout, 0xFE, (uint64_t) x.size() * 4, nullptr);
    ik2::k::f16_limbs_rows((const float*) strata_vk_compat::wrap((vk::DevicePtr) dx), T, C,
                           (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dout), nullptr);
    std::vector<uint16_t> got((size_t) T * 2 * C);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dout, (uint64_t) got.size() * 2, nullptr);
    long long diffs = 0;
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < C; ++c) {
            const uint16_t hi = f2h_rne(x[(size_t) t * C + c]);
            if (got[(size_t) t * 2 * C + c] != hi) ++diffs;
            if (got[(size_t) t * 2 * C + C + c] != f2h_rne(x[(size_t) t * C + c] - h2f(hi))) ++diffs;
        }
    std::printf("f16_limbs_rows T=%d C=%d (bit-exact): %s (%lld diffs)\n", T, C, diffs ? "FAIL" : "PASS", diffs);
    return diffs ? 1 : 0;
}

}  // namespace

int main() {
    int bad = 0;
    bad += run_mv_f16(40, 256);          // the CUDA test's shape
    bad += run_mv_f16(128, 2304);        // the model's router width
    bad += run_mv_f16(3, 128);
    bad += run_mv_f16_rows(48, 2304, 8); // the block path: the router/dyn taps over a window
    bad += run_limbs_rows(8, 2304);
    bad += run_decode_q8p(256);
    bad += run_decode_q8p(2304 * 64);
    bad += run_mv_q8p(24, 256, false, false);
    bad += run_mv_q8p(64, 2304, false, true);    // the alt-input rows (the fused q|k|v shape)
    bad += run_mv_q8p(64, 256, true, false);     // the conv arm (claims rows [0,64))
    std::printf("ik2_mv_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
