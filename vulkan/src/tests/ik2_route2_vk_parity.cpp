// vulkan/src/tests/ik2_route2_vk_parity.cpp — ik2::k::route_rows / route_token / route_gather.
// The laws, from the CUDA test (tests/ik2_kernels_test.cu:380-445):
//   route_rows: the picks exact (double sort with the tie rule: value desc, expert asc; the
//     picks ascending) and the weights at the 2e-5 band vs the double fold (the CUDA test's
//     own "route: the weights" bound).
//   route_token: BIT-IDENTICAL to route + route_gather (the CUDA test's law at :444) — the
//     picks, weights, blob words, tok/inv, sg/su/wt all compared word for word.
//   route_gather: exact by construction (copies + one multiply) — pinned against the host.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata;

namespace {

uint64_t wrapp(uint64_t arena_off) { return (uint64_t)(uintptr_t) strata_vk_compat::wrap((vk::DevicePtr) arena_off); }

int run_route_rows(int T, int E, int K, float scale) {
    std::mt19937 rng(1000 + T * 17 + E * 3 + K);
    std::uniform_real_distribution<float> u(-6.0f, 6.0f);
    std::vector<float> lg((size_t) T * E), bias(E);
    for (auto& v : lg) v = u(rng);
    for (auto& v : bias) v = u(rng) * 0.2f;
    // ties among the largest (the CUDA test's shape): rows 30+ flatten every 7th logit
    for (int t = std::max(0, T - 10); t < T; ++t)
        for (int e = 0; e < E; e += 7) { lg[(size_t) t * E + e] = 5.5f; bias[e] = 0.1f; }
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t dl = ar.alloc((uint64_t) lg.size() * 4), db = ar.alloc((uint64_t) E * 4);
    const uint64_t dt = ar.alloc((uint64_t) T * K * 4), dw = ar.alloc((uint64_t) T * K * 4);
    vk::copy_h2d((void*)(uintptr_t) dl, lg.data(), (uint64_t) lg.size() * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) db, bias.data(), (uint64_t) E * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) dt, 0xFE, (uint64_t) T * K * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) dw, 0xFE, (uint64_t) T * K * 4, nullptr);
    ik2::k::route_rows((const float*) strata_vk_compat::wrap((vk::DevicePtr) dl),
                       (const float*) strata_vk_compat::wrap((vk::DevicePtr) db), T, E, K, scale,
                       (int*) strata_vk_compat::wrap((vk::DevicePtr) dt),
                       (float*) strata_vk_compat::wrap((vk::DevicePtr) dw), nullptr);
    std::vector<int> top((size_t) T * K); std::vector<float> w((size_t) T * K);
    vk::copy_d2h(top.data(), (void*)(uintptr_t) dt, (uint64_t) T * K * 4, nullptr);
    vk::copy_d2h(w.data(), (void*)(uintptr_t) dw, (uint64_t) T * K * 4, nullptr);
    long long pick_bad = 0; double worst = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<std::pair<double, int>> v(E);
        for (int e = 0; e < E; ++e)
            v[e] = {-(1.0 / (1.0 + std::exp(-(double) lg[(size_t) t * E + e])) + bias[e]), e};
        std::sort(v.begin(), v.end());
        std::vector<int> pick(K);
        double sum = 0;
        for (int i = 0; i < K; ++i) pick[i] = v[i].second;
        std::sort(pick.begin(), pick.end());
        for (int i = 0; i < K; ++i) sum += 1.0 / (1.0 + std::exp(-(double) lg[(size_t) t * E + pick[i]]));
        for (int i = 0; i < K; ++i) {
            if (top[(size_t) t * K + i] != pick[i]) ++pick_bad;
            const double want = 1.0 / (1.0 + std::exp(-(double) lg[(size_t) t * E + pick[i]])) / (sum + 1e-20) * scale;
            const double rel = std::fabs(w[(size_t) t * K + i] - want) / (2e-5 + 2e-5 * std::fabs(want));
            if (rel > worst) worst = rel;
        }
    }
    std::printf("route_rows T=%d E=%d K=%d: picks %s, worst %.3g of band %s\n", T, E, K,
                pick_bad ? "FAIL" : "OK", worst, worst > 1.0 ? "FAIL" : "PASS");
    return (pick_bad != 0) + (worst > 1.0);
}

int run_token_vs_route_gather(int E, int K) {
    // the CUDA test's law: route_token == route + route_gather to the BIT, ties included
    std::mt19937 rng(2000 + E * 7 + K);
    std::uniform_real_distribution<float> u(-6.0f, 6.0f);
    std::vector<float> bias(E), sgt(E), sut(E), sdt(E);
    for (auto& v : bias) v = u(rng) * 0.2f;
    for (auto& v : sgt) v = u(rng) * 2.0f;
    for (auto& v : sut) v = u(rng) * 2.0f;
    for (auto& v : sdt) v = u(rng) * 2.0f;
    std::vector<uint64_t> tab(E);
    for (int e = 0; e < E; ++e) tab[e] = 0x1000ull + 64ull * e;   // the CUDA test's fake pointers
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t dtab = ar.alloc((uint64_t) E * 8);
    vk::copy_h2d((void*)(uintptr_t) dtab, tab.data(), (uint64_t) E * 8, nullptr);
    long long diffs = 0;
    for (int t = 0; t < 40; ++t) {
        std::vector<float> row(E);
        for (auto& v : row) v = u(rng);
        std::vector<float> b2 = bias;
        if (t >= 30) for (int e = 0; e < E; e += 7) { row[e] = 5.5f; b2[e] = 0.1f; }
        const uint64_t dl = ar.alloc((uint64_t) E * 4), db = ar.alloc((uint64_t) E * 4);
        vk::copy_h2d((void*)(uintptr_t) dl, row.data(), (uint64_t) E * 4, nullptr);
        vk::copy_h2d((void*)(uintptr_t) db, b2.data(), (uint64_t) E * 4, nullptr);
        const uint64_t dsg = ar.alloc((uint64_t) E * 4), dsu = ar.alloc((uint64_t) E * 4),
                       dsd = ar.alloc((uint64_t) E * 4);
        vk::copy_h2d((void*)(uintptr_t) dsg, sgt.data(), (uint64_t) E * 4, nullptr);
        vk::copy_h2d((void*)(uintptr_t) dsu, sut.data(), (uint64_t) E * 4, nullptr);
        vk::copy_h2d((void*)(uintptr_t) dsd, sdt.data(), (uint64_t) E * 4, nullptr);
        auto mk = [&](int n, int b) { return ar.alloc((uint64_t) n * b); };
        const uint64_t t1 = mk(K, 4), w1 = mk(K, 4), b1 = mk(K, 8), k1 = mk(K, 4), i1 = mk(K, 4),
                       g1 = mk(K, 4), u1 = mk(K, 4), x1 = mk(K, 4);
        const uint64_t t2 = mk(K, 4), w2 = mk(K, 4), b2o = mk(K, 8), k2 = mk(K, 4), i2 = mk(K, 4),
                       g2 = mk(K, 4), u2 = mk(K, 4), x2 = mk(K, 4);
        for (uint64_t q : {t1, w1, b1, k1, i1, g1, u1, x1, t2, w2, b2o, k2, i2, g2, u2, x2})
            vk::fill_d((void*)(uintptr_t) q, 0xFE, q == b1 || q == b2o ? (uint64_t) K * 8 : (uint64_t) K * 4, nullptr);
        auto F = [&](uint64_t o) { return (float*) strata_vk_compat::wrap((vk::DevicePtr) o); };
        auto I = [&](uint64_t o) { return (int*) strata_vk_compat::wrap((vk::DevicePtr) o); };
        auto U8 = [&](uint64_t o) { return (const uint8_t*) strata_vk_compat::wrap((vk::DevicePtr) o); };
        auto U8P = [&](uint64_t o) { return (const uint8_t* const*) strata_vk_compat::wrap((vk::DevicePtr) o); };
        // arm A: route (the warp arm, already parity-green) then route_gather
        ik2::k::route((const float*) strata_vk_compat::wrap((vk::DevicePtr) dl),
                      (const float*) strata_vk_compat::wrap((vk::DevicePtr) db), 1, E, K, 8.0f, I(t1), F(w1), nullptr);
        ik2::k::route_gather(I(t1), F(w1), U8P(dtab), F(dsg), F(dsu), F(dsd), K, K,
                             (const uint8_t**) strata_vk_compat::wrap((vk::DevicePtr) b1), I(k1), I(i1),
                             F(g1), F(u1), F(x1), nullptr);
        // arm B: the fused route_token
        ik2::k::route_token((const float*) strata_vk_compat::wrap((vk::DevicePtr) dl),
                            (const float*) strata_vk_compat::wrap((vk::DevicePtr) db), E, K, 8.0f, U8P(dtab),
                            F(dsg), F(dsu), F(dsd), I(t2), F(w2),
                            (const uint8_t**) strata_vk_compat::wrap((vk::DevicePtr) b2o), I(k2), I(i2),
                            F(g2), F(u2), F(x2), nullptr, nullptr, 0, nullptr, false, nullptr);
        auto cmp = [&](uint64_t a, uint64_t b, int bytes, const char* nm) {
            std::vector<uint8_t> ha(bytes), hb(bytes);
            vk::copy_d2h(ha.data(), (void*)(uintptr_t) a, bytes, nullptr);
            vk::copy_d2h(hb.data(), (void*)(uintptr_t) b, bytes, nullptr);
            if (std::memcmp(ha.data(), hb.data(), bytes) != 0) {
                ++diffs;
                std::printf("  token-vs-route+gather: %s differs at token %d\n", nm, t);
            }
        };
        cmp(t1, t2, K * 4, "top"); cmp(w1, w2, K * 4, "w"); cmp(b1, b2o, K * 8, "blob");
        cmp(k1, k2, K * 4, "tok"); cmp(i1, i2, K * 4, "inv"); cmp(g1, g2, K * 4, "sg");
        cmp(u1, u2, K * 4, "su"); cmp(x1, x2, K * 4, "wt");
    }
    std::printf("route_token == route+route_gather (bit, E=%d K=%d, 40 tokens w/ ties): %s (%lld diffs)\n",
                E, K, diffs ? "FAIL" : "PASS", diffs);
    return diffs != 0;
}

int run_gather_exact(int E, int K) {
    std::mt19937 rng(2500 + E);
    std::uniform_real_distribution<float> u(-5.0f, 5.0f);
    const int S = K;
    std::vector<int> top(S);
    for (auto& v : top) v = (int) (rng() % (unsigned) E);
    std::vector<float> w(S), sgt(E), sut(E), sdt(E);
    for (auto& v : w) v = u(rng);
    for (auto& v : sgt) v = u(rng);
    for (auto& v : sut) v = u(rng);
    for (auto& v : sdt) v = u(rng);
    std::vector<uint64_t> tab(E);
    for (int e = 0; e < E; ++e) tab[e] = 0x2000ull + 128ull * e;
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t dtop = ar.alloc(S * 4), dw = ar.alloc(S * 4), dtab = ar.alloc((uint64_t) E * 8);
    const uint64_t dsg = ar.alloc((uint64_t) E * 4), dsu = ar.alloc((uint64_t) E * 4), dsd = ar.alloc((uint64_t) E * 4);
    const uint64_t ob = ar.alloc(S * 8), ot = ar.alloc(S * 4), oi = ar.alloc(S * 4);
    const uint64_t os = ar.alloc(S * 4), ou = ar.alloc(S * 4), ow = ar.alloc(S * 4);
    vk::copy_h2d((void*)(uintptr_t) dtop, top.data(), S * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dw, w.data(), S * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dtab, tab.data(), (uint64_t) E * 8, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dsg, sgt.data(), (uint64_t) E * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dsu, sut.data(), (uint64_t) E * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dsd, sdt.data(), (uint64_t) E * 4, nullptr);
    for (uint64_t q : {ob, ot, oi, os, ou, ow})
        vk::fill_d((void*)(uintptr_t) q, 0xFE, q == ob ? (uint64_t) S * 8 : (uint64_t) S * 4, nullptr);
    auto F = [&](uint64_t o) { return (float*) strata_vk_compat::wrap((vk::DevicePtr) o); };
    auto I = [&](uint64_t o) { return (int*) strata_vk_compat::wrap((vk::DevicePtr) o); };
    ik2::k::route_gather(I(dtop), F(dw),
                         (const uint8_t* const*) strata_vk_compat::wrap((vk::DevicePtr) dtab),
                         F(dsg), F(dsu), F(dsd), S, K,
                         (const uint8_t**) strata_vk_compat::wrap((vk::DevicePtr) ob), I(ot), I(oi),
                         F(os), F(ou), F(ow), nullptr);
    long long diffs = 0;
    auto rd = [&](uint64_t q, int bytes) { std::vector<uint8_t> h(bytes); vk::copy_d2h(h.data(), (void*)(uintptr_t) q, bytes, nullptr); return h; };
    auto hb = rd(ob, S * 8), ht = rd(ot, S * 4), hi = rd(oi, S * 4),
         hs = rd(os, S * 4), hu = rd(ou, S * 4), hw = rd(ow, S * 4);
    for (int i = 0; i < S; ++i) {
        const uint64_t want_b = tab[top[i]];
        uint64_t got_b; std::memcpy(&got_b, hb.data() + i * 8, 8);
        if (got_b != want_b) ++diffs;
        if (((int*) ht.data())[i] != i / K) ++diffs;
        if (((int*) hi.data())[i] != i) ++diffs;
        if (std::memcmp(hs.data() + i * 4, &sgt[top[i]], 4) != 0) ++diffs;
        if (std::memcmp(hu.data() + i * 4, &sut[top[i]], 4) != 0) ++diffs;
        const float want_w = w[i] * sdt[top[i]];
        if (std::memcmp(hw.data() + i * 4, &want_w, 4) != 0) ++diffs;
    }
    std::printf("route_gather (exact tables, E=%d K=%d): %s (%lld diffs)\n", E, K, diffs ? "FAIL" : "PASS", diffs);
    return diffs != 0;
}

}  // namespace

int main() {
    int bad = 0;
    bad += run_route_rows(300, 128, 8, 8.0f);   // the model's E; ties in the last rows
    bad += run_route_rows(12, 256, 8, 1.0f);
    bad += run_token_vs_route_gather(128, 8);
    bad += run_gather_exact(128, 8);
    std::printf("ik2_route2_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
