// vulkan/src/tests/ik2_route_vk_parity.cpp — ik2::k::route at the CUDA test's own bound
// (tests/ik2_kernels_test.cu:380-405: T=300 E=384 K=8, picks = the sorted top-K set in
// ascending order, weights vs the double reference at 2e-5). The tie rule is the contract:
// CUDA's argmax takes the LOWER expert id on equal values (the model's router runs on
// f32-equal logits regularly). Extra arms: dense ties (every 7th score forced equal, the
// CUDA test's :417 trick) and the model's real E=128/K=8 shape.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

using namespace strata;

namespace {

double worst_ratio = 0; const char* worst_what = "";
void checkw(size_t i, double got, double want) {
    const double lim = 1e-6 + 2e-5 * std::fabs(want);
    const double q = std::fabs(got - want) / lim;
    if (q > worst_ratio) { worst_ratio = q; worst_what = "w"; (void) i; }
}

int run_case(int T, int E, int K, float scale, bool dense_ties) {
    std::mt19937 rng((unsigned) (T * 131 + E * 17 + K + (dense_ties ? 1000 : 0)));
    std::uniform_real_distribution<float> u(-6.0f, 6.0f);
    std::vector<float> lg((size_t) T * E), bias(E);
    for (auto& v : lg) v = u(rng);
    for (auto& v : bias) v = u(rng) * 0.2f;
    if (dense_ties)
        for (int t = 0; t < T; ++t)
            for (int e = 0; e < E; e += 7) lg[(size_t) t * E + e] = 5.5f;

    vk::Arena& a = vk::Arena::instance();
    const uint64_t dl = a.alloc((uint64_t) lg.size() * 4), db = a.alloc((uint64_t) E * 4),
                   dt = a.alloc((uint64_t) T * K * 4), dw = a.alloc((uint64_t) T * K * 4);
    vk::copy_h2d((void*)(uintptr_t) dl, lg.data(), (uint64_t) lg.size() * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) db, bias.data(), (uint64_t) E * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) dt, 0xFF, (uint64_t) T * K * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) dw, 0xFF, (uint64_t) T * K * 4, nullptr);

    ik2::k::route((const float*) strata_vk_compat::wrap((vk::DevicePtr) dl),
                  (const float*) strata_vk_compat::wrap((vk::DevicePtr) db),
                  T, E, K, scale, (int*) strata_vk_compat::wrap((vk::DevicePtr) dt),
                  (float*) strata_vk_compat::wrap((vk::DevicePtr) dw), nullptr);

    std::vector<int> top((size_t) T * K);
    std::vector<float> w((size_t) T * K);
    vk::copy_d2h(top.data(), (void*)(uintptr_t) dt, (uint64_t) top.size() * 4, nullptr);
    vk::copy_d2h(w.data(), (void*)(uintptr_t) dw, (uint64_t) w.size() * 4, nullptr);

    // reference: the SAME f32 scores (the CUDA kernel's arithmetic in f32), sorted with the
    // CUDA tie rule (value desc, then index asc), take K, sort ascending, then the weight
    // sum in double (the CUDA test's expectation: picks exact, weights 2e-5 vs double).
    auto sig = [](float x) { return 1.0 / (1.0 + std::exp(-(double) x)); };
    (void) sig;
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        // exact comparison on the f32 value the CUDA kernel holds: reproduce in f32
        std::vector<std::pair<float, int>> vf(E);
        for (int e = 0; e < E; ++e) {
            const float f = 1.0f / (1.0f + std::exp(-lg[(size_t) t * E + e])) + bias[e];
            vf[e] = {f, e};
        }
        std::stable_sort(vf.begin(), vf.end(), [](auto& a, auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        std::vector<int> pick(K);
        for (int i = 0; i < K; ++i) pick[i] = vf[i].second;
        std::sort(pick.begin(), pick.end());
        double sum = 0;
        for (int i = 0; i < K; ++i) sum += sig(lg[(size_t) t * E + pick[i]]);
        for (int i = 0; i < K; ++i) {
            if (top[(size_t) t * K + i] != pick[i]) { ++bad; continue; }
            const double want = sig(lg[(size_t) t * E + pick[i]]) / (sum + 1e-20) * scale;
            checkw((size_t) t * K + i, w[(size_t) t * K + i], want);
        }
    }
    const bool pass = bad == 0 && worst_ratio < 1.0;
    std::printf("route T=%d E=%d K=%d ties=%d: picks bad %d, worst weight %.3f of bound %s\n",
                T, E, K, dense_ties ? 1 : 0, bad, worst_ratio, pass ? "PASS" : "FAIL");
    worst_ratio = 0;
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "ik2_route_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "ik2_route_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }
    int bad = 0;
    bad += run_case(300, 384, 8, 8.0f, false);   // the CUDA test's shape (warp arm: E<=512)
    bad += run_case(300, 384, 8, 8.0f, true);    // dense ties: the CUDA tie rule
    bad += run_case(8, 128, 8, 1.0f, false);     // the model's E=128
    std::printf("ik2_route_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
