// vulkan/src/tests/ik2_gate_mul_vk_parity.cpp — ik2::k::gate_mul / gate_mul_f16 at the
// CUDA test's own bound (tests/ik2_kernels_test.cu:520-525: o/(1+exp(-g)) vs the double
// reference, 2e-5; and the :1604 case table: f16-only vs f16+f32, non-mult4 sizes incl.
// n < 4 — the tail arm). o16 alignment: the arena is always 16-byte aligned, so the CUDA
// unaligned-off16 case cannot arise here (the launcher's contract; documented).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <x86intrin.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata;

namespace {

float h2f_u(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) return (sign ? -1.0f : 1.0f) * std::ldexp((float) m, -24);
    if (e == 31) return m ? NAN : (sign ? -INFINITY : INFINITY);
    return (sign ? -1.0f : 1.0f) * std::ldexp(1.0f + (float) m / 1024.0f, (int) e - 15);
}

int run_case(size_t n, bool w16, bool w32) {
    std::mt19937 rng((unsigned) (n * 31 + (w16 ? 2 : 0) + (w32 ? 1 : 0)));
    std::uniform_real_distribution<float> uo(-3.0f, 3.0f), ug(-8.0f, 8.0f);
    std::vector<float> o(n), g(n);
    for (auto& v : o) v = uo(rng);
    for (auto& v : g) v = ug(rng);
    std::vector<double> want(n);
    for (size_t i = 0; i < n; ++i) want[i] = (double) o[i] / (1.0 + std::exp(-(double) g[i]));

    vk::Arena& a = vk::Arena::instance();
    const uint64_t so = n * 4;
    const uint64_t d_o = a.alloc(so), d_g = a.alloc(so), d_16 = a.alloc((n + 1) / 2 * 4);
    vk::copy_h2d((void*)(uintptr_t) d_o, o.data(), so, nullptr);
    vk::copy_h2d((void*)(uintptr_t) d_g, g.data(), so, nullptr);
    vk::fill_d((void*)(uintptr_t) d_16, 0xFE, (n + 1) / 2 * 4, nullptr);

    float* ow = (float*) strata_vk_compat::wrap((vk::DevicePtr) d_o);
    const float* gw = (const float*) strata_vk_compat::wrap((vk::DevicePtr) d_g);
    uint16_t* w16p = w16 ? (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) d_16) : nullptr;
    if (w16) ik2::k::gate_mul_f16(ow, gw, n, w16p, w32, nullptr);
    else     ik2::k::gate_mul(ow, gw, n, nullptr);

    double worst = 0; size_t at = 0;
    if (w32) {
        std::vector<float> got(n);
        vk::copy_d2h(got.data(), (void*)(uintptr_t) d_o, so, nullptr);
        for (size_t i = 0; i < n; ++i) {
            const double lim = 1e-6 + 2e-5 * std::fabs(want[i]);
            const double q = std::fabs((double) got[i] - want[i]) / lim;
            if (q > worst) { worst = q; at = i; }
        }
    }
    if (w16) {   // the f16 quantum band the tree uses for f16 outputs (2e-3, 1e-4)
        std::vector<uint16_t> got16(n);
        vk::copy_d2h(got16.data(), (void*)(uintptr_t) d_16, (n + 1) / 2 * 4, nullptr);
        for (size_t i = 0; i < n; ++i) {
            const double lim = 1e-4 + 2e-3 * std::fabs(want[i]);
            const double q = std::fabs((double) h2f_u(got16[i]) - want[i]) / lim;
            if (q > worst) { worst = q; at = i; }
        }
    }
    const bool pass = worst < 1.0;
    std::printf("gate_mul n=%zu f16=%d f32=%d: worst %.3f of bound (at %zu) %s\n",
                n, w16 ? 1 : 0, w32 ? 1 : 0, worst, at, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "ik2_gate_mul_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "ik2_gate_mul_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }
    int bad = 0;
    bad += run_case(4096, false, true);    // gate_mul (the CUDA test's size)
    bad += run_case(4096, true,  false);   // f16 only
    bad += run_case(4096, true,  true);    // f16 + f32
    bad += run_case(1023, true,  true);    // non-mult4: the tail arm
    bad += run_case(3,    true,  true);    // n < 4: one block, all tail
    bad += run_case(1,    true,  false);   // n = 1
    std::printf("ik2_gate_mul_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
