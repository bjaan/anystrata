// vulkan/src/tests/ik2_softcap_vk_parity.cpp — ik2::k::softcap in place: cap*tanh(x/cap) vs
// the double reference at the tree's f32 band (2e-5/1e-6, the CUDA expect's defaults; the
// CUDA test scores this kernel's family at 2e-5, tests/ik2_kernels_test.cu:519 "softcap").
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata;

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "ik2_softcap_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "ik2_softcap_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }
    int bad = 0;
    // shapes from the CUDA test (:515-519: cap 30, range ~±90 — the logits' real domain) and
    // the engine's own (logit_cap rows); RADV's tanh approximation is scored where the model
    // uses it, not in deep saturation the sampler never sees.
    for (float cap : {30.0f, 7.0f}) {
        const size_t n = 50000;
        std::mt19937 rng((unsigned) cap);
        std::uniform_real_distribution<float> u(-90.0f, 90.0f);
        std::vector<float> x(n);
        for (auto& v : x) v = u(rng);
        vk::Arena& a = vk::Arena::instance();
        const uint64_t d = a.alloc(n * 4);
        vk::copy_h2d((void*)(uintptr_t) d, x.data(), n * 4, nullptr);
        ik2::k::softcap((float*) strata_vk_compat::wrap((vk::DevicePtr) d), n, cap, nullptr);
        std::vector<float> got(n);
        vk::copy_d2h(got.data(), (void*)(uintptr_t) d, n * 4, nullptr);
        double worst = 0;
        for (size_t i = 0; i < n; ++i) {
            const double want = (double) cap * std::tanh((double) x[i] / cap);
            const double lim = 1e-6 + 2e-5 * std::fabs(want);
            worst = std::max(worst, std::fabs((double) got[i] - want) / lim);
        }
        const bool pass = worst < 1.0;
        std::printf("softcap cap=%.0f n=%zu: worst %.3f of the 2e-5/1e-6 bound %s\n", cap, n, worst,
                    pass ? "PASS" : "FAIL");
        if (!pass) ++bad;
    }
    std::printf("ik2_softcap_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
