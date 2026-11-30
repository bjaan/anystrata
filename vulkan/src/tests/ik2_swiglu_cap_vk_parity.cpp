// vulkan/src/tests/ik2_swiglu_cap_vk_parity.cpp — ik2::k::swiglu_cap / swiglu_cap_f32 at
// the CUDA test's own band (tests/ik2_kernels_test.cu:1713+: the fused gate/up+swiglu vs
// experts_gate_up + swiglu_cap_f32 — the h rows score 2e-3/1e-4, the f16 quantum).
// Reference: g = gate*sg[r], u = up*su[r], h = gcap*tanh(g/gcap) * sigmoid(g) *
// ucap*tanh(u/ucap) in double, then f2h RNE. Shapes: n x F with F even (the model's
// experts: F=1024, n up to 64), both gu forms (f16 pairs / f32), scales on and off
// (CUDA passes null sg/su -> 1).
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

double worst_ratio = 0; size_t worst_at = 0;
void check(size_t i, double got, double want) {
    const double lim = 1e-4 + 2e-3 * std::fabs(want);
    const double q = std::fabs(got - want) / lim;
    if (q > worst_ratio) { worst_ratio = q; worst_at = i; }
}

int run_case(int n, int F, bool f32_gu, bool with_scales, float gcap, float ucap) {
    std::mt19937 rng((unsigned) (n * 1009 + F * 31 + (f32_gu ? 2 : 0) + (with_scales ? 1 : 0)));
    std::uniform_real_distribution<float> u(-6.0f, 6.0f), us(0.5f, 1.5f);
    std::vector<float> guf((size_t) n * 2 * F), sg(n), su(n);
    for (auto& v : guf) v = u(rng);
    for (auto& v : sg) v = with_scales ? us(rng) : 1.0f;
    for (auto& v : su) v = with_scales ? us(rng) : 1.0f;
    std::vector<uint16_t> gu16(guf.size());
    for (size_t i = 0; i < guf.size(); ++i) gu16[i] = f2h_sse(guf[i]);
    // the reference reads the f16-rounded gu on the f16 arm (CUDA's h2f of the stored rows)
    const std::vector<float>& src = f32_gu ? guf : [&]{ std::vector<float> r(guf.size()); for (size_t i = 0; i < r.size(); ++i) r[i] = h2f_u(gu16[i]); return r; }();
    std::vector<double> want((size_t) n * F);
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < F; ++c) {
            const double g = src[(size_t) r * 2 * F + c] * (with_scales ? sg[r] : 1.0);
            const double u2 = src[(size_t) r * 2 * F + F + c] * (with_scales ? su[r] : 1.0);
            want[(size_t) r * F + c] = gcap * std::tanh(g / gcap) * (1.0 / (1.0 + std::exp(-g))) * ucap * std::tanh(u2 / ucap);
        }

    vk::Arena& a = vk::Arena::instance();
    const uint64_t gu_sz = (uint64_t) guf.size() * (f32_gu ? 4 : 2), h_sz = (uint64_t) n * F * 2;
    const uint64_t dgu = a.alloc(gu_sz), dsg = a.alloc((uint64_t) n * 4), dsu = a.alloc((uint64_t) n * 4),
                   dh = a.alloc((h_sz + 3) / 4 * 4);
    vk::copy_h2d((void*)(uintptr_t) dgu, f32_gu ? (const void*) guf.data() : (const void*) gu16.data(), gu_sz, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dsg, sg.data(), (uint64_t) n * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dsu, su.data(), (uint64_t) n * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) dh, 0xFE, (h_sz + 3) / 4 * 4, nullptr);

    if (f32_gu)
        ik2::k::swiglu_cap_f32((const float*) strata_vk_compat::wrap((vk::DevicePtr) dgu), n, F,
                               (const float*) strata_vk_compat::wrap((vk::DevicePtr) dsg),
                               (const float*) strata_vk_compat::wrap((vk::DevicePtr) dsu), gcap, ucap,
                               (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dh), nullptr);
    else
        ik2::k::swiglu_cap((const uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dgu), n, F,
                           (const float*) strata_vk_compat::wrap((vk::DevicePtr) dsg),
                           (const float*) strata_vk_compat::wrap((vk::DevicePtr) dsu), gcap, ucap,
                           (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dh), nullptr);

    std::vector<uint16_t> got(want.size());
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dh, (h_sz + 3) / 4 * 4, nullptr);
    for (size_t i = 0; i < got.size(); ++i) check(i, h2f_u(got[i]), want[i]);
    const bool pass = worst_ratio < 1.0;
    std::printf("swiglu_cap %s n=%d F=%d scales=%d: worst %.3f of the 2e-3/1e-4 f16 bound (at %zu) %s\n",
                f32_gu ? "f32" : "f16", n, F, with_scales ? 1 : 0, worst_ratio, worst_at, pass ? "PASS" : "FAIL");
    worst_ratio = 0;
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "ik2_swiglu_cap_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "ik2_swiglu_cap_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }
    int bad = 0;
    bad += run_case(8,  1024, true,  true,  50.0f, 50.0f);
    bad += run_case(64, 1024, true,  false, 50.0f, 50.0f);
    bad += run_case(8,  1024, false, true,  50.0f, 50.0f);
    bad += run_case(1,  256,  true,  true,  7.0f,  7.0f);
    std::printf("ik2_swiglu_cap_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
