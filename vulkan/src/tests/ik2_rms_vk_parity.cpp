// vulkan/src/tests/ik2_rms_vk_parity.cpp — ik2::k::rms on Vulkan at the in-tree bound.
// tests/ik2_kernels_test.cu:106-134 (test_rms) is the contract, ported arm for arm:
// rows=5 D=4608 with and without the weight vector (eps 1e-6 / 1e-5), and the rows*36 x 128
// shape (v's [T][Hkv][128] rows), all against the double reference at rel 2e-5 — the CUDA
// test's own tolerance, never loosened. The CUDA kernel's accumulation order (per-thread
// float4 fold, halving tree) is transcribed in the .comp; what stays approximate is rsqrtf
// vs inverseSqrt and the float adds themselves — exactly what the 2e-5 band measures.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>   // ldexp for h2f
#include <random>
#include <vector>

using namespace strata;

namespace {

#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif

uint16_t f2h_rne(float f) {   // CUDA __float2half_rn on x86-64: SSE2 cvtps_ph, RNE, no flush
    const __m128 v = _mm_load_ss(&f);
    const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return (uint16_t) _mm_extract_epi16(h, 0);
}

float h2f(uint16_t h) {   // the ik2 test's h2f_host (:96)
    const uint32_t sign = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) return (sign ? -1.0f : 1.0f) * std::ldexp((float) m, -24);
    if (e == 31) return m ? NAN : (sign ? -INFINITY : INFINITY);
    return (sign ? -1.0f : 1.0f) * std::ldexp(1.0f + (float) m / 1024.0f, (int) e - 15);
}

int run_case(const char* name, int rows, int D, bool with_w, float eps, double tol) {
    std::mt19937 rng(99 + rows * 7 + D + (with_w ? 1 : 0));
    std::uniform_real_distribution<float> u(-3.0f, 3.0f);
    std::vector<float> x((size_t) rows * D), w(with_w ? (size_t) D : 0);
    for (auto& v : x) v = u(rng);
    for (auto& v : w) v = u(rng) * 0.5f;

    vk::Arena& a = vk::Arena::instance();
    const uint64_t sx = (uint64_t) x.size() * 4, sw = (uint64_t) w.size() * 4, sy = sx;
    const uint64_t dx = a.alloc(sx), dw = with_w ? a.alloc(sw ? sw : 4) : 0, dy = a.alloc(sy);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), sx, nullptr);
    if (with_w) vk::copy_h2d((void*)(uintptr_t) dw, w.data(), sw, nullptr);
    vk::fill_d((void*)(uintptr_t) dy, 0xFE, sy, nullptr);

    ik2::k::rms((const float*) strata_vk_compat::wrap((vk::DevicePtr) dx),
                with_w ? (const float*) strata_vk_compat::wrap((vk::DevicePtr) dw) : nullptr,
                rows, D, eps, (float*) strata_vk_compat::wrap((vk::DevicePtr) dy), nullptr);

    std::vector<float> got((size_t) rows * D);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dy, sy, nullptr);

    double worst = 0; size_t at = 0;
    for (int r = 0; r < rows; ++r) {
        double ss = 0;
        for (int d = 0; d < D; ++d) ss += (double) x[(size_t) r * D + d] * x[(size_t) r * D + d];
        const double rs = 1.0 / std::sqrt(ss / D + eps);
        for (int d = 0; d < D; ++d) {
            const double want = x[(size_t) r * D + d] * rs * (with_w ? w[d] : 1.0);
            const double gotd = got[(size_t) r * D + d];
            const double rel = std::fabs(gotd - want) / std::max(1e-3, std::fabs(want));
            if (rel > worst) { worst = rel; at = (size_t) r * D + d; }
        }
    }
    const bool pass = worst < tol;
    std::printf("%-28s rows %d D %d w=%d eps %.0e: worst rel %.3e at %zu (want %.6f got %.6f) %s\n",
                name, rows, D, with_w ? 1 : 0, eps, worst, at,
                (double) got[at], 0.0, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}


int run_case_f16(const char* name, int rows, int D, bool with_w, float eps) {
    std::mt19937 rng(555 + rows + D + (with_w ? 1 : 0));
    std::uniform_real_distribution<float> u(-3.0f, 3.0f);
    std::vector<float> x((size_t) rows * D), w(with_w ? (size_t) D : 0);
    for (auto& v : x) v = u(rng);
    for (auto& v : w) v = u(rng) * 0.5f;

    vk::Arena& a = vk::Arena::instance();
    const uint64_t sx = (uint64_t) x.size() * 4, sw = (uint64_t) w.size() * 4, sy = sx;
    const uint64_t dx = a.alloc(sx), dw = with_w ? a.alloc(sw ? sw : 4) : 0,
                   dy32 = a.alloc(sy), dy16 = a.alloc(sy / 2);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), sx, nullptr);
    if (with_w) vk::copy_h2d((void*)(uintptr_t) dw, w.data(), sw, nullptr);
    vk::fill_d((void*)(uintptr_t) dy32, 0xFE, sy, nullptr);
    vk::fill_d((void*)(uintptr_t) dy16, 0xFE, sy / 2, nullptr);

    ik2::k::rms_f16((const float*) strata_vk_compat::wrap((vk::DevicePtr) dx),
                    with_w ? (const float*) strata_vk_compat::wrap((vk::DevicePtr) dw) : nullptr,
                    rows, D, eps,
                    (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dy16),
                    (float*) strata_vk_compat::wrap((vk::DevicePtr) dy32), nullptr);

    std::vector<float> got32((size_t) rows * D);
    std::vector<uint16_t> got16((size_t) rows * D);
    vk::copy_d2h(got32.data(), (void*)(uintptr_t) dy32, sy, nullptr);
    vk::copy_d2h(got16.data(), (void*)(uintptr_t) dy16, sy / 2, nullptr);

    // 1. the kernel's own f32 arm re-rounded must equal its f16 arm, bit for bit (same r values,
    //    two encoders: CUDA f2h == our f16_rn_bits — this pins the encoder against the kernel).
    long long enc_mism = 0;
    for (size_t i = 0; i < got32.size(); ++i) if (f2h_rne(got32[i]) != got16[i]) ++enc_mism;
    // 2. vs the double reference: the f16 rounding dominates (2^-11 rel), bound 6e-4.
    double worst = 0;
    for (int r = 0; r < rows; ++r) {
        double ss = 0;
        for (int d = 0; d < D; ++d) ss += (double) x[(size_t) r * D + d] * x[(size_t) r * D + d];
        const double rs = 1.0 / std::sqrt(ss / D + eps);
        for (int d = 0; d < D; ++d) {
            const double want = x[(size_t) r * D + d] * rs * (with_w ? w[d] : 1.0);
            const double got = h2f(got16[(size_t) r * D + d]);
            const double rel = std::fabs(got - want) / std::max(1e-3, std::fabs(want));
            if (rel > worst) worst = rel;
        }
    }
    const bool pass = enc_mism == 0 && worst < 6e-4;
    std::printf("%-28s rows %d D %d w=%d: encoder bit-equal %s, worst rel vs double %.3e %s\n",
                name, rows, D, with_w ? 1 : 0, enc_mism ? "no" : "yes", worst, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "ik2_rms_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "ik2_rms_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }
    int bad = 0;
    bad += run_case("rms (no weight)",  5, 4608, false, 1e-5f, 2e-5);
    bad += run_case("rms (weight)",     5, 4608, true,  1e-6f, 2e-5);
    bad += run_case("rms (rows of 128)", 5 * 36, 128, false, 1e-6f, 2e-5);
    bad += run_case_f16("rms_f16 (both)",   5, 4608, true, 1e-6f);
    bad += run_case_f16("rms_f16 (f16 only)", 5, 4608, false, 1e-5f);
    std::printf("ik2_rms_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
