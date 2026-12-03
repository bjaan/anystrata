// vulkan/src/tests/ik2_moe16_cha_vk_parity.cpp — ik2::k::moe_combine (f16 y) and
// ik2::k::conv_hist_after.
//   moe_combine: the CUDA test's own shape + band (tests/ik2_kernels_test.cu:490-511:
//     T=11 K=8 C=2304, shuffled inv, add and overwrite arms, double reference at 2e-5 abs /
//     2e-4 rel — never loosened).
//   conv_hist_after: pure row moves — BIT-EXACT vs the host (no arithmetic).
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

float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) return (sign ? -1.0f : 1.0f) * std::ldexp((float) m, -24);
    if (e == 31) return m ? NAN : (sign ? -INFINITY : INFINITY);
    return (sign ? -1.0f : 1.0f) * std::ldexp(1.0f + (float) m / 1024.0f, (int) e - 15);
}
uint16_t f2h_bits(float f) {   // RNE f32->f16 (the reference feeds the kernel's input rows)
    const uint32_t b = (uint32_t) *reinterpret_cast<uint32_t*>(&f);
    const uint32_t sign = (b >> 16) & 0x8000;
    int32_t exp = (int32_t)((b >> 23) & 0xFF) - 127 + 15;
    uint32_t man = b & 0x7FFFFF;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00);
    if (exp <= 0) { man |= 0x800000; uint32_t sh = (1 - exp) + 13; uint32_t h = sh >= 32 ? 0 : man >> sh;
        uint32_t rem = sh >= 32 ? 0 : (man & ((1u << sh) - 1));
        if (sh < 32 && (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (h & 1)))) h++;
        return (uint16_t)(sign | h); }
    uint32_t hm = man >> 13, rem = man & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (hm & 1))) { hm++; if (hm == 0x400) { hm = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00); } }
    return (uint16_t)(sign | (exp << 10) | hm);
}

int run_moe_combine(int T, int K, int C, bool add) {
    std::mt19937 rng(900 + T * 7 + K + C * 3 + (add ? 1 : 0));
    std::uniform_real_distribution<float> u(-5.0f, 5.0f);
    std::vector<float> yf((size_t) T * K * C);
    for (auto& v : yf) v = u(rng);
    std::vector<uint16_t> y(yf.size());
    for (size_t i = 0; i < y.size(); ++i) y[i] = f2h_bits(yf[i]);
    std::vector<int> inv((size_t) T * K);
    for (size_t i = 0; i < inv.size(); ++i) inv[i] = (int) i;
    std::shuffle(inv.begin(), inv.end(), rng);
    std::vector<float> wt((size_t) T * K), base((size_t) T * C);
    for (auto& v : wt) v = u(rng) * 0.5f;
    for (auto& v : base) v = u(rng);
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t sy = (uint64_t) y.size() * 2, sinv = (uint64_t) inv.size() * 4,
                   sout = (uint64_t) base.size() * 4;
    const uint64_t dy = ar.alloc(sy), di = ar.alloc(sinv), dw = ar.alloc(sinv), do_ = ar.alloc(sout);
    vk::copy_h2d((void*)(uintptr_t) dy, y.data(), sy, nullptr);
    vk::copy_h2d((void*)(uintptr_t) di, inv.data(), sinv, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dw, wt.data(), sinv, nullptr);
    vk::copy_h2d((void*)(uintptr_t) do_, base.data(), sout, nullptr);
    ik2::k::moe_combine((const uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dy),
                        (const int*) strata_vk_compat::wrap((vk::DevicePtr) di),
                        (const float*) strata_vk_compat::wrap((vk::DevicePtr) dw),
                        T, K, C, (float*) strata_vk_compat::wrap((vk::DevicePtr) do_), add, nullptr);
    std::vector<float> got(base.size());
    vk::copy_d2h(got.data(), (void*)(uintptr_t) do_, sout, nullptr);
    double worst = 0; size_t at = 0;
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < C; ++c) {
            double a = add ? base[(size_t) t * C + c] : 0.0;
            for (int k = 0; k < K; ++k)
                a += (double) wt[(size_t) t * K + k] * h2f(y[(size_t) inv[(size_t) t * K + k] * C + c]);
            const double err = std::fabs(got[(size_t) t * C + c] - a);
            const double rel = err / (2e-5 + 2e-4 * std::fabs(a));   // the CUDA test's band
            if (rel > worst) { worst = rel; at = (size_t) t * C + c; }
        }
    std::printf("moe_combine f16 T=%d K=%d C=%d add=%d: worst %.3g of band %s (at %zu)\n",
                T, K, C, (int) add, worst, worst > 1.0 ? "FAIL" : "PASS", at);
    return worst > 1.0;
}

int run_conv_hist(int T, int C) {
    std::mt19937 rng(950 + T * 13 + C);
    std::uniform_real_distribution<float> u(-4.0f, 4.0f);
    std::vector<float> old_(3 * (size_t) C), x((size_t) T * C);
    for (auto& v : old_) v = u(rng);
    for (auto& v : x) v = u(rng);
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t so = (uint64_t) old_.size() * 4, sx = (uint64_t) x.size() * 4;
    const uint64_t dold = ar.alloc(so), dx = ar.alloc(sx), dh = ar.alloc(so);
    vk::copy_h2d((void*)(uintptr_t) dold, old_.data(), so, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), sx, nullptr);
    vk::fill_d((void*)(uintptr_t) dh, 0xFE, so, nullptr);
    ik2::k::conv_hist_after((const float*) strata_vk_compat::wrap((vk::DevicePtr) dold),
                            (const float*) strata_vk_compat::wrap((vk::DevicePtr) dx),
                            T, C, (float*) strata_vk_compat::wrap((vk::DevicePtr) dh), nullptr);
    std::vector<float> got(3 * (size_t) C);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dh, so, nullptr);
    long long diffs = 0;
    for (int j = 0; j < 3; ++j) {
        const int r = T + j;
        const float* src = r < 3 ? old_.data() + (size_t) r * C : x.data() + (size_t) (r - 3) * C;
        for (int c = 0; c < C; ++c) if (std::memcmp(&got[(size_t) j * C + c], src + c, 4) != 0) ++diffs;
    }
    std::printf("conv_hist_after T=%d C=%d (bit-exact) %s (%lld diffs)\n",
                T, C, diffs ? "FAIL" : "PASS", diffs);
    return diffs != 0;
}

}  // namespace

int main() {
    int bad = 0;
    bad += run_moe_combine(11, 8, 2304, false);
    bad += run_moe_combine(11, 8, 2304, true);
    bad += run_moe_combine(3, 8, 4608, false);
    bad += run_conv_hist(5, 2304);   // T >= 3: rows from x
    bad += run_conv_hist(1, 128);    // T < 3: rows still from old (the wrap shape)
    bad += run_conv_hist(8, 4608);
    std::printf("ik2_moe16_cha_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
