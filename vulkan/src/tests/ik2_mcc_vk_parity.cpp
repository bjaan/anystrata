// vulkan/src/tests/ik2_mcc_vk_parity.cpp — ik2::k::moe_combine_conv at the CUDA test's own
// law (tests/ik2_kernels_test.cu:1243-1247): BIT-IDENTICAL to moe_combine_f32 then
// conv4_res — the two already-parity-green kernels it fuses. Both the output row and the
// rolled history compared word for word. Shapes: the CUDA test's (K=8, C=2304, a fixed
// inv permutation) with and without the residual, and C=4608.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata;

namespace {

int run(int K, int C, bool res) {
    std::mt19937 rng(6000 + C * 7 + K + (res ? 1 : 0));
    std::uniform_real_distribution<float> u(-3.0f, 3.0f);
    std::vector<float> y((size_t) K * C), wt(K), hist(3 * (size_t) C), tw((size_t) C * 4), r(res ? C : 0);
    for (auto& v : y) v = u(rng);
    for (auto& v : wt) v = u(rng) * 0.5f;
    for (auto& v : hist) v = u(rng);
    for (auto& v : tw) v = u(rng) * 0.25f;
    for (auto& v : r) v = u(rng);
    std::vector<int> inv(K);
    for (int i = 0; i < K; ++i) inv[i] = (K - 1) - i;   // a permutation over [0,K)
    vk::Arena& ar = vk::Arena::instance();
    auto F = [&](uint64_t o) { return (float*) strata_vk_compat::wrap((vk::DevicePtr) o); };
    const uint64_t dy = ar.alloc((uint64_t) y.size() * 4), dinv = ar.alloc((uint64_t) K * 4),
                   dwt = ar.alloc((uint64_t) K * 4), dha = ar.alloc((uint64_t) 3 * C * 4),
                   dhb = ar.alloc((uint64_t) 3 * C * 4), dtw = ar.alloc((uint64_t) C * 4 * 4),
                   dr = ar.alloc((uint64_t) C * 4), dtmp = ar.alloc((uint64_t) C * 4),   // dr full-size: the arena packs regions back-to-back; a 4-byte filler would misalign dtmp (the conv4 vec-arm's 16-byte contract)
                   doa = ar.alloc((uint64_t) C * 4), dob = ar.alloc((uint64_t) C * 4);
    vk::copy_h2d((void*)(uintptr_t) dy, y.data(), (uint64_t) y.size() * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dinv, inv.data(), (uint64_t) K * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dwt, wt.data(), (uint64_t) K * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dha, hist.data(), (uint64_t) 3 * C * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dhb, hist.data(), (uint64_t) 3 * C * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dtw, tw.data(), (uint64_t) C * 4 * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dr, res ? r.data() : wt.data(), (uint64_t) (res ? C : 1) * 4, nullptr);
    // arm A: the two kernels the fused one replaces (conv4_res's T=1 fused arm)
    ik2::k::moe_combine_f32(F(dy), (const int*) strata_vk_compat::wrap((vk::DevicePtr) dinv), F(dwt), 1, K, C,
                            F(dtmp), false, nullptr);
    ik2::k::conv4_res(F(dtmp), F(dha), F(dtw), nullptr, 0, 1, C, res ? F(dr) : nullptr, F(doa), nullptr);
    // arm B: the fused kernel
    ik2::k::moe_combine_conv(F(dy), (const int*) strata_vk_compat::wrap((vk::DevicePtr) dinv), F(dwt), K, C, F(dhb),
                             F(dtw), res ? F(dr) : nullptr, F(dob), nullptr);
    auto rd = [&](uint64_t o, size_t n) { std::vector<float> h(n); vk::copy_d2h(h.data(), (void*)(uintptr_t) o, n * 4, nullptr); return h; };
    auto oa = rd(doa, C), ob = rd(dob, C), ha = rd(dha, 3 * (size_t) C), hb = rd(dhb, 3 * (size_t) C);
    long long diff = 0;
    for (int i = 0; i < C; ++i) if (std::memcmp(&oa[i], &ob[i], 4) != 0) ++diff;
    for (size_t i = 0; i < ha.size(); ++i) if (std::memcmp(&ha[i], &hb[i], 4) != 0) ++diff;
    std::printf("moe_combine_conv K=%d C=%d res=%d: bit-identical to moe_combine_f32+conv4_res: %s (%lld diffs)\n",
                K, C, (int) res, diff ? "FAIL" : "PASS", diff);
    return diff ? 1 : 0;
}

}  // namespace

int main() {
    int bad = 0;
    bad += run(8, 2304, true);
    bad += run(8, 2304, false);
    bad += run(8, 4608, true);
    std::printf("ik2_mcc_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
