// vulkan/src/tests/ik2_unpack_segments_vk_parity.cpp — the migrated internal pair
// (main_vk.cpp's forwards) against the CUDA bodies of ik2_main.cu:498-523. The scatter is pure
// data movement: the contract is bit-exact placement, so the reference is the CUDA kernel's own
// arithmetic re-run on the host (segment bounds, row strides, both arms). Shapes from the
// engine's call sites (main_vk.cpp:1547-1605): the fused qkv splits, T = 1..8, widths HD/KD/HR
// (4608*28/…, 128-multiples), plus a deliberately odd-width scalar-arm case.
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata;

extern "C" void ik2vk_unpack_segments(const float* src, int T, float* const dst[6],
                                      const int off[7], int n, int vec4);

namespace {

int run_case(int T, const int widths[6], int n, bool force_scalar) {
    int total = 0;
    for (int s = 0; s < n; ++s) total += widths[s];
    std::mt19937 rng(7 + T * 31 + total);
    std::uniform_real_distribution<float> u(-1000.f, 1000.f);
    std::vector<float> src((size_t) T * total);
    for (auto& v : src) v = u(rng);

    bool vec_ok = !force_scalar && (total & 3) == 0;
    for (int s = 0; s < n; ++s) if ((widths[s] & 3) != 0) vec_ok = false;
    const int arm = vec_ok ? 1 : 0;

    // host reference: the CUDA kernel's placement, both arms
    std::vector<std::vector<float>> want(n);
    int off[7]; off[0] = 0;
    for (int s = 0; s < n; ++s) {
        off[s + 1] = off[s] + widths[s];
        want[s].assign((size_t) T * widths[s], 0.0f);
        for (int t = 0; t < T; ++t)
            for (int c = off[s]; c < off[s + 1]; ++c)
                want[s][(size_t) t * widths[s] + (c - off[s])] = src[(size_t) t * total + c];
    }

    vk::Arena& a = vk::Arena::instance();
    const uint64_t s_sz = (uint64_t) src.size() * 4;
    const uint64_t d_src = a.alloc(s_sz);
    vk::copy_h2d((void*)(uintptr_t) d_src, src.data(), s_sz, nullptr);
    std::vector<uint64_t> d_dst(n);
    std::vector<void*> dstp(n);
    for (int s = 0; s < n; ++s) {
        d_dst[s] = a.alloc((uint64_t) want[s].size() * 4);
        vk::fill_d((void*)(uintptr_t) d_dst[s], 0xFE, (uint64_t) want[s].size() * 4, nullptr);
        dstp[s] = strata_vk_compat::wrap((vk::DevicePtr) d_dst[s]);
    }
    float* const dstarr[6] = {(float*) dstp[0], (float*) (n > 1 ? dstp[1] : dstp[0]),
                              (float*) (n > 2 ? dstp[2] : dstp[0]), (float*) (n > 3 ? dstp[3] : dstp[0]),
                              (float*) (n > 4 ? dstp[4] : dstp[0]), (float*) (n > 5 ? dstp[5] : dstp[0])};
    ik2vk_unpack_segments((const float*) strata_vk_compat::wrap((vk::DevicePtr) d_src), T,
                          dstarr, off, n, arm);
    long long bad = 0;
    for (int s = 0; s < n; ++s) {
        std::vector<float> got(want[s].size());
        vk::copy_d2h(got.data(), (void*)(uintptr_t) d_dst[s], (uint64_t) got.size() * 4, nullptr);
        for (size_t i = 0; i < got.size(); ++i) if (got[i] != want[s][i]) ++bad;
    }
    std::printf("unpack_segments T=%d n=%d total=%d arm=%s: %s\n", T, n, total,
                arm ? "vec4" : "scalar", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "ik2_unpack_segments_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "ik2_unpack_segments_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }
    int bad = 0;
    const int w5[5] = {128, 64, 64, 32, 128};       // qkv-ish (all %4): vec4 arm
    bad += run_case(1, w5, 5, false);
    bad += run_case(8, w5, 5, false);
    const int w2[6] = {64, 4, 0, 0, 0, 0};          // qkv+dyn (the 1595/1605 sites)
    bad += run_case(4, w2, 2, false);
    const int w3[6] = {130, 6, 0, 0, 0, 0};         // odd widths: forced scalar arm
    bad += run_case(3, w3, 2, true);
    const int w4[6] = {4608, 0, 0, 0, 0, 0};        // single full-row segment
    bad += run_case(2, w4, 1, false);
    std::printf("ik2_unpack_segments_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
