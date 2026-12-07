// vulkan/src/tests/pack_split_q_vk_parity.cpp — strata::prefill::split_q on Vulkan, BIT-EXACT.
//
// The contract is src/prefill/kernels.cu:2024's split_q_kernel:
//     t = i/(24*256), h = (i/256)%24, d = i%256
//     q[i] = qf[t*24*512 + h*512 + d]
// A pure gather from the unsplit query [T][24][512] into the dense [T][24][256], with NO arithmetic —
// so the output is bit-identical to the input elements it copies and this compares words exactly.
//
// The case that matters is WHICH HALF is read.  split_q takes +d (the first half); its sibling
// gate_attn reads +256+d (the second half) as a sigmoid gate.  Reading the wrong half produces
// plausible numbers from real data, so the test makes the two halves differ by a known factor rather
// than filling with noise — a uniform-random input would not distinguish them reliably.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata;

namespace {

int run_case(const char* name, int T, bool distinct_halves) {
    const int64_t n = (int64_t) T * 24 * 256;
    const int64_t qn = (int64_t) T * 24 * 512;
    std::mt19937 rng(17 + T * 3 + (distinct_halves ? 1 : 0));
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);

    std::vector<float> qf((size_t) qn);
    for (auto& v : qf) v = u(rng);
    // Make the SECOND half differ from the first by a known factor, so reading the wrong half is
    // detectable rather than merely unlikely.
    if (distinct_halves)
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < 24; ++h)
                for (int d = 0; d < 256; ++d) {
                    const int64_t base = ((int64_t) t * 24 + h) * 512;
                    qf[(size_t) (base + 256 + d)] = qf[(size_t) (base + d)] * 3.0f + 1.0f;
                }

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t sq = (uint64_t) qn * 4, sn = (uint64_t) n * 4;
    const uint64_t dq = arena.alloc(sq), dn = arena.alloc(sn);
    vk::copy_h2d((void*)(uintptr_t) dq, qf.data(), sq, nullptr);
    // Fill the destination with a pattern that is not any source value.
    std::vector<float> filler((size_t) n, -9876.5f);
    vk::copy_h2d((void*)(uintptr_t) dn, filler.data(), sn, nullptr);

    prefill::split_q((const float*) strata_vk_compat::wrap((vk::DevicePtr) dq),
                     (float*) strata_vk_compat::wrap((vk::DevicePtr) dn), T, nullptr);

    std::vector<float> got((size_t) n, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dn, sn, nullptr);

    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < 24; ++h)
            for (int d = 0; d < 256; ++d) {
                const int64_t i = ((int64_t) t * 24 + h) * 256 + d;
                // The reference reads the FIRST half: +d, not +256+d.
                const float want = qf[(size_t) (((int64_t) t * 24 + h) * 512 + d)];
                uint32_t g, w;
                std::memcpy(&g, &got[(size_t) i], 4);
                std::memcpy(&w, &want, 4);
                if (g != w) { if (!seen) { first_at = (size_t) i; seen = true; } ++bad; }
            }

    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool pass = bad == 0;
    std::printf("%-28s T %d: %s%s %s\n", name, T, pass ? "bit-exact" : "MISMATCH", note.c_str(),
                pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_split_q_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_split_q_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // The case that catches a wrong-half read.
    bad += run_case("split_q (distinct halves)", 4, true);
    // Random halves: the ordinary path.
    bad += run_case("split_q (random)", 8, false);
    // Many tokens: exercises the grid beyond one block.
    bad += run_case("split_q (many tokens)", 32, true);
    // One token: the decode shape.
    bad += run_case("split_q (single token)", 1, true);

    std::printf("pack_split_q_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}