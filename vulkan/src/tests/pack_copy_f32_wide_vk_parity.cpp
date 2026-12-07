// vulkan/src/tests/pack_copy_f32_wide_vk_parity.cpp — strata::prefill::copy_f32_wide on Vulkan, exact.
//
// The contract is src/prefill/kernels.cu:2601's copy_f32_wide, which does TWO things:
//   1. a float4 bulk copy over n4 = n/4 groups (copy_f4_kernel at :2596), grid capped at 4096 blocks;
//   2. a trailing partial group of fewer than four floats via copy_i32 on the remainder (:2605).
// A copy has no arithmetic, so this compares words exactly.
//
// The case that matters is (2): an n not divisible by four.  Skipping the tail call would leave up to
// three floats uncopied — a silent wrong answer rather than a crash, and invisible to any test whose n
// happens to be a multiple of four.  Every ragged residue (1, 2, 3) is therefore covered explicitly.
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

int run_case(const char* name, const std::vector<float>& src) {
    const int64_t n = (int64_t) src.size();
    vk::Arena& a = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t sx = (uint64_t) n * 4;
    const uint64_t ds = a.alloc(sx), dd = a.alloc(sx);
    vk::copy_h2d((void*)(uintptr_t) ds, src.data(), sx, nullptr);
    // Fill DST with a pattern that is not any source value, so an unwritten element cannot pass by luck.
    std::vector<float> filler((size_t) n);
    for (size_t i = 0; i < filler.size(); ++i) filler[i] = -12345.678f;
    vk::copy_h2d((void*)(uintptr_t) dd, filler.data(), sx, nullptr);

    prefill::copy_f32_wide((float*) strata_vk_compat::wrap((vk::DevicePtr) dd),
                           (const float*) strata_vk_compat::wrap((vk::DevicePtr) ds), n, nullptr);

    std::vector<float> got((size_t) n, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dd, sx, nullptr);

    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t g, w;
        std::memcpy(&g, &got[(size_t) i], 4);
        std::memcpy(&w, &src[(size_t) i], 4);
        if (g != w) { if (!seen) { first_at = (size_t) i; seen = true; } ++bad; }
    }
    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool pass = bad == 0;
    std::printf("%-30s n %8lld: %s%s %s\n", name, (long long) n, pass ? "exact" : "MISMATCH",
                note.c_str(), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_copy_f32_wide_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_copy_f32_wide_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // n divisible by four: only the bulk path runs.
    {
        std::mt19937 rng(2024);
        std::vector<float> s(256 * 256 * 4 + 8);   // past the 4096-block cap, so threads loop
        for (auto& v : s) { uint32_t b = rng(); std::memcpy(&v, &b, 4); }
        bad += run_case("copy_f32_wide (bulk)", s);
    }
    // Every ragged residue: the tail call must cover 1, 2 and 3 leftover floats.
    for (int rem = 1; rem <= 3; ++rem) {
        std::mt19937 rng(77 + rem);
        std::vector<float> s(64 * 4 + rem);
        for (auto& v : s) { uint32_t b = rng(); std::memcpy(&v, &b, 4); }
        bad += run_case(("copy_f32_wide (tail=" + std::to_string(rem) + ")").c_str(), s);
    }
    // Tiny inputs: fewer than four floats means n4 == 0 and ONLY the tail path runs.
    for (int n = 1; n <= 3; ++n) {
        std::vector<float> s((size_t) n);
        for (int i = 0; i < n; ++i) s[(size_t) i] = (float) (i + 1) * 1.5f;
        bad += run_case(("copy_f32_wide (n=" + std::to_string(n) + ")").c_str(), s);
    }
    // Exactly four: one group, no tail.
    bad += run_case("copy_f32_wide (n=4)", {1.0f, 2.0f, 3.0f, 4.0f});

    std::printf("pack_copy_f32_wide_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}