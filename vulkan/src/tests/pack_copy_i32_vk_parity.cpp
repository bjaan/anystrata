// vulkan/src/tests/pack_copy_i32_vk_parity.cpp — strata::prefill::copy_i32 on Vulkan, BIT-EXACT.
//
// The contract is src/prefill/kernels.cu:2590's copy_i32_kernel: dst[i] = src[i], grid-stride with
// the launcher clamping at 256 blocks (kernels.cu:2611) — a far coarser cap than to_f16's 4096, so
// each thread runs many iterations.  A copy has no arithmetic, so this compares words exactly.
//
// The case that matters is n past 256*256 = 65536 elements: below that the clamp never binds and a
// port could get the group count wrong without showing it.  Above it, every thread must loop, and a
// dropped stride would leave the tail unwritten — which is what the fill pattern detects.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata;

namespace {

int run_case(const char* name, const std::vector<int32_t>& src) {
    const int64_t n = (int64_t) src.size();
    vk::Arena& a = vk::Arena::instance();
    const uint64_t sx = (uint64_t) n * 4;
    const uint64_t ds = a.alloc(sx), dd = a.alloc(sx);
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    vk::copy_h2d((void*)(uintptr_t) ds, src.data(), sx, nullptr);
    vk::fill_d((void*)(uintptr_t) dd, 0xFE, sx, nullptr);   // a pattern that is not any real value

    prefill::copy_i32((int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dd),
                      (const int32_t*) strata_vk_compat::wrap((vk::DevicePtr) ds), n, nullptr);

    std::vector<int32_t> got((size_t) n, 0);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dd, sx, nullptr);

    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    for (int64_t i = 0; i < n; ++i)
        if (got[(size_t) i] != src[(size_t) i]) {
            if (!seen) { first_at = (size_t) i; seen = true; }
            ++bad;
        }
    const bool pass = bad == 0;
    std::printf("%-26s n %8lld: %s%s %s\n", name, (long long) n, pass ? "exact" : "MISMATCH",
                seen ? (" (first at " + std::to_string(first_at) + ")") : "", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_copy_i32_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_copy_i32_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // One block exactly: the clamp does not bind.
    {
        std::vector<int32_t> s(256);
        for (size_t i = 0; i < s.size(); ++i) s[i] = (int32_t) (i * 7919);
        bad += run_case("copy_i32 (one block)", s);
    }
    // Past the 256-block clamp: every thread must run its grid-stride loop.
    {
        std::mt19937 rng(2024);
        std::vector<int32_t> s(256 * 256 * 4 + 33);
        for (auto& v : s) v = (int32_t) rng();
        bad += run_case("copy_i32 (past clamp)", s);
    }
    // A ragged tail: n not a multiple of the block size.
    {
        std::mt19937 rng(555);
        std::vector<int32_t> s(1000);
        for (auto& v : s) v = (int32_t) rng();
        bad += run_case("copy_i32 (ragged)", s);
    }
    // Negative values and the int32 extremes: a copy must not touch the bits.
    {
        std::vector<int32_t> s = {0, 1, -1, 2147483647, (int32_t) (-2147483647 - 1),
                                  123456789, -987654321, 0x7FFFFFFF, (int32_t) 0x80000000};
        bad += run_case("copy_i32 (extremes)", s);
    }

    std::printf("pack_copy_i32_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}