// vulkan/src/tests/pack_gather_rows16_vk_parity.cpp — strata::prefill::gather_rows16 on Vulkan, exact.
//
// The contract is src/prefill/kernels.cu:1933's gather_rows16_kernel:
//     per = width/8;  r = i/per, j = i%per
//     dst[r*per + j] = x[src[r]*per + j]        (as uint4: eight 16-bit elements at a time)
// A ROW-indexed gather — every group of destination row r comes from source row src[r].  There is no
// arithmetic, so the result is bit-identical to the source elements and this compares words exactly.
//
// The indirection IS the test.  A kernel that ignored src[] and copied rows in order would still produce
// plausible data from a sequential index table, so the cases use PERMUTED indices — reversed, shuffled,
// and repeated — where reading the wrong row is immediately visible.  Repeated entries matter too: two
// destination rows may draw from the same source row, which a naive "one row each" assumption breaks on.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace strata;

namespace {

int run_case(const char* name, int64_t n, int64_t width, const std::vector<int32_t>& src) {
    const int64_t per = width / 8;
    if (per <= 0) { std::printf("%-28s SKIPPED (width %lld < 8)\n", name, (long long) width); return 0; }

    // The launcher sizes X by n*width — CUDA's signature carries no source-row count, so the CALLER
    // guarantees src[] indexes within the first n rows.  Respect that here: a case whose indices reach
    // past n would read outside the span the runtime was told about, and the arena rejects it by name
    // rather than mis-copying.
    const int64_t max_src = *std::max_element(src.begin(), src.end());
    if (max_src >= n) {
        std::printf("%-28s SKIPPED (src index %lld reaches past n=%lld; the contract forbids it)\n", name,
                    (long long) max_src, (long long) n);
        return 0;
    }
    // The launcher sizes X by n*width — CUDA's signature carries no source-row count, so the CALLER
    // guarantees src[] indexes within the first n rows.  Allocate exactly that: a larger source buffer
    // would leave the runtime's declared span short of the allocation, and a smaller one would make the
    // span over-run it (the arena then rejects the launch by name rather than reading wrong bytes).
    const int64_t src_rows = n;
    std::vector<uint16_t> x((size_t) src_rows * (size_t) width);
    for (size_t i = 0; i < x.size(); ++i) x[i] = (uint16_t) (i * 2654435761u + 12345u);

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t sx = (uint64_t) x.size() * 2, ss = (uint64_t) src.size() * 4;
    const uint64_t sd = (uint64_t) n * (uint64_t) width * 2;
    const uint64_t dx = arena.alloc(sx), ds = arena.alloc(ss), dd = arena.alloc(sd);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), sx, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) ds, src.data(), ss, (void*) nullptr);
    std::vector<uint16_t> filler((size_t) n * (size_t) width, 0xABCDu);
    vk::copy_h2d((void*)(uintptr_t) dd, filler.data(), sd, (void*) nullptr);

    prefill::gather_rows16((const uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dx),
                           (const int32_t*) strata_vk_compat::wrap((vk::DevicePtr) ds),
                           (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dd), n, width, (void*) nullptr);

    std::vector<uint16_t> got((size_t) n * (size_t) width, 0u);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dd, sd, (void*) nullptr);

    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    for (int64_t r = 0; r < n; ++r)
        for (int64_t c = 0; c < width; ++c) {
            const int64_t srow = src[(size_t) r];
            const uint16_t want = x[(size_t) srow * (size_t) width + (size_t) c];
            const uint16_t g = got[(size_t) r * (size_t) width + (size_t) c];
            if (g != want) { if (!seen) { first_at = (size_t) (r * width + c); seen = true; } ++bad; }
        }

    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool pass = bad == 0;
    std::printf("%-28s n %3lld width %4lld: %s%s %s\n", name, (long long) n, (long long) width,
                pass ? "exact" : "MISMATCH", note.c_str(), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_gather_rows16_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_gather_rows16_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    const int64_t width = 2560;   // the caller's N (prefill.cpp:3834); a multiple of 8
    const int64_t n = 16;

    // Identity: rows in order.  The weakest case — it would pass even if src[] were ignored.
    {
        std::vector<int32_t> s((size_t) n);
        std::iota(s.begin(), s.end(), 0);
        bad += run_case("gather16 (identity)", n, width, s);
    }
    // Reversed: every row comes from the opposite end.
    {
        std::vector<int32_t> s((size_t) n);
        for (int64_t i = 0; i < n; ++i) s[(size_t) i] = (int32_t) (n - 1 - i);
        bad += run_case("gather16 (reversed)", n, width, s);
    }
    // Shuffled: a permutation that no simple rule reproduces.
    {
        std::vector<int32_t> s((size_t) n);
        std::iota(s.begin(), s.end(), 0);
        std::mt19937 rng(4242);
        std::shuffle(s.begin(), s.end(), rng);
        bad += run_case("gather16 (shuffled)", n, width, s);
    }
    // Repeated sources: two destination rows drawing from the SAME source row.
    {
        std::vector<int32_t> s = {3, 3, 0, 3, 1, 1, 1, 7, 7, 0, 2, 2, 2, 2, 5, 5};
        bad += run_case("gather16 (repeated)", n, width, s);
    }
    // One row: the decode shape.  The index must be within the first n rows — CUDA's signature carries
    // no source-row count, so src[] indexing past n would read outside the declared span.
    {
        std::vector<int32_t> s = {0};
        bad += run_case("gather16 (single row)", 1, width, s);
    }

    std::printf("pack_gather_rows16_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}