// vulkan/src/tests/pack_gr_broadcast_vk_parity.cpp — strata::prefill::gr_broadcast on Vulkan, exact.
//
// The contract is src/prefill/kernels.cu:305's gr_broadcast_kernel:
//     i < T*D;  t = i/D;  d = i%N;  R[i] = e[t*N + d]
// A pure copy with NO arithmetic, so the result is bit-identical to the source elements and this compares
// words exactly — no band.
//
// THE TWO DIVISORS DIFFER, AND THAT IS THE WHOLE KERNEL.  t comes from D (the destination row stride,
// N*HC) but d from N (the source width).  For i in [t*D, t*D+N) they agree and d == i - t*D; past that d
// WRAPS, so streams 1..HC-1 read the SAME e columns as stream 0.  That wrap is what makes this a broadcast
// rather than a copy.
//
// A port using one divisor throughout fails in two different ways, and both are covered:
//   * t = i%N with d = i%N would read e out of bounds for most threads;
//   * t = i/D with d = i%D would copy each stream's own slice instead of repeating the row — plausible
//     data, wrong result.  The source here is filled so every token's row is DISTINCT, which makes a
//     per-stream copy visibly different from a broadcast.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata;

namespace {

constexpr uint32_t N = 2560;   // CUDA's constant (kernels.cu:22); Qwen4 differs
constexpr uint32_t HC = 4;
constexpr uint32_t D = N * HC;

int run_case(const char* name, int T) {
    const int64_t ne = (int64_t) T * N, nr = (int64_t) T * D;

    // Every token's row is DISTINCT and every column within it is distinct too, so a per-stream copy
    // (the wrong-divisor bug) cannot accidentally match a broadcast.
    std::vector<float> e((size_t) ne);
    for (int64_t i = 0; i < ne; ++i) e[(size_t) i] = (float) i * 0.5f - 100.0f;

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t se = (uint64_t) ne * 4, sr = (uint64_t) nr * 4;
    const uint64_t de = arena.alloc(se), dr = arena.alloc(sr);
    vk::copy_h2d((void*)(uintptr_t) de, e.data(), se, (void*) nullptr);
    // Poison the destination: an unwritten element must not pass by coincidence.
    std::vector<float> filler((size_t) nr, -7777.0f);
    vk::copy_h2d((void*)(uintptr_t) dr, filler.data(), sr, (void*) nullptr);

    prefill::gr_broadcast((const float*) strata_vk_compat::wrap((vk::DevicePtr) de),
                          (float*) strata_vk_compat::wrap((vk::DevicePtr) dr), T, (void*) nullptr);

    std::vector<float> got((size_t) nr, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dr, sr, (void*) nullptr);

    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    for (int t = 0; t < T; ++t)
        for (uint32_t c = 0; c < HC; ++c)
            for (uint32_t d = 0; d < N; ++d) {
                const size_t i = (size_t) t * D + c * N + d;
                // The reference: the same mixed divisors — t from D, d from N.
                const float want = e[(size_t) t * N + d];
                uint32_t g, w;
                std::memcpy(&g, &got[i], 4);
                std::memcpy(&w, &want, 4);
                if (g != w) { if (!seen) { first_at = i; seen = true; } ++bad; }
            }

    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool pass = bad == 0;
    std::printf("%-28s T %d: %s%s %s\n", name, T, pass ? "exact" : "MISMATCH", note.c_str(),
                pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_gr_broadcast_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_gr_broadcast_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // One token: the smallest case, where t is always 0 and only d varies.
    bad += run_case("gr_broadcast (single token)", 1);
    // Several tokens: exercises the t divisor across rows.
    bad += run_case("gr_broadcast (four tokens)", 4);
    // Many tokens: the grid runs well past one block, so the stride matters.
    bad += run_case("gr_broadcast (many tokens)", 32);

    std::printf("pack_gr_broadcast_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}