// vulkan/src/tests/pack_k_moe_combine_vk_parity.cpp — strata::kernels::moe_combine on Vulkan.
//
// The contract is src/kernels/cuda/shared_expert.cu:145's moe_combine_kernel:
//     acc = 0.0 (double)
//     for e in 0..k-1: acc += (double)weights[e] * (double)parts[e*n_embd + j]
//     if has_shared:   acc += (double)shared[j]
//     y[j] = (float)acc
//
// This is the strata::kernels moe_combine, NOT strata::prefill::moe_combine — a different function with a
// different signature, and the one prefill.cpp:4478 calls on the pack path.
//
// THREE things this test pins, each a way a plausible port goes wrong while looking right:
//   1. THE ACCUMULATION IS IN DOUBLE.  The source comment says why: "f32 would be defensible for ten terms,
//      but the reference is float64 and this is one line."  A port that accumulated in float would differ in
//      the last bits — and this is the MoE OUTPUT, so the difference lands on every token.  The weights here
//      are chosen so a float accumulation diverges measurably.
//   2. THE SHARED OUTPUT IS ADDED PLAIN — "not router-weighted, not renormalised against the routed sum".
//      A port that weighted it, or folded it into the loop, would be wrong; the shared value here is large
//      relative to the routed sum so a weighting shows up immediately.
//   3. THE NARROWING HAPPENS ONCE, AT THE END.  Accumulating in double and narrowing per term would drift.
#include "strata/kernels/shared_expert.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata;

namespace {

int run_case(const char* name, int64_t n_embd, int64_t k, bool with_shared, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    std::vector<float> parts((size_t) k * (size_t) n_embd), w((size_t) k), shared((size_t) n_embd, 0.0f);
    for (auto& v : parts) v = u(rng);
    // Weights that make a float accumulation diverge from a double one: values whose products do not cancel.
    for (int64_t e = 0; e < k; ++e) w[(size_t) e] = 0.1f + 0.03f * float(e);
    if (with_shared)
        for (auto& v : shared) v = u(rng) * 50.0f;   // large relative to the routed sum

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t s_parts = (uint64_t) k * (uint64_t) n_embd * 4, s_w = (uint64_t) k * 4;
    const uint64_t s_y = (uint64_t) n_embd * 4;
    const uint64_t dp = arena.alloc(s_parts), dw = arena.alloc(s_w), ds = arena.alloc(s_y), dy = arena.alloc(s_y);
    vk::copy_h2d((void*)(uintptr_t) dp, parts.data(), s_parts, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dw, w.data(), s_w, (void*) nullptr);
    if (with_shared) vk::copy_h2d((void*)(uintptr_t) ds, shared.data(), s_y, (void*) nullptr);
    // Poison the output: an unwritten element must not pass by coincidence.
    vk::fill_d((void*)(uintptr_t) dy, 0xFE, s_y, (void*) nullptr);

    kernels::moe_combine((const float*) strata_vk_compat::wrap((vk::DevicePtr) dp),
                         (const float*) strata_vk_compat::wrap((vk::DevicePtr) dw),
                         with_shared ? (const float*) strata_vk_compat::wrap((vk::DevicePtr) ds) : nullptr,
                         (float*) strata_vk_compat::wrap((vk::DevicePtr) dy), n_embd, k, (void*) nullptr);

    std::vector<float> got((size_t) n_embd, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dy, s_y, (void*) nullptr);

    // The reference: the same DOUBLE accumulation, narrowed once at the end.
    double worst_abs = 0.0;
    size_t at = 0;
    long long bad = 0;
    for (int64_t j = 0; j < n_embd; ++j) {
        double acc = 0.0;
        for (int64_t e = 0; e < k; ++e) acc += (double) w[(size_t) e] * (double) parts[(size_t) e * n_embd + j];
        if (with_shared) acc += (double) shared[(size_t) j];
        const float want = (float) acc;
        const double d = std::fabs((double) got[(size_t) j] - (double) want);
        if (d > worst_abs) { worst_abs = d; at = (size_t) j; }
        // Exact: the same double arithmetic narrowed once should agree bit for bit.
        uint32_t a, b;
        std::memcpy(&a, &got[(size_t) j], 4);
        std::memcpy(&b, &want, 4);
        if (a != b) ++bad;
    }

    const bool pass = bad == 0;
    std::printf("%-32s n_embd %lld k %lld shared %d: bit-exact mismatches %lld (worst abs %.3e at %zu) %s\n", name,
                (long long) n_embd, (long long) k, with_shared ? 1 : 0, bad, worst_abs, at, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_k_moe_combine_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_k_moe_combine_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // Qwen4's shape: 256 experts, top-8, n_embd 2048.
    bad += run_case("k_moe_combine (Qwen4 shape)", 2048, 8, true, 11);
    // Flash-Next's shape: 512 experts, top-10, n_embd 2560.
    bad += run_case("k_moe_combine (Flash-Next shape)", 2560, 10, true, 23);
    // No shared expert: the routed sum alone.
    bad += run_case("k_moe_combine (no shared)", 2048, 8, false, 37);
    // A single expert: k=1, where the accumulation is trivial and only the narrowing matters.
    bad += run_case("k_moe_combine (k=1)", 2048, 1, true, 41);
    // The maximum k the launcher accepts.
    bad += run_case("k_moe_combine (k=64)", 2048, 64, true, 53);

    std::printf("pack_k_moe_combine_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}