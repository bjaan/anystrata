// vulkan/src/tests/pack_add_streams_broadcast_vk_parity.cpp — strata::kernels::add_streams_broadcast on Vulkan,
// exact.
//
// The contract is src/kernels/cuda/verify_kernels.cu:610's kernel with its launcher at :711. prefill.cpp:1691 calls
// it UNCONDITIONALLY on every layer, so a trap here ended the run.
//
//     R[t*n*hc + i] = h[t*n*hc + i] + e[t*n + i % n]
//
// ONE thing this test pins: THE BROADCAST IS `i % n`. The FFN output e has ONE row of n values per token, and every
// one of the hc streams adds the same row. A port indexing e by i would read past its end for hc > 1 — and with
// hc=4 that is three quarters of the reads wrong, so the error is large rather than subtle.
#include "strata/kernels/verify_kernels.hpp"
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

int run_case(const char* name, int64_t n_embd, int hc, int n_tok, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    std::vector<float> h((size_t) n_tok * (size_t) n_embd * (size_t) hc);
    for (auto& v : h) v = u(rng);
    // e has ONE row per token: the broadcast repeats it across the streams.
    std::vector<float> e((size_t) n_tok * (size_t) n_embd);
    for (auto& v : e) v = u(rng);

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t s_h = (uint64_t) n_tok * (uint64_t) n_embd * hc * 4, s_e = (uint64_t) n_tok * n_embd * 4;
    const uint64_t dh = arena.alloc(s_h), de = arena.alloc(s_e), dr = arena.alloc(s_h);
    vk::copy_h2d((void*)(uintptr_t) dh, h.data(), s_h, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) de, e.data(), s_e, (void*) nullptr);
    // Poison: an unwritten element must not pass by coincidence.
    vk::fill_d((void*)(uintptr_t) dr, 0xFE, s_h, (void*) nullptr);

    kernels::add_streams_broadcast((const float*) strata_vk_compat::wrap((vk::DevicePtr) dh),
                                   (const float*) strata_vk_compat::wrap((vk::DevicePtr) de),
                                   (float*) strata_vk_compat::wrap((vk::DevicePtr) dr), n_embd, hc, n_tok,
                                   (void*) nullptr);

    std::vector<float> got((size_t) n_tok * (size_t) n_embd * hc, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dr, s_h, (void*) nullptr);

    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t i = 0; i < n_embd * hc; ++i) {
            const size_t idx = (size_t) t * (size_t) n_embd * hc + (size_t) i;
            // THE BROADCAST: e is indexed by i % n_embd, not by i.
            const float want = h[idx] + e[(size_t) t * (size_t) n_embd + (size_t) (i % n_embd)];
            uint32_t a, b;
            std::memcpy(&a, &got[idx], 4);
            std::memcpy(&b, &want, 4);
            if (a != b) { if (!seen) { first_at = idx; seen = true; } ++bad; }
        }
    }

    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool pass = bad == 0;
    std::printf("%-34s n_embd %lld hc %d: %s%s %s\n", name, (long long) n_embd, hc, pass ? "exact" : "MISMATCH",
                note.c_str(), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_add_streams_broadcast_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_add_streams_broadcast_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // hc=4 is the model's hyper_connection.count, so three quarters of the reads exercise the broadcast.
    bad += run_case("add_streams_broadcast (hc=4)", 256, 4, 3, 11);
    // Qwen4's geometry: n_embd 2048 over four streams.
    bad += run_case("add_streams_broadcast (Qwen4 width)", 2048, 4, 2, 23);
    // hc=1 degenerates the broadcast to a plain add — it must still be exact.
    bad += run_case("add_streams_broadcast (hc=1)", 128, 1, 4, 37);

    std::printf("pack_add_streams_broadcast_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}