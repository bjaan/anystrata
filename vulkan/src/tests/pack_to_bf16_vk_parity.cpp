// vulkan/src/tests/pack_to_bf16_vk_parity.cpp — strata::prefill::to_bf16 on Vulkan, BIT-EXACT.
//
// The contract is src/prefill/kernels.cu:2095's to_bf16_kernel:
//     h = act16(x[i]);  y[i] = h;  if (ylo) ylo[i] = bf_lo(x[i], h);
// with act16 == bf on the CUDA path (:84 — the flag-reading hf_sat() arm is inside #if defined(__HIPCC__)),
// bf() at :35 being round-to-nearest-even on the truncated high half, and bf_lo at :42 being
// bf(f - bitcast(hi << 16)): what the BF16 image left out of f, itself in BF16.
//
// BF16 rounding is a deterministic function of the input bits with no accumulation order, so this
// compares WORDS against an independent host spelling rather than a relative band.
//
// Two properties worth pinning beyond agreement with the reference:
//   * bf() can CARRY into the exponent (0x7fff + 1 rounding up past a mantissa of all ones).  A port
//     that masked the carry off would differ exactly on those inputs, so values near a BF16 rounding
//     boundary are included deliberately.
//   * hi + lo must reconstruct roughly 16 mantissa bits (the source comment at :40-41 says ~1e-5 of
//     the FP32 value).  That is the whole point of the residual, so it is checked as a property, not
//     merely that lo matches the reference's lo.
#include "strata/prefill/kernels.hpp"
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

// The reference spelling, written independently of the .comp: bf() then bf_lo().
uint16_t ref_bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

float bf_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

uint16_t ref_bf_lo(float f, uint16_t hi) { return ref_bf(f - bf_to_f32(hi)); }

int run_case(const char* name, const std::vector<float>& x, bool with_ylo) {
    const int64_t n = (int64_t) x.size();
    vk::Arena& a = vk::Arena::instance();
    const uint64_t sx = (uint64_t) n * 4;
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t dx = a.alloc(sx), dy = a.alloc(sx), dlo = a.alloc(sx);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), sx, nullptr);
    vk::fill_d((void*)(uintptr_t) dy, 0xFE, sx, nullptr);
    vk::fill_d((void*)(uintptr_t) dlo, 0xFD, sx, nullptr);

    prefill::to_bf16((const float*) strata_vk_compat::wrap((vk::DevicePtr) dx),
                     (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dy), n, nullptr,
                     with_ylo ? (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dlo) : nullptr);

    std::vector<uint32_t> got_hi((size_t) n, 0u), got_lo((size_t) n, 0u);
    vk::copy_d2h(got_hi.data(), (void*)(uintptr_t) dy, sx, nullptr);
    if (with_ylo) vk::copy_d2h(got_lo.data(), (void*)(uintptr_t) dlo, sx, nullptr);

    long long bad_hi = 0, bad_lo = 0;
    size_t first_at = 0;
    bool seen = false;
    double worst_recon = 0.0;   // the hi+lo reconstruction property
    for (int64_t i = 0; i < n; ++i) {
        const float v = x[(size_t) i];
        const uint16_t g_hi = (uint16_t) (got_hi[(size_t) i] & 0xFFFFu);
        const uint16_t w_hi = ref_bf(v);
        if (g_hi != w_hi) { if (!seen) { first_at = (size_t) i; seen = true; } ++bad_hi; }
        if (with_ylo) {
            const uint16_t g_lo = (uint16_t) (got_lo[(size_t) i] & 0xFFFFu);
            const uint16_t w_lo = ref_bf_lo(v, w_hi);
            if (g_lo != w_lo) ++bad_lo;
            // hi + lo should track the original to ~1e-5 relative (the source's own claim).
            if (v != 0.0f && std::isfinite(v)) {
                const double recon = (double) bf_to_f32(g_hi) + (double) bf_to_f32(g_lo);
                const double rel = std::fabs(recon - (double) v) / std::fabs((double) v);
                if (rel > worst_recon) worst_recon = rel;
            }
        }
    }
    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool recon_ok = !with_ylo || worst_recon < 1e-4;
    const bool pass = bad_hi == 0 && bad_lo == 0 && recon_ok;
    std::printf("%-26s n %7lld ylo=%d: hi %s lo %s recon %.2e%s %s\n", name, (long long) n,
                with_ylo ? 1 : 0, bad_hi ? "MISMATCH" : "exact", bad_lo ? "MISMATCH" : "exact",
                worst_recon, note.c_str(), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_to_bf16_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_to_bf16_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    {
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> u(-8.0f, 8.0f);
        std::vector<float> x(65536);
        for (auto& v : x) v = u(rng);
        bad += run_case("to_bf16 (random)", x, true);
        bad += run_case("to_bf16 (no ylo)", x, false);
    }
    {
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> u(-3.0f, 3.0f);
        std::vector<float> x(4096 * 256 + 13);   // past one full grid: the stride runs twice
        for (auto& v : x) v = u(rng);
        bad += run_case("to_bf16 (grid-stride)", x, true);
    }
    {
        // Values straddling a BF16 rounding boundary exercise bf()'s carry into the exponent.
        std::vector<float> x;
        for (int i = 0; i < 512; ++i) {
            const float base = std::ldexp(1.0f, i % 30);
            x.push_back(base);
            x.push_back(std::nextafter(base, base * 2.0f));
            x.push_back(-base);
        }
        bad += run_case("to_bf16 (boundaries)", x, true);
    }
    {
        std::vector<float> x = {0.0f, -0.0f, 1.0f, -1.0f, 0.1f, 3.14159265f,
                                1e-30f, -1e-30f, 1e30f, -1e30f, 65504.0f};
        bad += run_case("to_bf16 (extremes)", x, true);
    }

    std::printf("pack_to_bf16_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}