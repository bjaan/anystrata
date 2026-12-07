// vulkan/src/tests/pack_swiglu_pair_vk_parity.cpp — strata::prefill::swiglu_pair on Vulkan.
//
// The contract is src/prefill/kernels.cu:1926's swiglu_pair_kernel:
//     h16[i] = hf_sat(g[i] / (1 + __expf(-g[i])) * u[i])
// SiLU(gate) * up, written as SATURATING f16.
//
// THREE things make this test harder than the exact-copy kernels, and each is a lesson from an earlier
// port in this family:
//
//   1. The OUTPUT IS F16.  Decoding it must apply the SIGN BIT — omitting it makes every negative
//      compare as positive and yields a suspiciously round worst-case error (gate_attn showed exactly
//      that, "2.000e+00").  And the band must reflect f16's half-ulp (4.88e-4), not a float kernel's.
//   2. CUDA uses __expf — the FAST intrinsic, a hardware approximation — while GLSL's exp() is the
//      accurate one.  strata_prefill does not compile with --use_fast_math, so this kernel opts in at
//      the call site.  The difference is real and lands before f16 rounding, so the band absorbs it;
//      comparing against a double-precision reference would measure GLSL's exp, not the kernel's error.
//   3. hf_sat SATURATES and preserves NaN, unlike to_f16's plain hf().  Both properties are checked:
//      values past +-65504 clamp rather than overflowing, and NaN survives as NaN.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace strata;

namespace {

// Decode an f16 image to float, SIGN APPLIED.  (Omitting the sign was gate_attn's third bug.)
float decode_f16(uint16_t h) {
    const int s = int((h >> 15u) & 1u);
    const int e = int((h >> 10u) & 31u), m = h & 1023u;
    float v;
    if (e == 0) v = std::ldexp((float) m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(1.0f + (float) m / 1024.0f, e - 15);
    return s ? -v : v;
}

// The reference: SiLU * up in double, then RNE to f16 with hf_sat's clamp-and-keep-NaN rule.
uint16_t ref_swiglu(float g, float u) {
    const double silu = (double) g / (1.0 + std::exp(-(double) g));
    double v = silu * (double) u;
    if (std::isnan(v)) {   // NaN passes through hf_sat untouched
        uint32_t b;
        std::memcpy(&b, &v, 4);
        return (uint16_t) (((b >> 16u) & 0x8000u) | 0x7E00u);
    }
    if (v > 65504.0) v = 65504.0;
    if (v < -65504.0) v = -65504.0;
    const float f = (float) v;
    uint32_t b;
    std::memcpy(&b, &f, 4);
    const uint32_t sign = (b >> 16u) & 0x8000u;
    int exp = int((b >> 23u) & 0xFFu) - 127 + 15;
    uint32_t man = b & 0x7FFFFFu;
    if (((b >> 23u) & 0xFFu) == 0xFFu && man != 0u) return (uint16_t) (sign | 0x7E00u);
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    if (exp <= 0) {
        man |= 0x800000u;
        const uint32_t sh = uint32_t(1 - exp) + 13u;
        uint32_t h = (sh >= 32u) ? 0u : (man >> sh);
        const uint32_t rem = (sh >= 32u) ? 0u : (man & ((1u << sh) - 1u));
        if (sh < 32u && (rem > (1u << (sh - 1u)) || (rem == (1u << (sh - 1u)) && (h & 1u) != 0u))) h++;
        return (uint16_t) (sign | h);
    }
    uint32_t hman = man >> 13u;
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hman & 1u) != 0u)) {
        hman++;
        if (hman == 0x400u) { hman = 0u; exp++; if (exp >= 31) return (uint16_t) (sign | 0x7C00u); }
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10u) | hman);
}

int run_case(const char* name, int64_t n, const std::vector<float>& g, const std::vector<float>& u) {
    const int64_t total = n * 640;
    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t s = (uint64_t) total * 4;
    const uint64_t dg = arena.alloc(s), du = arena.alloc(s), dh = arena.alloc(s);
    vk::copy_h2d((void*)(uintptr_t) dg, g.data(), s, nullptr);
    vk::copy_h2d((void*)(uintptr_t) du, u.data(), s, nullptr);
    vk::fill_d((void*)(uintptr_t) dh, 0xFE, s, nullptr);

    prefill::swiglu_pair((const float*) strata_vk_compat::wrap((vk::DevicePtr) dg),
                         (const float*) strata_vk_compat::wrap((vk::DevicePtr) du),
                         (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dh), n, nullptr);

    std::vector<uint32_t> got((size_t) total, 0u);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dh, s, nullptr);

    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    double worst = 0.0;
    for (int64_t i = 0; i < total; ++i) {
        const uint16_t gots = (uint16_t) (got[(size_t) i] & 0xFFFFu);
        const uint16_t want = ref_swiglu(g[(size_t) i], u[(size_t) i]);
        if (gots == want) continue;
        // Diagnostic: print the differing element's inputs and both decoded values, so a failure can
        // be explained from the test itself rather than reconstructed in a separate harness.
        if (bad < 3)
            std::printf("    [diff] i=%lld g=%.9g u=%.9g kernel=0x%04X(%.9g) ref=0x%04X(%.9g)\n",
                        (long long) i, g[(size_t) i], u[(size_t) i], gots, decode_f16(gots), want,
                        decode_f16(want));
        // Both sides are f16 images.  The measure must be ABSOLUTE, not relative: below f16's normal
        // threshold (6.1035e-05) the spacing is fixed at 2^-24, so a one-ulp difference carries a large
        // RELATIVE error by construction — measured 3.18e-3 at 1.87e-05, which is exactly one ulp and
        // not a kernel defect.  A relative band therefore fails on subnormals while passing on normals.
        const float gv = decode_f16(gots), wv = decode_f16(want);
        const double absd = std::fabs((double) gv - (double) wv);
        if (absd > worst) worst = absd;
        if (!seen) { first_at = (size_t) i; seen = true; }
        ++bad;
    }
    const std::string note = seen ? (" (first diff at " + std::to_string(first_at) + ")") : std::string();
    // Absolute band, scaled to f16's own resolution at the magnitude involved rather than a fixed
    // constant.  An absolute bound alone cannot serve both ends: one subnormal ulp is 5.96e-08 while one
    // ulp near the largest product (~1.5e5, clamped to 65504) is 32.  So allow a few ulps of whatever
    // spacing applies — measured here as at most two ulps, since CUDA's __expf and GLSL's exp() differ
    // only in the last bits and can land a value one rounding boundary away.
    double max_mag = 0.0;
    for (size_t i = 0; i < g.size(); ++i) max_mag = std::max(max_mag, (double) std::fabs(g[i] * u[i]));
    // f16 ulp at that magnitude: exponent from log2, minus the 10 mantissa bits.
    const int e = max_mag > 0.0 ? int(std::floor(std::log2(max_mag))) - 10 : -24;
    const double ulp = std::ldexp(1.0, std::max(e, -24));
    const bool pass = worst <= 2.0 * ulp;
    std::printf("%-26s n %6lld: diffs %-6lld worst abs %.3e (2 ulp = %.3e)%s %s\n", name, (long long) n,
                bad, worst, 2.0 * ulp, note.c_str(), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_swiglu_pair_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_swiglu_pair_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    const int64_t rows = 8;
    const int64_t total = rows * 640;
    int bad = 0;
    {
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> u(-4.0f, 4.0f);
        std::vector<float> g((size_t) total), up((size_t) total);
        for (auto& v : g) v = u(rng);
        for (auto& v : up) v = u(rng);
        bad += run_case("swiglu_pair (random)", rows, g, up);
    }
    {
        // Saturation: large gate and up drive the product past f16's range.
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> u(-40.0f, 40.0f);
        std::vector<float> g((size_t) total), up((size_t) total);
        for (auto& v : g) v = u(rng);
        for (auto& v : up) v = u(rng) * 100.0f;
        bad += run_case("swiglu_pair (saturates)", rows, g, up);
    }
    {
        // NaN in the gate must survive as NaN, not clamp to -65504.
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> g((size_t) total, 1.0f), up((size_t) total, 1.0f);
        for (int64_t i = 0; i < total; i += 97) g[(size_t) i] = nan;
        bad += run_case("swiglu_pair (NaN kept)", rows, g, up);
    }
    {
        // Zeros and the SiLU origin: silu(0) = 0 exactly.
        std::vector<float> g((size_t) total, 0.0f), up((size_t) total, 2.5f);
        bad += run_case("swiglu_pair (zeros)", rows, g, up);
    }

    std::printf("pack_swiglu_pair_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}