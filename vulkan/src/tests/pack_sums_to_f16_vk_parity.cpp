// vulkan/src/tests/pack_sums_to_f16_vk_parity.cpp — strata::prefill::sums_to_f16 on Vulkan, BIT-EXACT.
//
// The contract is src/prefill/kernels.cu:2674's sums_to_f16_kernel: y[i] = hf_sat(x[i]), where hf_sat
// (:62) is `hf(isnan(f) ? f : fminf(fmaxf(f,-65504),65504))`.  Two properties separate this from the
// non-saturating to_f16, and both are checked here because getting either wrong is a silent wrong answer:
//
//   * SATURATION.  Values past +-65504 clamp to the boundary rather than overflowing to infinity.  The
//     source comment at :45-47 gives the reason: a token with a massive activation must not become inf
//     and then NaN in the down projection.  A port using the plain RNE encoder would produce infinities.
//   * NaN PRESERVES.  hf_sat's ternary keeps NaN as NaN; fminf/fmaxf "would make it -65504 and hide
//     where it came from" (:47).  GLSL's clamp() destroys NaN, so the branch must be explicit — and a
//     test that only checked finite values would never notice.
//
// The reference is written independently of the .comp: clamp-then-RNE for finite inputs, pass-through
// for NaN, compared by WORDS since f16 rounding has no accumulation order.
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

// The reference: hf_sat spelled independently — clamp to +-65504 unless NaN, then RNE to f16.
uint16_t ref_hf_sat(float f) {
    if (std::isnan(f)) {
        // NaN passes through.  The hardware conversion (== CUDA __float2half_rn, measured) gives 0x7E00:
        // exponent all ones with the mantissa MSB set.  0x7C00 would be INFINITY — a zero mantissa is
        // not a NaN — which is exactly the collapse hf_sat exists to prevent.
        uint32_t b;
        std::memcpy(&b, &f, 4);
        return (uint16_t) (((b >> 16u) & 0x8000u) | 0x7E00u);
    }
    const float c = std::fmin(std::fmax(f, -65504.0f), 65504.0f);
    uint32_t b;
    std::memcpy(&b, &c, 4);
    const uint32_t sign = (b >> 16u) & 0x8000u;
    int exp = int((b >> 23u) & 0xFFu) - 127 + 15;
    uint32_t man = b & 0x7FFFFFu;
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

int run_case(const char* name, const std::vector<float>& x) {
    const int64_t n = (int64_t) x.size();
    vk::Arena& a = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t sx = (uint64_t) n * 4;
    const uint64_t dx = a.alloc(sx), dy = a.alloc(sx);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), sx, nullptr);
    vk::fill_d((void*)(uintptr_t) dy, 0xFE, sx, nullptr);

    prefill::sums_to_f16((const float*) strata_vk_compat::wrap((vk::DevicePtr) dx),
                         (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dy), n, nullptr);

    std::vector<uint32_t> got((size_t) n, 0u);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dy, sx, nullptr);

    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    for (int64_t i = 0; i < n; ++i) {
        const uint16_t g = (uint16_t) (got[(size_t) i] & 0xFFFFu);
        const uint16_t w = ref_hf_sat(x[(size_t) i]);
        if (g != w) { if (!seen) { first_at = (size_t) i; seen = true; } ++bad; }
    }
    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool pass = bad == 0;
    std::printf("%-28s n %7lld: %s%s %s\n", name, (long long) n, pass ? "bit-exact" : "MISMATCH",
                note.c_str(), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_sums_to_f16_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_sums_to_f16_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    {
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> u(-8.0f, 8.0f);
        std::vector<float> x(65536);
        for (auto& v : x) v = u(rng);
        bad += run_case("sums_to_f16 (random)", x);
    }
    // THE point of the kernel: values past f16's range must SATURATE, not overflow to infinity.
    {
        std::vector<float> x;
        for (float m : {70000.0f, 1e6f, 1e30f, std::numeric_limits<float>::max(),
                        -70000.0f, -1e6f, -1e30f, -std::numeric_limits<float>::max()})
            x.push_back(m);
        bad += run_case("sums_to_f16 (saturates)", x);
    }
    // NaN must survive as NaN — clamp() would turn it into -65504 and hide its origin.
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> x = {nan, 1.0f, nan, -nan, 2.0f};
        bad += run_case("sums_to_f16 (NaN kept)", x);
    }
    // The boundary itself: exactly +-65504 is representable; just past it clamps.
    {
        std::vector<float> x = {65504.0f, -65504.0f, std::nextafter(65504.0f, 70000.0f),
                                std::nextafter(-65504.0f, -70000.0f), 0.0f, -0.0f};
        bad += run_case("sums_to_f16 (boundary)", x);
    }
    // Subnormals: the shift-and-round path in the encoder.
    {
        std::vector<float> x;
        for (int i = 1; i < 64; ++i) x.push_back((float) i * 5.96e-8f);
        bad += run_case("sums_to_f16 (subnormal)", x);
    }

    std::printf("pack_sums_to_f16_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}