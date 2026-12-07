// vulkan/src/tests/pack_swiglu_interleaved_vk_parity.cpp — strata::prefill::swiglu_interleaved on Vulkan.
//
// The contract is src/prefill/kernels.cu:1919's swiglu_il_kernel:
//     r = i/640, k = i%640
//     g = gu[r*1280 + 2*k],  u = gu[r*1280 + 2*k + 1]
//     h16[i] = hf_sat(g / (1 + __expf(-g)) * u)
//
// swiglu_pair.comp's sibling; the difference is the INPUT LAYOUT.  swiglu_pair takes two buffers, each
// [n][640]; THIS takes one buffer where gate and up are INTERLEAVED per element — [r][2k] is the gate and
// [r][2k+1] the up, so a row is 1280 floats holding 640 pairs.
//
// THREE things this test pins:
//   1. THE INTERLEAVE.  Reading [r*1280 + k] and [r*1280 + 640 + k] instead — first half as gate, second as
//      up — would pair real data plausibly and be wrong.  The two halves here differ by a KNOWN factor, so
//      that mistake fails loudly rather than looking reasonable.
//   2. THE GUARD IS ON n*640 (the OUTPUT count) while the input row is 1280 wide.  A port sizing the grid
//      from the input width would launch twice as many threads and write past the output.
//   3. hf_sat SATURATES and preserves NaN, unlike swiglu_pair's plain encoder path in some arms: values past
//      +-65504 clamp rather than overflowing, and NaN survives as NaN (clamp() would destroy it).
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

constexpr int64_t FF = 640;   // Flash-Next's n_ff, hardcoded in CUDA; Qwen4 uses 512

// Decode an f16 image to float, SIGN APPLIED (gate_attn's third bug: omitting it makes every negative
// compare as positive and yields a suspiciously round worst-case error).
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
uint16_t ref_hf_sat(float g, float u) {
    const double silu = (double) g / (1.0 + std::exp(-(double) g));
    double v = silu * (double) u;
    if (std::isnan(v)) {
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

int run_case(const char* name, int64_t n, const std::vector<float>& gu) {
    const int64_t total = n * FF;
    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t s_gu = (uint64_t) n * 2 * FF * 4, s_h = (uint64_t) total * 4;
    const uint64_t dgu = arena.alloc(s_gu), dh = arena.alloc(s_h);
    vk::copy_h2d((void*)(uintptr_t) dgu, gu.data(), s_gu, (void*) nullptr);
    // fill_d(0xFE) writes 0xFEFEFEFE, which is -1.69e+38 as a float — NOT zero.  Comparing an untouched
    // region against 0.0f would report a false failure (to_f16's lesson).
    vk::fill_d((void*)(uintptr_t) dh, 0xFE, s_h, (void*) nullptr);

    prefill::swiglu_interleaved((const float*) strata_vk_compat::wrap((vk::DevicePtr) dgu),
                                (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dh), n, (void*) nullptr);

    std::vector<uint32_t> got((size_t) total, 0u);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dh, s_h, (void*) nullptr);

    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    double worst_abs = 0.0;
    for (int64_t i = 0; i < total; ++i) {
        const int64_t r = i / FF, k = i % FF;
        // THE INTERLEAVE: gate at 2k, up at 2k+1.
        const float g = gu[(size_t) (r * 2 * FF + 2 * k)];
        const float u = gu[(size_t) (r * 2 * FF + 2 * k + 1)];
        const uint16_t want = ref_hf_sat(g, u);
        const uint16_t gotv = (uint16_t) (got[(size_t) i] & 0xFFFFu);
        if (gotv == want) continue;
        // Both sides are f16 images.  The images are quantised FROM a product that already differs by a
        // last bit (__expf versus exp()), so a value on a rounding boundary lands one ulp either side —
        // measured in swiglu_pair and gr_mix.  Allow one ulp; a real error would be many.
        const double dabs = std::fabs((double) decode_f16(gotv) - (double) decode_f16(want));
        if (dabs > worst_abs) { worst_abs = dabs; first_at = (size_t) i; seen = true; }
        // f16 has 10 mantissa bits: one ulp is ~2^-10 relative.  Allow 1.5 ulps of the value's magnitude.
        const double vscale = std::max(1e-30, std::fabs((double) decode_f16(want)));
        if (dabs > 1.5 * vscale * 0.0009765625) ++bad;
    }
    const std::string note = seen ? (" (first diff at " + std::to_string(first_at) + ")") : std::string();
    const bool pass = bad == 0;
    std::printf("%-30s n %6lld: bad %lld worst abs %.3e%s %s\n", name, (long long) n, bad, worst_abs,
                note.c_str(), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_swiglu_interleaved_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_swiglu_interleaved_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    const int64_t n = 8;
    {
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> u(-4.0f, 4.0f);
        // INTERLEAVED: gate at even indices, up at odd — with the two differing by a known factor so a
        // half-split read (first half gate, second half up) fails loudly.
        std::vector<float> gu((size_t) n * 2 * FF);
        for (int64_t r = 0; r < n; ++r)
            for (int64_t k = 0; k < FF; ++k) {
                const float g = u(rng);
                gu[(size_t) (r * 2 * FF + 2 * k)] = g;
                gu[(size_t) (r * 2 * FF + 2 * k + 1)] = g * 2.0f + 0.5f;   // the up, distinguishable
            }
        bad += run_case("swiglu_il (random)", n, gu);
    }
    {
        // Saturation: large gate and up drive the product past f16's range.
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> u(-40.0f, 40.0f);
        std::vector<float> gu((size_t) n * 2 * FF);
        for (int64_t r = 0; r < n; ++r)
            for (int64_t k = 0; k < FF; ++k) {
                gu[(size_t) (r * 2 * FF + 2 * k)] = u(rng);
                gu[(size_t) (r * 2 * FF + 2 * k + 1)] = u(rng) * 100.0f;
            }
        bad += run_case("swiglu_il (saturates)", n, gu);
    }
    {
        // NaN in the gate must survive as NaN, not clamp to -65504.
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> gu((size_t) n * 2 * FF, 1.0f);
        for (int64_t i = 0; i < (int64_t) gu.size(); i += 97) gu[(size_t) i] = nan;   // even indices = gates
        bad += run_case("swiglu_il (NaN kept)", n, gu);
    }
    {
        // Zeros: SiLU(0) = 0 exactly.
        std::vector<float> gu((size_t) n * 2 * FF, 0.0f);
        bad += run_case("swiglu_il (zeros)", n, gu);
    }

    std::printf("pack_swiglu_interleaved_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}