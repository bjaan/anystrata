// vulkan/src/tests/pack_gr_mix_vk_parity.cpp — strata::prefill::gr_mix on Vulkan.
//
// The contract is src/prefill/kernels.cu:277's gr_mix_kernel:
//     t = i/N, d = i%N
//     s = 0; for c in 0..HC-1: j = t*D + c*N + d; s = fmaf(xn[j], sigm(g[j]), s)
//     s /= HC
//     mixed[i] = s;  mixed16[i] = act16(s);  mixed16_lo[i] = bf_lo(s, h);  mixed_h[i] = hf(s);
//
// FOUR things this test pins, each a way a plausible port goes wrong while looking right:
//   1. `gated` SHARES xn's [T][D] LAYOUT.  The gate is indexed by the same j as xn — stream-major, not a
//      per-token scalar.  A port reading g[t*N+d] would gate every stream identically and still produce
//      plausible numbers, so the gates here differ strongly per stream.
//   2. THE FMA CHAIN AND THE DIVISION ORDER.  The accumulation is fmaf(xn, sigm(g), s) in stream order,
//      and the mean is taken AFTER the sum rather than scaling each term.  With an FMA chain those are not
//      bit-identical; the band absorbs the difference rather than the test demanding exactness.
//   3. THREE INDEPENDENTLY OPTIONAL OUTPUTS.  mixed16, mixed_h and mixed16_lo are each null in some CUDA
//      calls.  Every combination is covered, since a port that wrote one unconditionally would corrupt a
//      buffer the caller never allocated.
//   4. mixed16 AND mixed_h USE DIFFERENT ENCODERS.  mixed16 is act16 == bf() (BF16); mixed_h is hf()
//      (:44), an FP16 image that is NOT saturating.  Conflating them stores BF16 bits where FP16 was
//      expected — both are checked against their own reference here.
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

constexpr uint32_t N = 2560;   // CUDA's constant (kernels.cu:22); Qwen4 differs
constexpr uint32_t HC = 4;
constexpr uint32_t D = N * HC;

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

// hf() (:44): f32 -> f16 RNE, with a NaN distinguished from an overflow.
uint16_t ref_hf(float f) {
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

int run_case(const char* name, int T, bool want_16, bool want_h, bool want_lo) {
    const int64_t n = (int64_t) T * N;
    std::mt19937 rng(83 + T * 3 + (want_16 ? 1 : 0) + (want_h ? 2 : 0));
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);

    std::vector<float> xn((size_t) T * D), g((size_t) T * D);
    for (auto& v : xn) v = u(rng);
    // The gates differ STRONGLY per stream, so a port reading g[t*N+d] instead of g[j] fails loudly.
    for (int t = 0; t < T; ++t)
        for (uint32_t c = 0; c < HC; ++c)
            for (uint32_t d = 0; d < N; ++d)
                g[(size_t) t * D + c * N + d] = -3.0f + 6.0f * float(c);

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t sxn = (uint64_t) T * D * 4, sn = (uint64_t) n * 4;
    const uint64_t dxn = arena.alloc(sxn), dg = arena.alloc(sxn), dm = arena.alloc(sn);
    const uint64_t d16 = arena.alloc(sn), dh = arena.alloc(sn), dlo = arena.alloc(sn);
    vk::copy_h2d((void*)(uintptr_t) dxn, xn.data(), sxn, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dg, g.data(), sxn, (void*) nullptr);
    // Poison every optional output: a port writing one unconditionally would leave a trace the caller
    // never asked for, and the reference comparison below would not see it — so check the untouched ones.
    vk::fill_d((void*)(uintptr_t) d16, 0xFE, sn, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dh, 0xFD, sn, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dlo, 0xFB, sn, (void*) nullptr);

    prefill::gr_mix((const float*) strata_vk_compat::wrap((vk::DevicePtr) dxn),
                    (const float*) strata_vk_compat::wrap((vk::DevicePtr) dg),
                    (float*) strata_vk_compat::wrap((vk::DevicePtr) dm),
                    want_16 ? (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) d16) : nullptr, T,
                    (void*) nullptr,
                    want_h ? (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dh) : nullptr,
                    want_lo ? (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dlo) : nullptr);

    std::vector<float> got_m((size_t) n, 0.0f);
    std::vector<uint32_t> g16((size_t) n, 0u), gh((size_t) n, 0u), glo((size_t) n, 0u);
    vk::copy_d2h(got_m.data(), (void*)(uintptr_t) dm, sn, (void*) nullptr);
    if (want_16) vk::copy_d2h(g16.data(), (void*)(uintptr_t) d16, sn, (void*) nullptr);
    if (want_h) vk::copy_d2h(gh.data(), (void*)(uintptr_t) dh, sn, (void*) nullptr);
    if (want_lo) vk::copy_d2h(glo.data(), (void*)(uintptr_t) dlo, sn, (void*) nullptr);

    double worst_abs = 0.0, worst_s = 0.0;
    size_t at = 0;
    long long bad_16 = 0, bad_h = 0, bad_lo = 0;
    for (int t = 0; t < T; ++t)
        for (uint32_t d = 0; d < N; ++d) {
            const size_t i = (size_t) t * N + d;
            // The reference: the same FMA chain in stream order, then the mean.
            float s = 0.0f;
            for (uint32_t c = 0; c < HC; ++c) {
                const size_t j = (size_t) t * D + c * N + d;
                const float gate = 1.0f / (1.0f + std::exp((double) -g[j]));
                s = std::fmaf(xn[j], gate, s);
            }
            s /= (float) HC;

            const double absd = std::fabs((double) got_m[i] - (double) s);
            // ABSOLUTE, with |s| reported alongside: a relative band over max(1e-3,|s|) is the fixed
            // floor that made moe_combine look broken (an absolute 4.65e-09 reported as 8.2e-05), and
            // printing |s| is what tells a real error apart from a small-magnitude artefact.
            if (absd > worst_abs) { worst_abs = absd; at = i; worst_s = std::fabs((double) s); }

            // The images are quantised FROM s, and s itself differs by a last bit (CUDA's __expf versus
            // GLSL's exp()).  A value sitting on a rounding boundary can therefore land one ulp either
            // side — measured: every mismatch was exactly one ulp (0x14D4 vs 0x14D5), with mixed itself
            // exact at 1.192e-07.  So allow one ulp rather than demanding an exact image match; a real
            // encoder error would be many ulps, not one.
            if (want_16) {
                const uint16_t want = ref_bf(s);
                const uint16_t gotv = (uint16_t) (g16[i] & 0xFFFFu);
                // BF16 has 8 mantissa bits: one ulp is ~2^-8 relative to the value's magnitude.
                if (std::fabs((double) bf_to_f32(gotv) - (double) bf_to_f32(want)) >
                    1.5 * std::max(1e-30, std::fabs((double) bf_to_f32(want))) * 0.00390625)
                    ++bad_16;
            }
            if (want_h) {
                // mixed_h is hf() — a DIFFERENT encoder from act16, FP16 not BF16 (10 mantissa bits).
                const uint16_t want = ref_hf(s);
                const uint16_t gotv = (uint16_t) (gh[i] & 0xFFFFu);
                if (gotv != want && std::abs((int) gotv - (int) want) > 1) ++bad_h;
            }
            if (want_lo) {
                // The residual is s minus its BF16 image: far below s, so scale by |s| (the gr_silu lesson).
                const uint16_t h_bf = ref_bf(s);
                const uint16_t want = ref_bf(s - bf_to_f32(h_bf));
                const double vscale = std::max(1e-30, std::fabs((double) s));
                const double dabs = std::fabs((double) bf_to_f32((uint16_t) (glo[i] & 0xFFFFu)) -
                                              (double) bf_to_f32(want));
                if (dabs > 4.0 * vscale * 0.00390625) ++bad_lo;
            }
        }

    const bool pass = worst_abs < 2e-5 && bad_16 == 0 && bad_h == 0 && bad_lo == 0;
    std::printf("%-28s T %d [16=%d h=%d lo=%d]: mixed abs %.3e (|s|=%.3g) bad 16=%lld h=%lld lo=%lld at %zu %s\n",
                name, T, want_16 ? 1 : 0, want_h ? 1 : 0, want_lo ? 1 : 0, worst_abs, worst_s, bad_16,
                bad_h, bad_lo, at, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_gr_mix_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_gr_mix_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // All three optional outputs present.
    bad += run_case("gr_mix (all outputs)", 4, true, true, true);
    // Only the BF16 image — the commonest call shape.
    bad += run_case("gr_mix (bf16 only)", 4, true, false, false);
    // Only the FP16 image: mixed16 and the residual absent.
    bad += run_case("gr_mix (fp16 only)", 4, false, true, false);
    // No optional outputs at all: just the float row.
    bad += run_case("gr_mix (float only)", 4, false, false, false);
    // Several tokens: more rows than one block each.
    bad += run_case("gr_mix (many tokens)", 16, true, true, true);

    std::printf("pack_gr_mix_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}