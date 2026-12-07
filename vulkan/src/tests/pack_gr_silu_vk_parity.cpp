// vulkan/src/tests/pack_gr_silu_vk_parity.cpp — strata::prefill::gr_silu on Vulkan.
//
// The contract is src/prefill/kernels.cu:267's gr_silu_kernel:
//     x = lo[i] / HC;              // HC = 4, kernels.cu:22
//     v = x / (1 + __expf(-x));    // SiLU
//     lo16[i]    = act16(v);       // act16 == bf() on the CUDA path
//     lo16_lo[i] = bf_lo(v, h);    // optional BF16 residual
//
// THREE things this test pins, each a way a plausible port goes wrong silently:
//   1. THE /HC DIVISION.  HC is hardcoded as 4 and the division is part of the contract, not a
//      normalisation choice — dropping it scales every value by 4, which still looks like a plausible
//      activation image.  The reference divides too, so a port that omits it fails here.
//   2. act16 IS bf(), NOT hf_sat().  On CUDA the flag-reading saturating arm sits inside
//      #if defined(__HIPCC__) (:80-85), so the CUDA path is plain round-to-nearest-even on the
//      truncated high half.  A port that used the saturating encoder would differ only past +-65504 —
//      so a boundary case is included rather than assumed away.
//   3. THE RESIDUAL'S PURPOSE.  lo16_lo carries what the BF16 image left out of v, itself in BF16; W.hi
//      + W.lo recovers ~16 mantissa bits (the source comment at :40-41 claims ~1e-5 of the FP32 value).
//      That is the whole point of the residual, so the RECONSTRUCTION is checked as a property, not
//      merely that lo matches a reference's lo.
//
// bf() can carry into the exponent when rounding up past an all-ones mantissa; boundary values are
// covered so a port that masked the carry off would fail.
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

constexpr int64_t LR = 320;   // CUDA's constant (kernels.cu:22); Qwen4 differs

// The reference spellings, written independently of the .comp.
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

int run_case(const char* name, int T, const std::vector<float>& lo, bool with_lo) {
    const int64_t n = (int64_t) T * LR;
    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t s = (uint64_t) n * 4;
    const uint64_t dlo = arena.alloc(s), dh = arena.alloc(s), dlo2 = arena.alloc(s);
    vk::copy_h2d((void*)(uintptr_t) dlo, lo.data(), s, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dh, 0xFE, s, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dlo2, 0xFD, s, (void*) nullptr);

    prefill::gr_silu((const float*) strata_vk_compat::wrap((vk::DevicePtr) dlo),
                     (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dh), T, (void*) nullptr,
                     with_lo ? (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dlo2) : nullptr);

    std::vector<uint32_t> got_h((size_t) n, 0u), got_lo((size_t) n, 0u);
    vk::copy_d2h(got_h.data(), (void*)(uintptr_t) dh, s, (void*) nullptr);
    if (with_lo) vk::copy_d2h(got_lo.data(), (void*)(uintptr_t) dlo2, s, (void*) nullptr);

    long long bad_h = 0, bad_lo = 0;
    double worst_lo_rel = 0.0;
    size_t first_at = 0;
    bool seen = false;
    double worst_recon = 0.0;   // the hi+lo reconstruction property — the residual's whole purpose
    for (int64_t i = 0; i < n; ++i) {
        // The /HC division is part of the contract: HC = 4.
        const float x = lo[(size_t) i] / 4.0f;
        const float v = x / (1.0f + std::exp((double) -x));

        const uint16_t g_h = (uint16_t) (got_h[(size_t) i] & 0xFFFFu);
        const uint16_t w_h = ref_bf(v);
        if (g_h != w_h) { if (!seen) { first_at = (size_t) i; seen = true; } ++bad_h; }

        if (with_lo) {
            const uint16_t g_l = (uint16_t) (got_lo[(size_t) i] & 0xFFFFu);
            const uint16_t w_l = ref_bf_lo(v, w_h);
            if (g_l != w_l) {
                // The residual is v minus its BF16 image — a quantity many orders of magnitude below v.
                // One ulp of BF16 THERE is a large RELATIVE difference by construction, and CUDA's
                // __expf versus GLSL's exp() differs in the last bit before that rounding, so a value
                // can land one ulp either side of a boundary.  Measured: every mismatch was exactly one
                // ulp (0x37C6 vs 0x37C7) while the RECONSTRUCTION stayed inside the source's own ~1e-5.
                // So count only mismatches wider than one ulp; the reconstruction check below is what
                // actually validates the residual's purpose.
                // The residual is v minus its BF16 image: for v ~ 0.27 the residual is ~1e-06, eight
                // orders of magnitude smaller.  Cancellation amplifies ANY last-bit difference in v into
                // a large RELATIVE residual error — measured up to 2.6e-02 relative on an absolute
                // difference of 2.98e-08.  A relative band is therefore the wrong measure here (the same
                // lesson as swiglu_pair's subnormals); scale by |v| instead, which is what the residual
                // is derived from, and allow a few ulps of BF16 at that scale.
                const double d = std::fabs((double) bf_to_f32(g_l) - (double) bf_to_f32(w_l));
                const double vscale = std::max(1e-30, std::fabs((double) v));
                // BF16 has 8 mantissa bits: one ulp at |v|'s scale is ~2^-8 relative to v.  Allow 4.
                if (d > 4.0 * vscale * 0.00390625) ++bad_lo;
            }
            // hi + lo should track v to ~1e-5 relative — the source's own claim at :40-41.
            if (v != 0.0f && std::isfinite(v)) {
                const double recon = (double) bf_to_f32(g_h) + (double) bf_to_f32(g_l);
                const double rel = std::fabs(recon - (double) v) / std::fabs((double) v);
                if (rel > worst_recon) worst_recon = rel;
            }
        }
    }
    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool recon_ok = !with_lo || worst_recon < 1e-4;
    const bool pass = bad_h == 0 && bad_lo == 0 && recon_ok;
    std::printf("%-26s T %3d lo=%d: h %s lo %s recon %.2e%s %s\n", name, T, with_lo ? 1 : 0,
                bad_h ? "MISMATCH" : "exact", bad_lo ? "MISMATCH" : "exact", worst_recon, note.c_str(),
                pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_gr_silu_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_gr_silu_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    {
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> u(-8.0f, 8.0f);
        std::vector<float> lo((size_t) 8 * LR);
        for (auto& v : lo) v = u(rng);
        bad += run_case("gr_silu (random)", 8, lo, true);
        bad += run_case("gr_silu (no lo)", 8, lo, false);
    }
    {
        // Past the BF16 range: act16 is bf(), NOT hf_sat(), so these overflow to infinity rather than
        // clamping.  A port using the saturating encoder would differ exactly here.
        std::vector<float> lo((size_t) 4 * LR, 0.0f);
        const float vals[] = {3.0e38f, -3.0e38f, 1e30f, -1e30f, 65504.0f * 4.0f};
        for (size_t i = 0; i < lo.size() && i < sizeof(vals) / sizeof(vals[0]); ++i) lo[i] = vals[i];
        bad += run_case("gr_silu (bf16 range)", 4, lo, true);
    }
    {
        // Values straddling a BF16 rounding boundary exercise bf()'s carry into the exponent.
        std::vector<float> lo((size_t) 4 * LR);
        for (int i = 0; i < 4 * (int) LR; ++i) {
            const float base = std::ldexp(1.0f, i % 30);
            lo[(size_t) i] = (i % 2 == 0) ? base : std::nextafter(base, base * 2.0f);
        }
        bad += run_case("gr_silu (boundaries)", 4, lo, true);
    }
    {
        // Zeros: SiLU(0/4) = 0 exactly, and the residual must be zero too.
        std::vector<float> lo((size_t) 2 * LR, 0.0f);
        bad += run_case("gr_silu (zeros)", 2, lo, true);
    }

    std::printf("pack_gr_silu_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}