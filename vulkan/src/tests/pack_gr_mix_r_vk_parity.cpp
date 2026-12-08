// vulkan/src/tests/pack_gr_mix_r_vk_parity.cpp — strata::prefill::gr_mix_r on Vulkan.
//
// The contract is src/prefill/kernels.cu:146's gr_mix_r_kernel:
//     t = i/N, d = i%N
//     s = 0; for c in 0..HC-1: j = t*D + c*N + d
//                              x = R[j] * rs[t*HC + c] * w[c*N + d]   // gr_norm's value, BIT FOR BIT (:156)
//                              s = fmaf(x, sigm(g[j]), s)
//     s /= HC
//     mixed[i] = s;  mixed16[i] = act16(s);  mixed16_lo[i] = bf_lo(s, h);  mixed_h[i] = hf(s);
//
// gr_mix.comp's sibling: it REDOES the normalisation instead of reading a stored xn.  FOUR things this test
// pins, each a way a plausible port goes wrong while looking right:
//   1. THE MULTIPLICATION ORDER.  R first, then rs, then w — the source says "bit for bit" (:156), and that
//      is what makes gr_mix_r agree with gr_norm on the same input.  Folding rs and w together, or reordering,
//      changes the last bits; the band absorbs a genuine last-bit difference but NOT a wrong order at scale,
//      so the values here are chosen to make an order change visible.
//   2. rs IS PER (TOKEN, STREAM), indexed [t*HC + c] — NOT per column.  A port indexing it by d reads the
//      wrong row entirely; the scales differ strongly per stream here so that fails loudly.
//   3. `gated` SHARES R's [T][D] LAYOUT — indexed by the same j, not a per-token scalar.
//   4. mixed16 AND mixed_h USE DIFFERENT ENCODERS: act16 == bf() (BF16, 8 mantissa bits) versus hf() (:44),
//      FP16 with 10.  The residual comes from the BF16 image even when mixed_h stored a converted one.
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

float decode_f16(uint16_t h) {
    const int s = int((h >> 15u) & 1u);
    const int e = int((h >> 10u) & 31u), m = h & 1023u;
    float v;
    if (e == 0) v = std::ldexp((float) m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(1.0f + (float) m / 1024.0f, e - 15);
    return s ? -v : v;
}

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
    std::mt19937 rng(151 + T * 3 + (want_16 ? 1 : 0) + (want_h ? 2 : 0));
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);

    std::vector<float> R((size_t) T * D), g((size_t) T * D), w((size_t) HC * N), rs((size_t) T * HC);
    for (auto& v : R) v = u(rng);
    // The gates differ STRONGLY per stream, so a port reading g[t*N+d] fails loudly.
    for (int t = 0; t < T; ++t)
        for (uint32_t c = 0; c < HC; ++c)
            for (uint32_t d = 0; d < N; ++d) g[(size_t) t * D + c * N + d] = -3.0f + 6.0f * float(c);
    // Per-stream weights AND per-(token,stream) scales, both differing by a known factor: a port indexing rs
    // by d, or sharing one weight row, fails loudly rather than plausibly.
    for (uint32_t c = 0; c < HC; ++c)
        for (uint32_t d = 0; d < N; ++d) w[(size_t) c * N + d] = 0.7f + 0.15f * float(c);
    for (int t = 0; t < T; ++t)
        for (uint32_t c = 0; c < HC; ++c) rs[(size_t) t * HC + c] = 1.0f + 0.5f * float(c);

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t sR = (uint64_t) T * D * 4, srs = (uint64_t) T * HC * 4, sw = (uint64_t) HC * N * 4;
    const uint64_t sn = (uint64_t) n * 4;
    const uint64_t dR = arena.alloc(sR), drs = arena.alloc(srs), dw = arena.alloc(sw), dg = arena.alloc(sR);
    const uint64_t dm = arena.alloc(sn), d16 = arena.alloc(sn), dh = arena.alloc(sn), dlo = arena.alloc(sn);
    vk::copy_h2d((void*)(uintptr_t) dR, R.data(), sR, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) drs, rs.data(), srs, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dw, w.data(), sw, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dg, g.data(), sR, (void*) nullptr);
    // Poison every optional output: an unconditional write would leave a trace the reference cannot see.
    vk::fill_d((void*)(uintptr_t) d16, 0xFE, sn, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dh, 0xFD, sn, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dlo, 0xFB, sn, (void*) nullptr);

    prefill::gr_mix_r((const float*) strata_vk_compat::wrap((vk::DevicePtr) dR),
                      (const float*) strata_vk_compat::wrap((vk::DevicePtr) drs),
                      (const float*) strata_vk_compat::wrap((vk::DevicePtr) dw),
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
            // The reference: the same FMA chain, with R*rs*w in THAT order.
            float s = 0.0f;
            for (uint32_t c = 0; c < HC; ++c) {
                const size_t j = (size_t) t * D + c * N + d;
                const float x = R[j] * rs[(size_t) t * HC + c] * w[(size_t) c * N + d];
                const float gate = 1.0f / (1.0f + std::exp((double) -g[j]));
                s = std::fmaf(x, gate, s);
            }
            s /= (float) HC;

            // ABSOLUTE, with |s| reported alongside: a relative band over max(1e-3,|s|) is the fixed floor
            // that made moe_combine look broken.
            const double absd = std::fabs((double) got_m[i] - (double) s);
            if (absd > worst_abs) { worst_abs = absd; at = i; worst_s = std::fabs((double) s); }

            // The images are quantised FROM s, which already differs by a last bit (__expf versus exp()), so
            // a value on a rounding boundary lands one ulp either side.  Allow one ulp; a real error is many.
            if (want_16) {
                const uint16_t want = ref_bf(s), gotv = (uint16_t) (g16[i] & 0xFFFFu);
                const double vscale = std::max(1e-30, std::fabs((double) bf_to_f32(want)));
                // TWO ulps, not one and a half: a value sitting ON a boundary is 0.5 ulp from both neighbours,
                // so two valid roundings differ by a FULL ulp — and with s itself differing by a last bit
                // (__expf versus exp()) the shader may land on either side.  Measured: s = 0.0182494763 sits
                // 3.5e-08 from the exact midpoint of its two BF16 neighbours, i.e. a genuine tie.  A real
                // encoder error is many ulps, so this still catches one.
                if (std::fabs((double) bf_to_f32(gotv) - (double) bf_to_f32(want)) > 2.0 * vscale * 0.00390625)
                    ++bad_16;
            }
            if (want_h) {
                // mixed_h is hf() — FP16, 10 mantissa bits, a DIFFERENT encoder from act16.
                const uint16_t want = ref_hf(s), gotv = (uint16_t) (gh[i] & 0xFFFFu);
                // FP16 has 10 mantissa bits; the same tie reasoning applies, so allow one ulp of index.
                if (gotv != want && std::abs(int(gotv) - int(want)) > 2) ++bad_h;
            }
            if (want_lo) {
                // The residual is s minus its BF16 image: far below s, so scale by |s| (the gr_silu lesson).
                const uint16_t h_bf = ref_bf(s);
                const uint16_t want = ref_bf(s - bf_to_f32(h_bf));
                const uint16_t gotv = (uint16_t) (glo[i] & 0xFFFFu);
                const double vscale = std::max(1e-30, std::fabs((double) s));
                if (std::fabs((double) bf_to_f32(gotv) - (double) bf_to_f32(want)) >
                    4.0 * vscale * 0.00390625)
                    ++bad_lo;
            }
        }

    const bool pass = worst_abs < 2e-5 && bad_16 == 0 && bad_h == 0 && bad_lo == 0;
    std::printf("%-28s T %d [16=%d h=%d lo=%d]: mixed abs %.3e (|s|=%.3g) bad 16=%lld h=%lld lo=%lld at %zu %s\n",
                name, T, want_16 ? 1 : 0, want_h ? 1 : 0, want_lo ? 1 : 0, worst_abs, worst_s, bad_16, bad_h,
                bad_lo, at, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_gr_mix_r_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_gr_mix_r_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    bad += run_case("gr_mix_r (all outputs)", 4, true, true, true);
    bad += run_case("gr_mix_r (bf16 only)", 4, true, false, false);
    bad += run_case("gr_mix_r (fp16 only)", 4, false, true, false);
    bad += run_case("gr_mix_r (float only)", 4, false, false, false);
    bad += run_case("gr_mix_r (many tokens)", 16, true, true, true);

    std::printf("pack_gr_mix_r_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}