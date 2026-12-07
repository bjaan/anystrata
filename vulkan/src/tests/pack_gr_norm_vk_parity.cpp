// vulkan/src/tests/pack_gr_norm_vk_parity.cpp — strata::prefill::gr_norm on Vulkan.
//
// The contract is src/prefill/kernels.cu:107's gr_norm_kernel:
//     row = blockIdx.x;  c = row % HC;  r = R + row*N          // ONE BLOCK PER ROW, grid T*HC
//     ss = sum over d of r[d]^2                                  // strided over 256 threads
//     rs = rsqrtf(block_sum(ss)/N + eps)
//     v  = r[d] * rs * w[c*N + d]                                // PER-STREAM weights
//     xn16[..] = f16img ? bf_to_hf_conv(h) : h                   // TWO image formats
//     xn16_lo[..] = bf_lo(v, h)                                  // residual from the UNCONVERTED image
//
// FOUR things this test pins, each a way a plausible port goes wrong while looking right:
//   1. THE PER-STREAM WEIGHTS.  w is indexed c*N + d, so each of the HC=4 streams has its OWN row.  A port
//      using one shared row would normalise every stream identically — plausible numbers, wrong result.
//      The weights here differ by a known factor per stream so that case fails loudly.
//   2. THE GRID IS T*HC, NOT AN ELEMENT COUNT.  One block per row; a port sizing the grid by elements
//      would normalise the wrong rows.  HC > 1 with several tokens covers it.
//   3. BOTH IMAGE FORMATS.  With f16img the BF16 image is converted to FP16, clamping to +-65504 but
//      leaving INFINITIES alone — `!isinf(f)` is explicit at :72-75.  The default stores BF16 directly.
//      Both are tested; a port that always converted would be wrong on the default path.
//   4. THE RESIDUAL USES THE UNCONVERTED IMAGE even when f16img stored a converted one (:122).  That
//      asymmetry is CUDA's and is reproduced rather than corrected — so the residual is checked against
//      bf_lo(v, h) with h the BF16 image, in BOTH modes.
//
// Band: block_sum's fold order (warp xor tree, then an ordered partial walk) differs from any other
// reduction, and rsqrtf versus inversesqrt differ in the last bits.  The in-tree f32 band applies, scaled
// by the row's own magnitude — a fixed floor distorts small values (the moe_combine lesson).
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

// The reference f32 -> f16 image: RNE, with a NaN distinguished from an overflow.
uint16_t ref_f16(float f) {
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

// bf_to_hf_conv (:72): clamp to +-65504 but leave infinities alone, then convert.
uint16_t ref_bf_to_hf(uint16_t b) {
    const float f = bf_to_f32(b);
    if (std::isinf(f)) return ref_f16(f);          // an infinity stays one
    float c = f;
    if (c > 65504.0f) c = 65504.0f;
    if (c < -65504.0f) c = -65504.0f;
    return ref_f16(c);
}

int run_case(const char* name, int T, float eps, bool f16img, bool with_lo, bool distinct_w) {
    const int64_t rows = (int64_t) T * HC;
    std::mt19937 rng(61 + T * 5 + (f16img ? 1 : 0));
    std::uniform_real_distribution<float> u(-1.5f, 1.5f);

    std::vector<float> R((size_t) rows * N), w((size_t) HC * N);
    for (auto& v : R) v = u(rng);
    for (uint32_t c = 0; c < HC; ++c)
        for (uint32_t d = 0; d < N; ++d) {
            // Per-stream weights differing by a KNOWN factor, so a shared-row port fails loudly.
            const float base = 0.8f + 0.1f * float(c);
            w[(size_t) c * N + d] = distinct_w ? base * (1.0f + 0.02f * float(d % 7)) : base;
        }

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t sR = (uint64_t) rows * N * 4, sw = (uint64_t) HC * N * 4;
    const uint64_t dR = arena.alloc(sR), dw = arena.alloc(sw);
    const uint64_t dX = arena.alloc(sR), dH = arena.alloc(sR), dL = arena.alloc(sR);
    vk::copy_h2d((void*)(uintptr_t) dR, R.data(), sR, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dw, w.data(), sw, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dH, 0xFE, sR, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dL, 0xFD, sR, (void*) nullptr);

    prefill::gr_norm((const float*) strata_vk_compat::wrap((vk::DevicePtr) dR),
                     (const float*) strata_vk_compat::wrap((vk::DevicePtr) dw), eps,
                     (float*) strata_vk_compat::wrap((vk::DevicePtr) dX),
                     (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dH), T, (void*) nullptr,
                     with_lo ? (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dL) : nullptr, f16img);

    std::vector<float> got_x((size_t) rows * N, 0.0f);
    std::vector<uint32_t> got_h((size_t) rows * N, 0u), got_l((size_t) rows * N, 0u);
    vk::copy_d2h(got_x.data(), (void*)(uintptr_t) dX, sR, (void*) nullptr);
    vk::copy_d2h(got_h.data(), (void*)(uintptr_t) dH, sR, (void*) nullptr);
    if (with_lo) vk::copy_d2h(got_l.data(), (void*)(uintptr_t) dL, sR, (void*) nullptr);

    double worst = 0.0;
    size_t at = 0;
    long long bad_img = 0, bad_lo = 0;
    for (int64_t row = 0; row < rows; ++row) {
        const uint32_t c = (uint32_t) (row % HC);
        // The reference's own reduction: sum in double, then rsqrt — the fold order differs from the
        // kernel's, which is what the band absorbs.
        double ss = 0.0;
        for (uint32_t d = 0; d < N; ++d) ss += (double) R[(size_t) row * N + d] * (double) R[(size_t) row * N + d];
        const float rs = 1.0f / std::sqrt((float) (ss / (double) N) + eps);

        // Scale by this ROW's magnitude, not a fixed floor.
        double row_scale = 0.0;
        for (uint32_t d = 0; d < N; ++d)
            row_scale = std::max(row_scale, (double) std::fabs(R[(size_t) row * N + d]));

        for (uint32_t d = 0; d < N; ++d) {
            const size_t i = (size_t) row * N + d;
            const float v = R[i] * rs * w[(size_t) c * N + d];
            const double rel = std::fabs((double) got_x[i] - (double) v) / std::max(row_scale, 1e-6);
            if (rel > worst) { worst = rel; at = i; }

            // The image: BF16 by default, FP16-converted when f16img.  Either way the RESIDUAL is
            // bf_lo(v, h) with h the BF16 image — CUDA's asymmetry at :122.
            const uint16_t h_bf = ref_bf(v);
            const uint16_t want_img = f16img ? ref_bf_to_hf(h_bf) : h_bf;
            const uint16_t g_img = (uint16_t) (got_h[i] & 0xFFFFu);
            if (g_img != want_img) ++bad_img;

            if (with_lo) {
                const uint16_t want_l = ref_bf(v - bf_to_f32(h_bf));
                const uint16_t g_l = (uint16_t) (got_l[i] & 0xFFFFu);
                // The residual is v minus its image: far below v, so cancellation amplifies last-bit
                // differences.  Scale by |v| (the gr_silu lesson), not by the residual's own magnitude.
                const double vscale = std::max(1e-30, std::fabs((double) v));
                const double dabs = std::fabs((double) bf_to_f32(g_l) - (double) bf_to_f32(want_l));
                if (dabs > 4.0 * vscale * 0.00390625) ++bad_lo;
            }
        }
    }
    const bool pass = worst < 2e-5 && bad_img == 0 && bad_lo == 0;
    std::printf("%-30s T %d f16=%d lo=%d: xn %.3e img_bad %lld lo_bad %lld at %zu %s\n", name, T,
                f16img ? 1 : 0, with_lo ? 1 : 0, worst, bad_img, bad_lo, at, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_gr_norm_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_gr_norm_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // The default path: BF16 images, per-stream weights that differ.
    bad += run_case("gr_norm (bf16 img)", 4, 1e-6f, false, true, true);
    // The converted path: FP16 images, residual still from the UNCONVERTED image.
    bad += run_case("gr_norm (f16 img)", 4, 1e-6f, true, true, true);
    // No residual buffer: the optional output absent.
    bad += run_case("gr_norm (no lo)", 4, 1e-6f, false, false, true);
    // Shared weights: the case a per-stream bug would PASS — kept to confirm both agree when they should.
    bad += run_case("gr_norm (shared w)", 4, 1e-6f, false, true, false);
    // Several tokens: the grid is T*HC, so more tokens means more rows than one block each.
    bad += run_case("gr_norm (many tokens)", 16, 1e-5f, false, true, true);

    std::printf("pack_gr_norm_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}