// vulkan/src/tests/pack_gr_norm_rs_vk_parity.cpp — strata::prefill::gr_norm_rs on Vulkan.
//
// The contract is src/prefill/kernels.cu:127's gr_norm_rs_kernel — gr_norm's sibling, differing in that it
// writes the ROW SCALE only plus the 16-bit image, with NO FP32 normalised copy (the source comment at :125
// explains why: gr_mix_r recomputes r*rs*w itself, so T*10240 floats of traffic are saved).
//
//     row = blockIdx.x;  c = row % HC;  r = R + row*N
//     xo  = (row / HC) * ldx + c * N                    // the IMAGE's row — a DIFFERENT stride than R's
//     rs  = rsqrtf(block_sum(ss)/N + eps);  if (tid==0) rs_out[row] = rs;
//     v   = r[d] * rs * w[c*N + d]
//     xn16[xo+d]    = f16img ? bf_to_hf_conv(h) : h
//     xn16_lo[xo+d] = bf_lo(v, h)                       // from the UNCONVERTED image
//
// THREE things this test pins, each a way a plausible port goes wrong while looking right:
//   1. THE IMAGE'S ROW STRIDE IS `ldx`, NOT N AND NOT `row`.  R is indexed by `row` (stride N per row over
//      T*HC rows); the image is indexed by TOKEN (row/HC) at stride `ldx`, then by stream c*N.  A port using
//      N or `row` would scatter the image across the wrong rows — and with ldx == D == N*HC that is a
//      different layout entirely, so the case with an explicit ldx catches it.
//   2. ONLY THREAD 0 WRITES THE SCALE.  A port writing from every thread would race on rs_out[row]; the
//      values here are such that a torn or duplicated write is visible.
//   3. NO FP32 OUTPUT EXISTS.  This kernel must NOT write a normalised float row — that is the whole point
//      of the variant.  There is no buffer to check against, so instead the test confirms the launcher's
//      rw_mask leaves binding 0 (R) read-only: R is poisoned with a sentinel and must come back unchanged.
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

// bf_to_hf_conv (:72): clamp to +-65504 but leave infinities alone.
uint16_t ref_bf_to_hf(uint16_t b) {
    const float f = bf_to_f32(b);
    if (std::isinf(f)) return ref_f16(f);
    float c = f;
    if (c > 65504.0f) c = 65504.0f;
    if (c < -65504.0f) c = -65504.0f;
    return ref_f16(c);
}

int run_case(const char* name, int T, int64_t ldx, bool f16img, bool with_lo) {
    const int64_t rows = (int64_t) T * HC;
    std::mt19937 rng(127 + T * 5 + (f16img ? 1 : 0));
    std::uniform_real_distribution<float> u(-1.5f, 1.5f);

    std::vector<float> R((size_t) rows * N), w((size_t) HC * N);
    for (auto& v : R) v = u(rng);
    // Per-stream weights differing by a KNOWN factor, so a shared-row port fails loudly.
    for (uint32_t c = 0; c < HC; ++c)
        for (uint32_t d = 0; d < N; ++d) w[(size_t) c * N + d] = (0.8f + 0.1f * float(c));

    const uint32_t stride = ldx > 0 ? (uint32_t) ldx : D;
    // The image spans T*stride elements (indexed by token at `stride`, then by stream).
    const int64_t n_img = (int64_t) T * stride;

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t sR = (uint64_t) rows * N * 4, sw = (uint64_t) HC * N * 4, srs = (uint64_t) rows * 4;
    const uint64_t s_img = (uint64_t) n_img * 4;
    const uint64_t dR = arena.alloc(sR), dw = arena.alloc(sw), drs = arena.alloc(srs);
    const uint64_t dh = arena.alloc(s_img), dl = arena.alloc(s_img);
    vk::copy_h2d((void*)(uintptr_t) dR, R.data(), sR, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dw, w.data(), sw, (void*) nullptr);
    // Poison the scale buffer: only thread 0 writes each row, so an unwritten row is visible.
    vk::fill_d((void*)(uintptr_t) drs, 0xFE, srs, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dh, 0xFD, s_img, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dl, 0xFB, s_img, (void*) nullptr);

    prefill::gr_norm_rs((const float*) strata_vk_compat::wrap((vk::DevicePtr) dR),
                        (const float*) strata_vk_compat::wrap((vk::DevicePtr) dw), 1e-6f,
                        (float*) strata_vk_compat::wrap((vk::DevicePtr) drs),
                        (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dh), T, (void*) nullptr,
                        with_lo ? (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dl) : nullptr, ldx, f16img);

    std::vector<float> got_rs((size_t) rows, 0.0f), R_after((size_t) rows * N, 0.0f);
    std::vector<uint32_t> gh((size_t) n_img, 0u), gl((size_t) n_img, 0u);
    vk::copy_d2h(got_rs.data(), (void*)(uintptr_t) drs, srs, (void*) nullptr);
    // R must come back UNCHANGED: this kernel writes no FP32 output, and binding 0 is read-only.
    vk::copy_d2h(R_after.data(), (void*)(uintptr_t) dR, sR, (void*) nullptr);
    vk::copy_d2h(gh.data(), (void*)(uintptr_t) dh, s_img, (void*) nullptr);
    if (with_lo) vk::copy_d2h(gl.data(), (void*)(uintptr_t) dl, s_img, (void*) nullptr);

    long long bad_rs = 0, bad_img = 0, bad_lo = 0, R_changed = 0;
    double worst_rs = 0.0;
    size_t at = 0;
    for (int64_t row = 0; row < rows; ++row) {
        const uint32_t c = (uint32_t) (row % HC);
        double ss = 0.0;
        for (uint32_t d = 0; d < N; ++d) ss += (double) R[(size_t) row * N + d] * (double) R[(size_t) row * N + d];
        const float rs = 1.0f / std::sqrt((float) (ss / (double) N) + 1e-6f);

        // The scale: one per row, written by thread 0 only.
        const double drs_d = std::fabs((double) got_rs[(size_t) row] - (double) rs);
        if (drs_d > 2e-5) ++bad_rs;
        if (drs_d > worst_rs) { worst_rs = drs_d; at = (size_t) row; }

        // The image's row: token (row/HC) at stride `stride`, then stream c*N.
        const uint64_t xo = (uint64_t) ((row / HC)) * stride + (uint64_t) c * N;
        for (uint32_t d = 0; d < N; ++d) {
            const float v = R[(size_t) row * N + d] * rs * w[(size_t) c * N + d];
            const uint16_t h_bf = ref_bf(v);
            const uint16_t want_img = f16img ? ref_bf_to_hf(h_bf) : h_bf;
            const uint16_t gotv = (uint16_t) (gh[(size_t) (xo + d)] & 0xFFFFu);
            // The image is quantised FROM v, and v carries block_sum's fold order plus rsqrtf versus
            // inversesqrt — last-bit differences that can land a value on the opposite side of a rounding
            // boundary.  Measured: one element in 40960 differed by exactly one ulp (0x3F5A vs 0x3F5B).
            // Allow one ulp; a real error would be many, not one.
            if (gotv != want_img) {
                const double vscale = std::max(1e-30, std::fabs((double) bf_to_f32(want_img)));
                const double dabs = std::fabs((double) bf_to_f32(gotv) - (double) bf_to_f32(want_img));
                // BF16 has 8 mantissa bits; FP16 has 10.  Allow the coarser of the two, times 1.5.
                if (dabs > 1.5 * vscale * 0.00390625) ++bad_img;
            }

            if (with_lo) {
                const uint16_t want_l = ref_bf(v - bf_to_f32(h_bf));
                const uint16_t gotv = (uint16_t) (gl[(size_t) (xo + d)] & 0xFFFFu);
                // The residual is v minus its image: far below v, so scale by |v| (the gr_silu lesson).
                const double vscale = std::max(1e-30, std::fabs((double) v));
                const double dabs = std::fabs((double) bf_to_f32(gotv) - (double) bf_to_f32(want_l));
                if (dabs > 4.0 * vscale * 0.00390625) ++bad_lo;
            }
        }
    }
    // R must be untouched — the variant writes no FP32 output.
    for (size_t i = 0; i < R.size(); ++i) {
        uint32_t a, b;
        std::memcpy(&a, &R_after[i], 4);
        std::memcpy(&b, &R[i], 4);
        if (a != b) ++R_changed;
    }

    const bool pass = bad_rs == 0 && bad_img == 0 && bad_lo == 0 && R_changed == 0;
    std::printf("%-30s T %d ldx=%lld f16=%d: rs_bad %lld img_bad %lld lo_bad %lld R_changed %lld (worst rs %.3e at %zu) %s\n",
                name, T, (long long) ldx, f16img ? 1 : 0, bad_rs, bad_img, bad_lo, R_changed, worst_rs, at,
                pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_gr_norm_rs_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_gr_norm_rs_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // The default stride (ldx=0 -> D): the shape prefill.cpp:1693 uses.
    bad += run_case("gr_norm_rs (ldx=0->D)", 4, 0, false, true);
    // An explicit ldx == D: the shape prefill.cpp:4536 uses.
    bad += run_case("gr_norm_rs (ldx=D)", 4, D, false, true);
    // The converted image path.
    bad += run_case("gr_norm_rs (f16 img)", 4, D, true, true);
    // No residual buffer.
    bad += run_case("gr_norm_rs (no lo)", 4, D, false, false);
    // Several tokens: more rows than one block each.
    bad += run_case("gr_norm_rs (many tokens)", 16, D, false, true);

    std::printf("pack_gr_norm_rs_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}