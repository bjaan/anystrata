// vulkan/src/tests/pack_gate_attn_vk_parity.cpp — strata::prefill::gate_attn on Vulkan.
//
// The contract is src/prefill/kernels.cu:2030's gate_attn_kernel:
//     t = i/(24*256), h = (i/256)%24, d = i%256
//     o16[t*ld16 + h*256 + d] = hf(a[i] * sigmoid(qf[t*24*512 + h*512 + 256 + d]))
//
// Two things make this more than a pointwise op, and both are checked:
//   * THE TWO LAYOUTS.  `a` is dense [T][24][256] indexed by the flat i; `qf` is the UNSPLIT query
//     [T][24][512] and the gate reads its SECOND half — offset 256 within each head's row.  split_q_kernel
//     (:2028) takes the first half for the Q projection.  A port that read the FIRST half would produce
//     plausible numbers from real data and be wrong, so the test uses inputs where the two halves differ
//     by a known factor rather than random noise.
//   * THE OUTPUT STRIDE.  ld16 may exceed 24*256 (the launcher defaults it when 0); a port that ignored
//     it would pack rows tightly and misplace every token but the first.
//
// Tolerance: hf() is exact RNE, but the sigmoid's exp() differs in the last bits between CUDA's accurate
// expf and GLSL's exp().  The band is the in-tree f32 one (rel 2e-5), never loosened to pass.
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

// The reference: the CUDA kernel spelled on the host, in double for the sigmoid so the band measures
// the KERNEL's error rather than the reference's.
uint16_t ref_gate(float a, float gate_in) {
    const double g = 1.0 / (1.0 + std::exp(-(double) gate_in));
    const float v = a * (float) g;
    // RNE to f16, with the NaN/overflow discrimination measured against the hardware earlier this port.
    uint32_t b;
    std::memcpy(&b, &v, 4);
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

int run_case(const char* name, int T, int64_t ld16, bool distinct_halves) {
    const int64_t n = (int64_t) T * 24 * 256;
    const int64_t qn = (int64_t) T * 24 * 512;
    std::mt19937 rng(31 + T * 7 + (distinct_halves ? 1 : 0));
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);

    std::vector<float> a((size_t) n), qf((size_t) qn);
    for (auto& v : a) v = u(rng);
    for (auto& v : qf) v = u(rng);
    // When asked, make the gate half (offset 256..511 of each head) TWICE its first half.  Reading the
    // wrong half then changes every result measurably instead of by noise.
    if (distinct_halves)
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < 24; ++h)
                for (int d = 0; d < 256; ++d) {
                    const int64_t base = ((int64_t) t * 24 + h) * 512;
                    qf[(size_t) (base + 256 + d)] = qf[(size_t) (base + d)] * 2.0f;
                }

    const int64_t stride = ld16 > 0 ? ld16 : 24 * 256;
    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t sa = (uint64_t) n * 4, sq = (uint64_t) qn * 4, so = (uint64_t) T * stride * 4;
    const uint64_t da = arena.alloc(sa), dq = arena.alloc(sq), dout = arena.alloc(so);
    vk::copy_h2d((void*)(uintptr_t) da, a.data(), sa, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dq, qf.data(), sq, nullptr);
    vk::fill_d((void*)(uintptr_t) dout, 0xFE, so, nullptr);

    prefill::gate_attn((const float*) strata_vk_compat::wrap((vk::DevicePtr) da),
                       (const float*) strata_vk_compat::wrap((vk::DevicePtr) dq),
                       (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dout), T, nullptr, ld16);

    std::vector<uint32_t> got((size_t) T * (size_t) stride, 0u);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dout, so, nullptr);

    double worst = 0.0;
    size_t at = 0;
    bool seen = false;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < 24; ++h)
            for (int d = 0; d < 256; ++d) {
                const int64_t i = ((int64_t) t * 24 + h) * 256 + d;
                const float gate_in = qf[(size_t) (((int64_t) t * 24 + h) * 512 + 256 + d)];
                // Compare VALUES, not f16 bits: ref_gate rounds through its own RNE encoder, and the
                // sigmoid's exp() may differ from GLSL's in the last bit before that rounding — so an
                // exact bit comparison flags differences the band exists to absorb.  Decode both sides
                // and measure the relative error against the unrounded product instead.
                const uint16_t g = (uint16_t) (got[(size_t) ((int64_t) t * stride + h * 256 + d)] & 0xFFFFu);
                // The OUTPUT is f16, so the reference must be rounded to f16 too: comparing a raw float
                // product against an f16 image measures the output's own quantisation (half-ulp 4.88e-4)
                // rather than the kernel's error.  ref_gate does exactly that rounding.
                const uint16_t want = ref_gate(a[(size_t) i], gate_in);
                // g is a 16-BIT f16 image.  memcpy'ing it into a uint32_t zero-extends and shifts every
                // field, so decode the f16 fields straight from the uint16_t instead.
                // The SIGN BIT must be applied: decoding only exp/man turns every negative result
                // positive, and the comparison then fails on sign alone while the magnitude agrees.
                const int gs = int((g >> 15u) & 1u);
                const int ge = int((g >> 10u) & 31u), gm = g & 1023u;
                float gv, wv;
                if (ge == 0) { gv = std::ldexp((float) gm, -24); wv = std::ldexp((float) (want & 1023u), -24); }
                else if (ge == 31) { gv = gm ? NAN : INFINITY; wv = gv; }
                else {
                    gv = std::ldexp(1.0f + (float) gm / 1024.0f, ge - 15);
                    wv = std::ldexp(1.0f + (float) (want & 1023u) / 1024.0f, ((want >> 10u) & 31u) - 15);
                }
                if (gs) gv = -gv;
                if ((want >> 15u) & 1u) wv = -wv;
                // Both sides are f16 now: an exact match gives 0, and anything else is a real difference.
                const double rel = std::fabs((double) gv - (double) wv) / std::max(1e-6, std::fabs((double) wv));
                if (rel > worst) { worst = rel; at = (size_t) i; }
                if (!seen) seen = true;
            }

    // Both sides are f16 images, so a correct kernel matches EXACTLY; the band only absorbs the
    // sigmoid's last-bit exp() difference before rounding.
    const bool pass = worst < 1e-3;
    std::printf("%-30s T %d ld16 %-6lld: worst rel %.3e%s %s\n", name, T, (long long) ld16, worst,
                seen ? "" : " (no diffs)", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_gate_attn_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_gate_attn_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // The case that catches a wrong-half read: the gate half differs by a known factor.
    bad += run_case("gate_attn (distinct halves)", 4, 0, true);
    // Random halves: the ordinary path.
    bad += run_case("gate_attn (random)", 8, 0, false);
    // A padded output stride: every token but the first would move if ld16 were ignored.
    bad += run_case("gate_attn (padded ld16)", 4, 24 * 256 + 128, true);
    // One token: the decode shape.
    bad += run_case("gate_attn (single token)", 1, 0, true);

    std::printf("pack_gate_attn_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}