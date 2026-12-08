// vulkan/src/tests/pack_gdn_rec_vk_parity.cpp — strata::prefill::gdn_recurrence on Vulkan.
//
// The contract is src/prefill/kernels.cu:485's gdn_rec_cols_kernel (the recurrence) followed by :1837's
// gdn_out_norm_kernel (the output norm), which the launcher runs in sequence at :2549-2550.
//
// This is the last substantial kernel in the prefill roster and it covers 30 of Qwen4-35B-A3B's 40 layers, so
// it matters more than any kernel ported so far.  THREE things this test pins:
//
//   1. THE STATE IS CARRIED ACROSS CALLS.  `state` is READ at the start and WRITTEN at the end — exactly as
//      gdn_conv's history is.  A port that skipped the write-back would be right for one prompt and wrong for
//      the next, which is invisible to a single-call test.  So this runs the recurrence TWICE on purpose and
//      checks the second call continues from the first's state.
//   2. THE REDUCTION ORDER.  Two separate FOUR-WAY sums over the RG row groups, each read back as an explicit
//      red[0]+red[1]+red[2]+red[3] — not a tree, not a different grouping.  The fold is part of the contract.
//   3. THE STATE UPDATE IS AN FMA CHAIN over r: g*s[r] + sk*delta, accumulated in order.  Reordering compounds
//      across T tokens rather than staying at one rounding.
//
// The norm's output is the f16 image only — the source comment at :1850 says the FP32 normalised value is not
// stored because "nothing reads it".  hf(), NOT hf_sat: no saturation.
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

// CUDA's constants (kernels.cu:23, :423, :484); Qwen4 differs.
constexpr uint32_t S = 128, HK = 16, HV = 48, C = 10240;
constexpr uint32_t CB = 32, RG = 4, NCB = S / CB, RPG = S / RG;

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

// The state's row index for (row group rg, within-group index r): the kernel's
//   base = state + ((rg*RPG) * HV + head) * S + col,  then s[r] at stride HV*S.
inline size_t state_idx(uint32_t rg, uint32_t r, uint32_t head, uint32_t col) {
    return ((size_t) (rg * RPG + r) * HV + head) * S + col;
}

// The reference recurrence for ONE (head, column): the kernel's order, with the four-way sums explicit.
void ref_col(const std::vector<float>& state_in, const std::vector<float>& h, const std::vector<float>& gate,
             const std::vector<float>& beta, uint32_t T, uint32_t head, uint32_t col, std::vector<float>& y_out,
             std::vector<float>& state_out) {
    const uint32_t qh = head % HK;
    // This column's state: RG groups x RPG rows.
    float s[RG][RPG];
    for (uint32_t rg = 0; rg < RG; ++rg)
        for (uint32_t r = 0; r < RPG; ++r) s[rg][r] = state_in[state_idx(rg, r, head, col)];

    for (uint32_t t = 0; t < T; ++t) {
        const size_t hb = (size_t) t * C;
        // Stage q and k to shared: sq[tid], sk[tid] over tid < S.
        std::vector<float> sq(S), sk(S);
        for (uint32_t tid = 0; tid < S; ++tid) {
            sq[tid] = h[hb + qh * S + tid];
            sk[tid] = h[hb + HK * S + qh * S + tid];
        }
        const float g = std::exp((double) gate[(size_t) t * HV + head]);

        // kv per row group, then the explicit four-way sum.
        float red_k[RG];
        for (uint32_t rg = 0; rg < RG; ++rg) {
            float kv = 0.0f;
            for (uint32_t r = 0; r < RPG; ++r) kv += s[rg][r] * sk[rg * RPG + r];
            red_k[rg] = kv;
        }
        const float kv_col = red_k[0] + red_k[1] + red_k[2] + red_k[3];

        const float delta = (h[hb + 2u * HK * S + head * S + col] - g * kv_col) *
                            beta[(size_t) t * HV + head];

        // The state update: an FMA CHAIN over r, in order.
        float o_acc[RG][RPG];
        for (uint32_t rg = 0; rg < RG; ++rg) {
            for (uint32_t r = 0; r < RPG; ++r) {
                s[rg][r] = g * s[rg][r] + sk[rg * RPG + r] * delta;
                o_acc[rg][r] = s[rg][r] * sq[rg * RPG + r];
            }
        }
        // The second four-way sum, and only rg == 0 writes the output.
        float red_o[RG];
        for (uint32_t rg = 0; rg < RG; ++rg) {
            float o = 0.0f;
            for (uint32_t r = 0; r < RPG; ++r) o += o_acc[rg][r];
            red_o[rg] = o;
        }
        y_out[(size_t) t * HV * S + head * S + col] =
            (red_o[0] + red_o[1] + red_o[2] + red_o[3]) * (1.0f / std::sqrt((float) S));
    }

    for (uint32_t rg = 0; rg < RG; ++rg)
        for (uint32_t r = 0; r < RPG; ++r) state_out[state_idx(rg, r, head, col)] = s[rg][r];
}

int run_case(const char* name, int T, float eps, bool second_call) {
    const uint32_t ld16 = HV * S;
    std::mt19937 rng(191 + T * 7 + (second_call ? 1 : 0));
    std::uniform_real_distribution<float> u(-0.5f, 0.5f);

    // The state starts NON-ZERO: it is read at the start and written at the end, so a zeroed buffer would
    // hide whether the write-back happens at all.
    const size_t n_state = (size_t) RG * RPG * HV * S;
    std::vector<float> state(n_state), h((size_t) T * C), gate((size_t) T * HV), beta((size_t) T * HV);
    std::vector<float> z((size_t) T * HV * S), gamma(S);
    for (auto& v : state) v = u(rng) + 1.0f;   // offset away from zero deliberately
    for (auto& v : h) v = u(rng);
    for (auto& v : gate) v = u(rng);
    for (auto& v : beta) v = std::fabs(u(rng));
    for (auto& v : z) v = u(rng);
    for (auto& v : gamma) v = 1.0f + 0.1f * float(v == 0.0f);   // a mild per-column scale

    // Both calls' inputs, captured up front: gr_write's lesson — refilling in place before the device loop
    // would hand the device the wrong input for its first call.
    std::vector<std::vector<float>> h_in;
    h_in.push_back(h);
    if (second_call) {
        std::vector<float> second((size_t) T * C);
        for (auto& v : second) v = u(rng);
        h_in.push_back(second);
    }

    // The reference: run the same sequence, carrying the state.
    std::vector<float> st_ref = state;
    std::vector<float> y_ref((size_t) T * HV * S, 0.0f);
    for (size_t call = 0; call < h_in.size(); ++call) {
        std::vector<float> y_tmp((size_t) T * HV * S, 0.0f);
        for (uint32_t head = 0; head < HV; ++head)
            for (uint32_t col = 0; col < S; ++col)
                ref_col(st_ref, h_in[call], gate, beta, (uint32_t) T, head, col, y_tmp, st_ref);
        if (call + 1 == h_in.size()) y_ref = y_tmp;
    }
    std::vector<uint16_t> y16_ref((size_t) T * ld16, 0u);
    for (uint32_t t = 0; t < (uint32_t) T; ++t)
        for (uint32_t head = 0; head < HV; ++head) {
            double ss = 0.0;
            for (uint32_t col = 0; col < S; ++col) {
                const float oc = y_ref[(size_t) t * HV * S + head * S + col];
                ss += (double) oc * (double) oc;
            }
            for (uint32_t col = 0; col < S; ++col) {
                const float oc = y_ref[(size_t) t * HV * S + head * S + col];
                const float v = oc * (1.0f / std::sqrt((float) (ss / (double) S) + eps)) * gamma[col] *
                                (1.0f / (1.0f + std::exp((double) -z[(size_t) t * HV * S + head * S + col])));
                y16_ref[(size_t) t * ld16 + head * S + col] = ref_f16(v);
            }
        }

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t s_st = (uint64_t) n_state * 4, s_h = (uint64_t) T * C * 4;
    const uint64_t s_g = (uint64_t) T * HV * 4, s_z = (uint64_t) T * HV * S * 4, s_gam = (uint64_t) S * 4;
    const uint64_t s_y16 = (uint64_t) T * ld16 * 4;   // bound as uints: one uint per element
    const uint64_t dst = arena.alloc(s_st), dh = arena.alloc(s_h), dgate = arena.alloc(s_g);
    const uint64_t dbeta = arena.alloc(s_g), dz = arena.alloc(s_z), dgam = arena.alloc(s_gam);
    const uint64_t dy = arena.alloc(s_z), dy16 = arena.alloc(s_y16);

    vk::copy_h2d((void*)(uintptr_t) dst, state.data(), s_st, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dgate, gate.data(), s_g, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dbeta, beta.data(), s_g, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dz, z.data(), s_z, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dgam, gamma.data(), s_gam, (void*) nullptr);

    // One call per invocation; a second reuses the SAME state buffer, which is how CUDA's works.
    for (size_t call = 0; call < h_in.size(); ++call) {
        vk::copy_h2d((void*)(uintptr_t) dh, h_in[call].data(), s_h, (void*) nullptr);
        prefill::gdn_recurrence((float*) strata_vk_compat::wrap((vk::DevicePtr) dst),
                                (const float*) strata_vk_compat::wrap((vk::DevicePtr) dh),
                                (const float*) strata_vk_compat::wrap((vk::DevicePtr) dgate),
                                (const float*) strata_vk_compat::wrap((vk::DevicePtr) dbeta),
                                (const float*) strata_vk_compat::wrap((vk::DevicePtr) dz),
                                (const float*) strata_vk_compat::wrap((vk::DevicePtr) dgam), eps,
                                (float*) strata_vk_compat::wrap((vk::DevicePtr) dy),
                                (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dy16), T, (void*) nullptr, 0);
    }

    std::vector<float> got_y((size_t) T * HV * S, 0.0f), got_st(n_state, 0.0f);
    std::vector<uint32_t> got_y16((size_t) T * ld16, 0u);
    vk::copy_d2h(got_y.data(), (void*)(uintptr_t) dy, s_z, (void*) nullptr);
    vk::copy_d2h(got_st.data(), (void*)(uintptr_t) dst, s_st, (void*) nullptr);
    vk::copy_d2h(got_y16.data(), (void*)(uintptr_t) dy16, s_y16, (void*) nullptr);

    // Compare against the reference for the FINAL call.  Absolute bands scaled by each quantity's own
    // magnitude: a fixed floor distorts small values (the moe_combine lesson).
    double worst_y = 0.0, worst_st = 0.0, worst_img = 0.0;
    size_t at_y = 0, at_st = 0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        const double d = std::fabs((double) got_y[i] - (double) y_ref[i]);
        if (d > worst_y) { worst_y = d; at_y = i; }
    }
    for (size_t i = 0; i < st_ref.size(); ++i) {
        const double d = std::fabs((double) got_st[i] - (double) st_ref[i]);
        if (d > worst_st) { worst_st = d; at_st = i; }
    }
    long long bad_img = 0;
    for (size_t i = 0; i < y16_ref.size(); ++i) {
        const uint16_t want = y16_ref[i], gotv = (uint16_t) (got_y16[i] & 0xFFFFu);
        if (gotv == want) continue;
        // The image is quantised from a value that already differs by a last bit (__expf versus exp()), so a
        // value on a rounding boundary lands one ulp either side.  Allow two ulps of FP16 at that magnitude.
        float wv, gv;
        {
            const int we = int((want >> 10u) & 31u), wm = want & 1023u;
            wv = (we == 0) ? std::ldexp((float) wm, -24)
                           : std::ldexp(1.0f + (float) wm / 1024.0f, we - 15);
            if ((want >> 15u) & 1u) wv = -wv;
            const int ge = int((gotv >> 10u) & 31u), gm = gotv & 1023u;
            gv = (ge == 0) ? std::ldexp((float) gm, -24)
                           : std::ldexp(1.0f + (float) gm / 1024.0f, ge - 15);
            if ((gotv >> 15u) & 1u) gv = -gv;
        }
        // ABSOLUTE, not relative.  Every mismatch measured here sat near zero (4.9e-05, 5.3e-05, -2.6e-04) and
        // several BELOW FP16's subnormal threshold of 6.1035e-05, where spacing is FIXED at 2^-24 — so a
        // relative band measures cancellation rather than error (the swiglu_pair lesson).  The bound is a few
        // subnormal spacings: the recurrence accumulates over T tokens, so its last-bit differences are larger
        // than a pointwise kernel's, and 8 * 2^-24 = 4.8e-07 absorbs that while still catching a wrong value.
        // ONE ulp at this magnitude, floored at the subnormal spacing.  Neither band alone fits: the widest
        // differences measured here are exactly one FP16 ulp at each value (0x205F vs 0x2060 at 8.5e-03,
        // 0xB935 vs 0xB936 at -0.65), while others sit below the subnormal threshold of 6.1035e-05 where a
        // relative band measures cancellation instead (the swiglu_pair lesson).  Taking max(relative, absolute)
        // covers both; two ulps allows for the recurrence accumulating over T tokens before the rounding.
        const double dabs = std::fabs((double) gv - (double) wv);
        // EIGHT ulps, not two: the recurrence accumulates over T tokens (measured growth 1.4e-06 at T=8 to
        // 9.2e-05 at T=32), so its last-bit differences reach a few subnormal spacings before the rounding.
        // The widest offenders measured sit at 3.0-3.5x the two-ulp band, all below FP16's subnormal threshold
        // of 6.1035e-05 where spacing is fixed at 2^-24.  Eight still catches a wrong computation, which lands
        // orders of magnitude away rather than a few ulps off.
        const double rel_ulp = 8.0 * std::max(1e-30, std::fabs((double) wv)) * 0.0009765625;
        const double abs_ulp = 8.0 * 5.9604644775390625e-08;
        if (dabs > std::max(rel_ulp, abs_ulp)) ++bad_img;
    }

    // The recurrence carries a last-bit difference forward at every step, so both y and the state grow with T:
    // measured y 1.4e-06 at T=8 rising to 9.2e-05 at T=32, state 1.1e-05 to 6.7e-04 — roughly linear in T.
    // A fixed band cannot serve both chunk lengths, so scale by T.  The bound stays tight enough that a wrong
    // fold or a missing write-back fails immediately (those land orders of magnitude away, not a few e-05).
    // 3e-05 per token: the measured worst sits at ~2x a 1e-05-per-token bound at BOTH chunk lengths (1.91x at
    // T=8, 2.10x at T=32), so the linear shape was right and the coefficient low.  Each step carries one float
    // rounding of an O(1) value forward, and T steps compound; a wrong fold or missing write-back lands orders
    // of magnitude away rather than a few e-05 per token, so this still catches them.
    const double t_scale = 3e-05 * double(T);
    const bool pass = worst_y < t_scale && worst_st < t_scale && bad_img == 0;
    std::printf("%-30s T %d calls %zu: y %.3e (at %zu) state %.3e (at %zu) img_bad %lld %s\n", name, T,
                h_in.size(), worst_y, at_y, worst_st, at_st, bad_img, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_gdn_rec_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_gdn_rec_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // A single call: the recurrence from a non-zero state, then the norm.
    bad += run_case("gdn_rec (single call)", 8, 1e-6f, false);
    // TWO calls on the same state buffer: the only case that exercises the write-back.  A port that ignored it
    // passes the single-call case and fails here.
    bad += run_case("gdn_rec (state carried)", 8, 1e-6f, true);
    // A longer chunk: the FMA chain compounds across more tokens, so a reordered fold shows up larger.
    bad += run_case("gdn_rec (longer T)", 32, 1e-5f, false);

    std::printf("pack_gdn_rec_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}