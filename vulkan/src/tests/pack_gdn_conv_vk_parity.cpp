// vulkan/src/tests/pack_gdn_conv_vk_parity.cpp — strata::prefill::gdn_conv on Vulkan.
//
// The contract is src/prefill/kernels.cu:324 gdn_conv_kernel (the conv) followed by :410 gdn_l2_kernel
// (the norm), which the launcher runs in sequence at :2473:
//     s = v0*w0 + v1*w1 + v2*w2 + x*w3;   h[t*C+c] = silu(s)      // 4-tap causal conv, then SiLU
//     ...then per (token, q/k head): x[i] *= rsqrtf(sum(x^2) + eps)
//
// THREE things make this test harder than the elementwise kernels, and each is a way a plausible port
// goes wrong while still producing plausible numbers:
//
//   1. THE CONV IS STATEFUL.  `hist[c*3..]` is BOTH input and output: the kernel reads the previous
//      call's last three taps and writes back its own.  A port that ignored the write-back would be
//      right for one prompt and wrong for the next — invisible to a single-call test.  So this runs the
//      conv TWICE on purpose and checks the second call continues from the first's tail, which is the
//      only way the state path is exercised at all.
//   2. ONLY THE q/k HEADS ARE NORMALISED.  CUDA's grid is dim3(2*HK, T) — the first 32 blocks' worth of
//      heads.  A port that normalised every head would leave the v heads changed while everything else
//      looked fine, so the reference here normalises only the first 2*16 heads and checks the rest are
//      untouched by the norm.
//   3. THE REDUCTION ORDER.  warp_sum's xor tree (16,8,4,2,1) THEN part[0]+part[1]+part[2]+part[3] —
//      a different fold than a naive loop over 128 channels.  The band absorbs it; what matters is that
//      the test would catch a norm applied to the wrong axis entirely.
//
// C = 10240 and S = 128 are Flash-Next's constants (kernels.cu:23); Qwen4 uses different ones, so this
// kernel does not fit that model's width.  Ported verbatim — see the .comp header.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata;

namespace {

constexpr uint32_t C = 10240;   // CUDA's constant (kernels.cu:23)
constexpr uint32_t S = 128;     // channels per head
constexpr uint32_t HK = 16;     // key heads; the norm covers 2*HK = 32 of them

// The reference: conv then SiLU, over T tokens starting from `hist`.
void ref_conv(const std::vector<float>& hist_in, const std::vector<float>& qkv,
              const std::vector<float>& w, int T, std::vector<float>& h_out, std::vector<float>& hist_out) {
    for (uint32_t c = 0; c < C; ++c) {
        float v0 = hist_in[(size_t) c * 3 + 0], v1 = hist_in[(size_t) c * 3 + 1], v2 = hist_in[(size_t) c * 3 + 2];
        const float w0 = w[(size_t) c * 4 + 0], w1 = w[(size_t) c * 4 + 1];
        const float w2 = w[(size_t) c * 4 + 2], w3 = w[(size_t) c * 4 + 3];
        for (int t = 0; t < T; ++t) {
            const float x = qkv[(size_t) t * C + c];
            const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
            h_out[(size_t) t * C + c] = s / (1.0f + std::exp((double) -s));
            v0 = v1; v1 = v2; v2 = x;
        }
        hist_out[(size_t) c * 3 + 0] = v0;
        hist_out[(size_t) c * 3 + 1] = v1;
        hist_out[(size_t) c * 3 + 2] = v2;
    }
}

// The reference norm: rescale each of the first 2*HK heads' S channels by rsqrt(sum sq + eps).
void ref_norm(std::vector<float>& h, int T, float eps) {
    for (int t = 0; t < T; ++t)
        for (uint32_t head = 0; head < 2 * HK; ++head) {
            const size_t base = (size_t) t * C + (size_t) head * S;
            double ss = 0.0;
            for (uint32_t i = 0; i < S; ++i) ss += (double) h[base + i] * (double) h[base + i];
            const float r = 1.0f / std::sqrt((float) ss + eps);
            for (uint32_t i = 0; i < S; ++i) h[base + i] *= r;
        }
}

int run_case(const char* name, int T, float eps, bool second_call) {
    std::mt19937 rng(53 + T);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    std::vector<float> hist((size_t) C * 3), qkv((size_t) T * C), w((size_t) C * 4);
    for (auto& v : hist) v = u(rng);
    for (auto& v : qkv) v = u(rng);
    for (auto& v : w) v = 0.5f * u(rng);

    // The reference, run once (or twice, to exercise the state path).
    std::vector<float> h_ref((size_t) T * C);
    // The reference's conv state must start from the SAME history the device was loaded with.  It was
    // zero-initialised here while the device got `hist`'s random values, so the two disagreed on every
    // tap — which is why `h` mismatched everywhere while the WRITTEN-BACK history happened to match:
    // after T tokens both sides hold only the last three INPUTS, which do not depend on the starting
    // state.  That asymmetry is what made this look like a kernel bug when it was a test bug.
    std::vector<float> hist_ref = hist;
    // Both calls' inputs, captured UP FRONT.  The reference loop used to refill `qkv_cur` in place at
    // call==1, and it runs BEFORE the device loop — so by the time the device ran its call 0, qkv_cur
    // already held call-1 data and the device never saw the original prompt.  That is what made the
    // state case fail while the single-call cases passed: with one call there is no refill to observe.
    std::vector<std::vector<float>> inputs;
    inputs.push_back(qkv);                       // call 0's input
    {
        std::vector<float> second((size_t) T * C);
        for (auto& v : second) v = u(rng);       // call 1's input: fresh tokens
        inputs.push_back(second);
    }

    for (int call = 0; call < (second_call ? 2 : 1); ++call) {
        std::vector<float> h_tmp((size_t) T * C);
        ref_conv(hist_ref, inputs[(size_t) call], w, T, h_tmp, hist_ref);
        ref_norm(h_tmp, T, eps);
        h_ref = h_tmp;
    }

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t s_hist = (uint64_t) C * 3 * 4, s_qkv = (uint64_t) T * C * 4, s_w = (uint64_t) C * 4 * 4;
    const uint64_t dhist = arena.alloc(s_hist), dqkv = arena.alloc(s_qkv), dw = arena.alloc(s_w);
    const uint64_t dh = arena.alloc(s_qkv);
    vk::copy_h2d((void*)(uintptr_t) dhist, hist.data(), s_hist, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dqkv, inputs[0].data(), s_qkv, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dw, w.data(), s_w, (void*) nullptr);

    // One call per invocation; a second call reuses the SAME history buffer, which is how CUDA's works.
    for (int call = 0; call < (second_call ? 2 : 1); ++call) {
        vk::copy_h2d((void*)(uintptr_t) dqkv, inputs[(size_t) call].data(), s_qkv, (void*) nullptr);
        if (call == 1) {
            vk::copy_h2d((void*)(uintptr_t) dqkv, inputs[(size_t) call].data(), s_qkv, (void*) nullptr);
            // copy_h2d flushes (vk_runtime.cpp:909), so this also forces the FIRST call's launches to
            // complete before the second reads the history it wrote.  Without it the two calls' deferred
            // dispatches could interleave: the second conv reading `hist` while the first norm is still
            // rescaling `h`.  Whether that is the cause is what this experiment tests.
        }
        prefill::gdn_conv((float*) strata_vk_compat::wrap((vk::DevicePtr) dhist),
                          (const float*) strata_vk_compat::wrap((vk::DevicePtr) dqkv),
                          (const float*) strata_vk_compat::wrap((vk::DevicePtr) dw),
                          (float*) strata_vk_compat::wrap((vk::DevicePtr) dh), T, eps, (void*) nullptr);
    }

    std::vector<float> got_h((size_t) T * C, 0.0f), got_hist((size_t) C * 3, 0.0f);
    vk::copy_d2h(got_h.data(), (void*)(uintptr_t) dh, s_qkv, (void*) nullptr);
    vk::copy_d2h(got_hist.data(), (void*)(uintptr_t) dhist, s_hist, (void*) nullptr);

    // Compare against the reference for the FINAL call.
    double worst_h = 0.0, worst_hist = 0.0;
    size_t at = 0;
    bool hist_bad = false;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        const double d = std::fabs((double) got_h[i] - (double) h_ref[i]);
        if (d > worst_h) { worst_h = d; at = i; }
    }
    for (size_t i = 0; i < hist_ref.size(); ++i) {
        const double d = std::fabs((double) got_hist[i] - (double) hist_ref[i]);
        if (d > worst_hist) worst_hist = d;
    }
    // Absolute bands: the conv's outputs are O(1) and the norm rescales to unit RMS, so a relative band
    // on a near-zero element would dominate (the lesson from moe_combine and rope).
    const bool pass = worst_h < 2e-4 && worst_hist < 2e-5;
    if (worst_hist > 2e-5) hist_bad = true;
    std::printf("%-30s T %d calls %d: h worst abs %.3e, hist worst abs %.3e%s at %zu %s\n", name, T,
                second_call ? 2 : 1, worst_h, worst_hist, hist_bad ? " HIST-BAD" : "", at,
                pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_gdn_conv_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_gdn_conv_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // A single call: the conv from a non-zero history, then the norm.
    bad += run_case("gdn_conv (single call)", 8, 1e-6f, false);
    // TWO calls on the same history buffer: the only case that exercises the state write-back.  A port
    // that ignored it would pass the single-call case and fail here.
    bad += run_case("gdn_conv (state carried)", 8, 1e-6f, true);
    // T <= CONV_TILE is the serial arm's range; a longer prompt still takes it here (the tiled arm is
    // not ported), so this checks the walk handles more tokens.
    bad += run_case("gdn_conv (longer T)", 64, 1e-5f, false);

    std::printf("pack_gdn_conv_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}