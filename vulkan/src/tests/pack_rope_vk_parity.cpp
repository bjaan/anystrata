// vulkan/src/tests/pack_rope_vk_parity.cpp — strata::prefill::rope on Vulkan.
//
// The contract is src/prefill/kernels.cu:2004's rope_kernel: one block per (token, head) row, 32
// threads (a warp), one thread per frequency pair; the rotation is IN PLACE,
//     p[pair] = a*c - b*s;  p[pair+32] = a*s + b*c
// with (a,b) read before either write lands.
//
// THREE things make this test different from the elementwise kernels:
//   1. THE GRID IS T*heads, NOT AN ELEMENT COUNT.  A port that sized the grid by elements would rotate
//      the wrong rows; a case with heads=1 could not tell, so heads > 1 is covered here.
//   2. TWO SOURCES OF (cos,sin).  The table path wins when a table is registered AND the position lies
//      within its extent; otherwise the analytic path runs.  No table is registered in these cases, so
//      every case exercises the analytic path — which is the one the engine uses by default.
//   3. THE ANALYTIC PATH IS PINNED GGML ARITHMETIC (rope_scaling.hpp:148).  The yarn ramp and mscale's
//      log term apply ONLY when ext_factor != 0 — getting that conditional wrong would change every
//      corrected position while leaving uncorrected ones right, so both branches are covered.
//
// Band: the rotation is pure float arithmetic with no accumulation order, but cos/sin differ in the
// last bits between CUDA's cosf/sinf and GLSL's cos()/sin().  The in-tree f32 band applies (2e-5).
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace strata;

namespace {

// The reference rotation, spelled independently of the .comp: the analytic angle as ggml pins it.
void ref_angle(float theta_extrap, float freq_scale, float corr_low, float corr_high, float ext_factor,
               float mscale_in, int pair, float& c, float& s) {
    // rope_yarn_ramp (rope_scaling.hpp:135): 1 - clamp(y,0,1), y = (pair-low)/max(0.001, high-low).
    const float denom = (corr_high - corr_low > 0.001f) ? (corr_high - corr_low) : 0.001f;
    const float y = ((float) pair - corr_low) / denom;
    const float clamped = y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y);
    const float ramp = 1.0f - clamped;

    float theta = freq_scale * theta_extrap;
    float mscale = mscale_in;
    if (ext_factor != 0.0f) {
        const float mix = ramp * ext_factor;
        theta = theta * (1.0f - mix) + theta_extrap * mix;
        mscale *= 1.0f + 0.1f * std::log(1.0f / freq_scale);   // ONLY on the correcting branch
    }
    c = std::cos(theta) * mscale;
    s = std::sin(theta) * mscale;
}

int run_case(const char* name, int T, int heads, int dim, int ld, int pos0, float theta_scale,
             const strata::kernels::RopeScaling& scaling) {
    std::mt19937 rng(11 + T * 3 + heads);
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);

    std::vector<float> x((size_t) T * (size_t) ld);
    for (auto& v : x) v = u(rng);

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t sx = (uint64_t) x.size() * 4;
    const uint64_t dx = arena.alloc(sx);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), sx, (void*) nullptr);

    prefill::rope((float*) strata_vk_compat::wrap((vk::DevicePtr) dx), T, heads, dim, ld, pos0, scaling,
                  (void*) nullptr);

    std::vector<float> got((size_t) T * (size_t) ld, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dx, sx, (void*) nullptr);

    const strata::kernels::RopeKernelArgs k = scaling.kernel_args(dim);
    // Measure against the ROW's own scale, not a fixed floor: max(1e-3,|want|) turns a small element's
    // last-bit difference into a large-looking relative error (moe_combine hit exactly this — an
    // absolute difference of 4.65e-09 reported as 8.2e-05).  The rotation mixes two inputs through
    // cos/sin bounded by 1, so the row's largest magnitude is the right denominator.
    double row_scale = 0.0;
    for (size_t i = 0; i < x.size(); ++i) row_scale = std::max(row_scale, (double) std::fabs(x[i]));
    double worst = 0.0;
    size_t at = 0;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < heads; ++h) {
            const int64_t base = (int64_t) t * ld + (int64_t) h * dim;
            for (int pair = 0; pair < dim / 2; ++pair) {
                // No table is registered in these cases, so the analytic path always runs.
                const float theta_extrap = (float) (pos0 + t) * std::pow(theta_scale, (float) pair);
                float c, s;
                ref_angle(theta_extrap, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
                          pair, c, s);
                const float a = x[(size_t) (base + pair)];
                const float b = x[(size_t) (base + pair + dim / 2)];
                const std::pair<int64_t, float> checks[2] = {
                    {base + pair, a * c - b * s}, {base + pair + dim / 2, a * s + b * c}};
                for (const auto& pr : checks) {
                    const double rel = std::fabs((double) got[(size_t) pr.first] - (double) pr.second) /
                                       std::max(row_scale, 1e-6);
                    if (rel > worst) { worst = rel; at = (size_t) pr.first; }
                }
            }
        }

    const bool pass = worst < 2e-5;
    std::printf("%-30s T %d heads %d dim %d: worst rel %.3e at %zu %s\n", name, T, heads, dim, worst, at,
                pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_rope_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_rope_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // theta_scale = freq_base^(-2/64), exactly as the launcher computes it.
    const float ts = std::pow(10000.0f, -2.0f / 64.0f);

    // `none`: the identity constants — no scaling, no yarn correction.
    {
        strata::kernels::RopeScaling sc;
        sc.type = strata::kernels::RopeScalingType::None;
        sc.freq_base = 10000.0;
        bad += run_case("rope (none)", 4, 8, 64, 8 * 64, 0, ts, sc);
    }
    // Linear scaling: freq_scale != 1 exercises the first multiplication.
    {
        strata::kernels::RopeScaling sc;
        sc.type = strata::kernels::RopeScalingType::Linear;
        sc.freq_base = 10000.0;
        sc.factor = 2.0f;
        bad += run_case("rope (linear)", 4, 8, 64, 8 * 64, 0, ts, sc);
    }
    // Yarn: ext_factor != 0 turns on the ramp AND mscale's log term — the branch that must not be
    // applied when ext_factor is zero.
    {
        strata::kernels::RopeScaling sc;
        sc.type = strata::kernels::RopeScalingType::YaRN;
        sc.freq_base = 10000.0;
        sc.factor = 4.0f;
        sc.ext_factor = 1.0f;
        bad += run_case("rope (yarn)", 4, 8, 64, 8 * 64, 0, ts, sc);
    }
    // A non-zero starting position: the rotation depends on pos0 + t.
    {
        strata::kernels::RopeScaling sc;
        sc.type = strata::kernels::RopeScalingType::None;
        sc.freq_base = 10000.0;
        bad += run_case("rope (pos0=128)", 4, 8, 64, 8 * 64, 128, ts, sc);
    }
    // heads > 1 with a padded stride: catches a grid sized by elements rather than T*heads.
    {
        strata::kernels::RopeScaling sc;
        sc.type = strata::kernels::RopeScalingType::None;
        sc.freq_base = 10000.0;
        bad += run_case("rope (padded ld)", 4, 8, 64, 8 * 64 + 32, 0, ts, sc);
    }

    std::printf("pack_rope_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}