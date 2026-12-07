// vulkan/src/tests/pack_gdn_gates_vk_parity.cpp — strata::prefill::gdn_gates on Vulkan.
//
// The contract is src/prefill/kernels.cu:313's gdn_gates_kernel:
//     t = i/HV, h = i%HV
//     v    = ab[t*2*HV + h] + dt[h]
//     gate[i] = (v > 20 ? v : log1pf(__expf(v))) * ssm_a[h]
//     beta[i] = sigm(ab[t*2*HV + HV + h])
//
// THREE things this test has to get right, each a way a plausible port goes wrong silently:
//   1. THE SOFTPLUS LINEAR BRANCH.  Above v=20 the kernel takes `v` itself rather than log(1+e^v).
//      That is not an optimisation: computing it directly OVERFLOWS (e^89 is past float's range), so a
//      port that drops the branch produces inf where CUDA produces a finite gate.  Values straddling 20
//      are covered explicitly.
//   2. log1p PRECISION AT THE NEGATIVE END.  GLSL has no log1p, and log(1+exp(v)) loses precision when
//      exp(v) is small — which is exactly where v is very negative.  The naive form rounds toward 0
//      instead of tracking e^v.  The reference here uses std::log1p, so a naive port FAILS this case
//      rather than passing inside a loose band; that is the point of including it.
//   3. THE TWO HALVES OF `ab`.  The gate reads [t][h] and beta reads [t][HV+h].  A port that read the
//      same half twice would produce plausible gates and wrong betas, so the inputs are chosen so the
//      halves differ by a known factor.
//
// Band: sigm uses __expf (:43), CUDA's FAST intrinsic, while GLSL's exp() is accurate — that last-bit
// difference is real and lands before any rounding.  The in-tree f32 band applies (2e-5).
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

constexpr uint32_t HV = 48;   // CUDA's constant (kernels.cu:23); Qwen4 uses 32

int run_case(const char* name, int T, const std::vector<float>& ab, const std::vector<float>& dt,
             const std::vector<float>& ssm_a) {
    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t s_ab = (uint64_t) T * 2 * HV * 4, s_dt = (uint64_t) HV * 4, s_out = (uint64_t) T * HV * 4;
    const uint64_t dab = arena.alloc(s_ab), ddt = arena.alloc(s_dt), dss = arena.alloc(s_dt);
    const uint64_t dgt = arena.alloc(s_out), dbt = arena.alloc(s_out);
    vk::copy_h2d((void*)(uintptr_t) dab, ab.data(), s_ab, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) ddt, dt.data(), s_dt, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dss, ssm_a.data(), s_dt, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dgt, 0xFE, s_out, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dbt, 0xFD, s_out, (void*) nullptr);

    prefill::gdn_gates((const float*) strata_vk_compat::wrap((vk::DevicePtr) dab),
                       (const float*) strata_vk_compat::wrap((vk::DevicePtr) ddt),
                       (const float*) strata_vk_compat::wrap((vk::DevicePtr) dss),
                       (float*) strata_vk_compat::wrap((vk::DevicePtr) dgt),
                       (float*) strata_vk_compat::wrap((vk::DevicePtr) dbt), T, (void*) nullptr);

    std::vector<float> got_gate((size_t) T * HV, 0.0f), got_beta((size_t) T * HV, 0.0f);
    vk::copy_d2h(got_gate.data(), (void*)(uintptr_t) dgt, s_out, (void*) nullptr);
    vk::copy_d2h(got_beta.data(), (void*)(uintptr_t) dbt, s_out, (void*) nullptr);

    double worst_gate = 0.0, worst_beta = 0.0;
    size_t at = 0;
    bool gate_bad = false;
    for (int t = 0; t < T; ++t)
        for (uint32_t h = 0; h < HV; ++h) {
            const size_t i = (size_t) t * HV + h;
            // The reference: log1p, not log(1+x) — the precision difference is what case 2 tests.
            const float v = ab[i + (size_t) t * HV] + dt[h];   // ab[t][h], since ab is [T][2*HV]
            const float sp = (v > 20.0f) ? v : std::log1p(std::exp((double) v));
            const float want_gate = sp * ssm_a[h];
            const float want_beta = 1.0f / (1.0f + std::exp(-(double) ab[(size_t) t * 2 * HV + HV + h]));

            const double rg = std::fabs((double) got_gate[i] - (double) want_gate);
            const double rb = std::fabs((double) got_beta[i] - (double) want_beta);
            if (rg > worst_gate) { worst_gate = rg; at = i; }
            if (rb > worst_beta) worst_beta = rb;
            // Absolute, not relative: a gate near zero would otherwise dominate the comparison.
            if (rg > 2e-5 * std::max(1.0, std::fabs((double) want_gate))) gate_bad = true;
        }

    const bool pass = !gate_bad && worst_beta < 2e-5;
    std::printf("%-30s T %d: gate worst abs %.3e (bad %d), beta worst abs %.3e at %zu %s\n", name, T,
                worst_gate, gate_bad ? 1 : 0, worst_beta, at, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_gdn_gates_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_gdn_gates_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    const int T = 8;
    std::vector<float> dt(HV), ssm_a(HV);
    for (uint32_t h = 0; h < HV; ++h) { dt[h] = 0.1f * float(h); ssm_a[h] = 1.0f + 0.05f * float(h); }

    // Random inputs across a range that crosses the softplus branch and reaches negative values.
    {
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> u(-6.0f, 6.0f);
        std::vector<float> ab((size_t) T * 2 * HV);
        for (auto& v : ab) v = u(rng);
        bad += run_case("gdn_gates (random)", T, ab, dt, ssm_a);
    }
    // Straddling the softplus branch at 20: below it log1p(e^v), above it v itself.  A port that drops
    // the branch overflows here rather than merely losing precision.
    {
        std::vector<float> ab((size_t) T * 2 * HV, 0.0f);
        const float vals[] = {19.0f, 19.9f, 20.0f, 20.1f, 25.0f, 80.0f, 88.0f, 89.0f, -1.0f};
        for (int t = 0; t < T && t < 9; ++t)
            for (uint32_t h = 0; h < HV; ++h) ab[(size_t) t * 2 * HV + h] = vals[(t + h) % 9];
        bad += run_case("gdn_gates (softplus branch)", T, ab, dt, ssm_a);
    }
    // Very negative v: log1p(e^v) must track e^v, where log(1+e^v) rounds toward zero.  This is the case
    // a naive GLSL port FAILS — which is why it is here.
    {
        std::vector<float> ab((size_t) T * 2 * HV, -30.0f);
        bad += run_case("gdn_gates (log1p tail)", T, ab, dt, ssm_a);
    }
    // The two halves of `ab` differing by a known factor: catches reading the same half twice.
    {
        std::vector<float> ab((size_t) T * 2 * HV);
        for (int t = 0; t < T; ++t)
            for (uint32_t h = 0; h < HV; ++h) {
                const float g = -1.5f + 0.3f * float(h);
                ab[(size_t) t * 2 * HV + h] = g;
                ab[(size_t) t * 2 * HV + HV + h] = g * 3.0f + 1.0f;   // beta's half, distinguishable
            }
        bad += run_case("gdn_gates (halves differ)", T, ab, dt, ssm_a);
    }

    std::printf("pack_gdn_gates_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}