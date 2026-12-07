// vulkan/src/tests/pack_gr_write_vk_parity.cpp — strata::prefill::gr_write on Vulkan.
//
// The contract is src/prefill/kernels.cu:298's gr_write_kernel:
//     t = i/D,  c = (i%D)/N,  d = i%N
//     R[i] = fmaf(bo[t*N + d], 2*sigmoid(inj[t*inj_ld + c]/HC), R[i])
//
// THREE things this test pins, each a way a plausible port goes wrong while looking right:
//   1. IT IS IN PLACE, AND AN FMA ONTO THE EXISTING VALUE — not an assignment.  A port that assigned would
//      discard whatever the residual already held.  That is invisible on a ZEROED buffer, which is exactly
//      what a careless test allocates, so R starts NON-ZERO here and the pre-existing values matter.
//   2. c IS THE STREAM INDEX, from (i%D)/N — the middle of three divisors.  A port that dropped it would
//      gate every stream with the same scalar.  The gates here differ strongly per stream so that fails
//      loudly rather than plausibly.
//   3. inj_ld IS A RUNTIME PARAMETER, not D.  Both current callers pass HC = 4 (prefill.cpp:4534/:4565),
//      but the CUDA signature takes it from the caller — so a case with inj_ld != HC is included to prove
//      the launcher passes it through rather than assuming.
//
// Band: sigm uses __expf (:43), CUDA's FAST intrinsic, while GLSL's exp() is accurate — that last-bit
// difference is real and lands before the FMA.  Absolute, with |R| reported alongside: a relative band over
// a fixed floor is what made moe_combine look broken.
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

int run_case(const char* name, int T, int64_t inj_ld) {
    const int64_t nr = (int64_t) T * D, nbo = (int64_t) T * N, ninj = (int64_t) T * inj_ld;
    std::mt19937 rng(109 + T * 7 + (int) inj_ld);
    std::uniform_real_distribution<float> u(-1.5f, 1.5f);

    // R starts NON-ZERO: the update is an FMA onto the existing value, so a zeroed buffer would hide
    // whether the port accumulates or assigns.
    std::vector<float> R((size_t) nr), bo((size_t) nbo), inj((size_t) ninj);
    for (auto& v : R) v = u(rng) + 3.0f;      // offset away from zero deliberately
    for (auto& v : bo) v = u(rng);
    // The gates differ STRONGLY per stream, so a port dropping c fails loudly.
    for (int t = 0; t < T; ++t)
        for (int64_t c = 0; c < inj_ld; ++c) inj[(size_t) t * inj_ld + c] = -4.0f + 8.0f * float(c);

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t sR = (uint64_t) nr * 4, sbo = (uint64_t) nbo * 4, sinj = (uint64_t) ninj * 4;
    const uint64_t dR = arena.alloc(sR), dbo = arena.alloc(sbo), dinj = arena.alloc(sinj);
    vk::copy_h2d((void*)(uintptr_t) dR, R.data(), sR, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dbo, bo.data(), sbo, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dinj, inj.data(), sinj, (void*) nullptr);

    prefill::gr_write((float*) strata_vk_compat::wrap((vk::DevicePtr) dR),
                      (const float*) strata_vk_compat::wrap((vk::DevicePtr) dbo),
                      (const float*) strata_vk_compat::wrap((vk::DevicePtr) dinj), inj_ld, T, (void*) nullptr);

    std::vector<float> got((size_t) nr, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dR, sR, (void*) nullptr);

    double worst_abs = 0.0, worst_r = 0.0;
    size_t at = 0;
    for (int t = 0; t < T; ++t)
        for (uint32_t c = 0; c < HC; ++c)
            for (uint32_t d = 0; d < N; ++d) {
                const size_t i = (size_t) t * D + c * N + d;
                // The reference: the same FMA onto the pre-existing value.
                const float gate = 2.0f / (1.0f + std::exp((double) -(inj[(size_t) t * inj_ld + c] / (float) HC)));
                const float want = std::fmaf(bo[(size_t) t * N + d], gate, R[i]);

                const double absd = std::fabs((double) got[i] - (double) want);
                if (absd > worst_abs) { worst_abs = absd; at = i; worst_r = std::fabs((double) want); }
            }

    // Absolute, with |want| reported alongside: a relative band over a fixed floor is what made
    // moe_combine look broken (an absolute 4.65e-09 reported as 8.2e-05).
    const bool pass = worst_abs < 2e-5;
    std::printf("%-30s T %d inj_ld=%lld: abs %.3e (|want|=%.3g) at %zu %s\n", name, T, (long long) inj_ld,
                worst_abs, worst_r, at, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_gr_write_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_gr_write_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // The shape both callers use: inj_ld == HC.
    bad += run_case("gr_write (inj_ld=HC)", 4, HC);
    // inj_ld != HC: proves the launcher passes the stride through rather than assuming it.
    bad += run_case("gr_write (inj_ld=1)", 4, 1);
    bad += run_case("gr_write (inj_ld=8)", 4, 8);
    // One token: the smallest case.
    bad += run_case("gr_write (single token)", 1, HC);
    // Many tokens: the grid runs well past one block.
    bad += run_case("gr_write (many tokens)", 32, HC);

    std::printf("pack_gr_write_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}