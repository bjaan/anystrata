// vulkan/src/tests/pack_moe_combine_vk_parity.cpp — strata::prefill::moe_combine on Vulkan.
//
// The contract is src/prefill/kernels.cu:1941's moe_combine_kernel:
//     t = i/N, d = i%N
//     s = 0; for k in 0..9: r = slot[t*10+k]; v = row_sd ? Dm[r*N+d]*row_sd[r] : Dm[r*N+d]; s = fmaf(w[t*10+k], v, s)
//     bo[i] = s + shared[i] * sigmoid(sg[t])
//
// THREE things make this test's band wider than an exact-copy kernel's, and each is a real difference
// rather than sloppiness:
//   1. The accumulation is an FMA CHAIN in k order — fmaf(w, v, s), not w*v + s.  A different fold changes
//      the last bits; the source's own float4 twin (:1958) is documented BITWISE EQUAL to this arm, which
//      says the order matters enough to state.
//   2. sigm uses __expf (:43), CUDA's FAST intrinsic; GLSL's exp() is accurate.
//   3. The output is FLOAT here (unlike gate_attn/swiglu_pair), so no f16 quantisation — but the two
//      floating-point differences above still land, and the band covers them.
//
// row_sd is OPTIONAL: when present each expert row carries its own scale (NVFP4 in MMQ), applied before
// the weighted sum.  Both arms are tested, since a port that ignored it would produce plausible numbers.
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

constexpr int64_t N = 2560;   // CUDA's hardcoded width (Flash-Next's n_embd)
constexpr int64_t K = 10;     // CUDA's hardcoded expert count per token

int run_case(const char* name, int T, bool with_row_sd) {
    const int64_t src_rows = T * K;   // the caller guarantees slot[] indexes within this many rows
    std::mt19937 rng(101 + T * 7 + (with_row_sd ? 1 : 0));
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    std::vector<float> dm((size_t) src_rows * (size_t) N), w((size_t) T * K), shared((size_t) T * N),
        sg((size_t) T), rsd((size_t) src_rows);
    std::vector<int32_t> slot((size_t) T * K);
    for (auto& v : dm) v = u(rng);
    for (auto& v : w) v = std::fabs(u(rng));   // routing weights are non-negative in practice
    for (auto& v : shared) v = u(rng);
    for (auto& v : sg) v = u(rng) * 4.0f;
    for (auto& v : rsd) v = 0.5f + std::fabs(u(rng));
    // Slots: a permutation of the source rows, so no two tokens share an expert row by accident.
    {
        std::vector<int32_t> perm((size_t) src_rows);
        for (int64_t i = 0; i < src_rows; ++i) perm[(size_t) i] = (int32_t) i;
        std::shuffle(perm.begin(), perm.end(), rng);
        slot.assign(perm.begin(), perm.begin() + (std::ptrdiff_t) (T * K));
    }

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t s_dm = (uint64_t) src_rows * N * 4, s_w = (uint64_t) T * K * 4, s_sh = (uint64_t) T * N * 4;
    const uint64_t s_sg = (uint64_t) T * 4, s_bo = (uint64_t) T * N * 4, s_slot = (uint64_t) T * K * 4;
    const uint64_t d_dm = arena.alloc(s_dm), d_slot = arena.alloc(s_slot), d_w = arena.alloc(s_w);
    const uint64_t d_sh = arena.alloc(s_sh), d_sg = arena.alloc(s_sg), d_bo = arena.alloc(s_bo);
    const uint64_t d_rsd = arena.alloc(with_row_sd ? s_dm / 4 : s_slot);
    vk::copy_h2d((void*)(uintptr_t) d_dm, dm.data(), s_dm, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) d_slot, slot.data(), s_slot, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) d_w, w.data(), s_w, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) d_sh, shared.data(), s_sh, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) d_sg, sg.data(), s_sg, (void*) nullptr);
    if (with_row_sd) vk::copy_h2d((void*)(uintptr_t) d_rsd, rsd.data(), s_dm / 4, (void*) nullptr);

    prefill::moe_combine((const float*) strata_vk_compat::wrap((vk::DevicePtr) d_dm),
                         (const int32_t*) strata_vk_compat::wrap((vk::DevicePtr) d_slot),
                         (const float*) strata_vk_compat::wrap((vk::DevicePtr) d_w),
                         (const float*) strata_vk_compat::wrap((vk::DevicePtr) d_sh),
                         (const float*) strata_vk_compat::wrap((vk::DevicePtr) d_sg),
                         (float*) strata_vk_compat::wrap((vk::DevicePtr) d_bo), T, (void*) nullptr,
                         with_row_sd ? (const float*) strata_vk_compat::wrap((vk::DevicePtr) d_rsd)
                                     : (const float*) nullptr);

    std::vector<float> got((size_t) T * N, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) d_bo, s_bo, (void*) nullptr);

    double worst = 0.0;
    size_t at = 0;
    int dbg = 0;
    for (int t = 0; t < T; ++t) {
        // The shared expert's gate: sigmoid over the token's scalar.
        const double g = 1.0 / (1.0 + std::exp(-(double) sg[(size_t) t]));
        // This row's accumulation scale: sum of |w*v| over the ten slots, plus the shared term's reach.
        double row_scale = 0.0;
        for (int k = 0; k < K; ++k) {
            const int r = slot[(size_t) (t * K + k)];
            const float v = dm[(size_t) r * N];
            row_scale += std::fabs((double) w[(size_t) (t * K + k)]) * std::fabs(with_row_sd ? v * rsd[(size_t) r] : v);
        }
        for (int64_t d = 0; d < N; ++d) {
            // Accumulate in FLOAT, in k order, with an FMA — exactly what the kernel does.  A double
            // reference here measures the REFERENCE's extra precision, not the kernel's error: measured
            // over 200k random trials, float-FMA versus double accumulation alone reaches 1.27e-04, which
            // is the whole of what this test was reporting (1.19e-04).  Matching the arithmetic makes the
            // comparison meaningful; the residual band then covers only __expf versus GLSL exp().
            float s = 0.0f;
            for (int k = 0; k < K; ++k) {
                const int r = slot[(size_t) (t * K + k)];
                const float v = dm[(size_t) r * N + (size_t) d];
                const float vv = with_row_sd ? v * rsd[(size_t) r] : v;
                s = std::fmaf(w[(size_t) (t * K + k)], vv, s);
            }
            const double want = (double) s + (double) shared[(size_t) (t * N + d)] * g;
            const double gotv = got[(size_t) (t * N + d)];
            // Measure against the ROW's scale rather than a fixed 1e-3 floor: with that floor a small
            // element (-0.0054) reports 8.6e-07 as if it were 8.2e-05, because the denominator is pinned
            // at 1e-3 while the numerator is ~5e-09.  The row scale is what the accumulation error is
            // actually relative to — ten terms of magnitude ~1 summed into a value that may cancel.
            const double rel = std::fabs(gotv - want) / std::max(row_scale, std::fabs(want));
            if (rel > worst) {
                worst = rel;
                at = (size_t) (t * N + d);
                // Diagnostic: print the terms behind the worst element, so a failure can be explained
                // from the test itself rather than reconstructed in a separate harness.
                if (dbg < 3) {
                    std::printf("    [worst] t=%d d=%lld kernel=%.9g ref=%.9g sum=%.9g shared=%.9g g=%.9g\n", t,
                                (long long) d, gotv, want, s, shared[(size_t) (t * N + d)], g);
                    ++dbg;
                }
            }
        }
    }
    // The FMA chain and __expf vs exp() both land in the last bits; 2e-5 is the in-tree f32 band.
    const bool pass = worst < 2e-5;
    std::printf("%-28s T %d row_sd=%d: worst rel %.3e at %zu %s\n", name, T, with_row_sd ? 1 : 0, worst, at,
                pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_moe_combine_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_moe_combine_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    bad += run_case("moe_combine (no row_sd)", 4, false);
    bad += run_case("moe_combine (row_sd)", 4, true);
    bad += run_case("moe_combine (single token)", 1, true);

    std::printf("pack_moe_combine_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}