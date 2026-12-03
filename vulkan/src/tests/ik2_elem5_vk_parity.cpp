// vulkan/src/tests/ik2_elem5_vk_parity.cpp — ik2::k::add / to_bf16 / to_f16_limbs /
// gather_f16 / silu_mul_bf16 (the elem5.comp family).
// The laws, per kernel, from the CUDA source and its test suite:
//   add: y = a + b — one float add: BIT-EXACT vs the host (same op, no order freedom).
//   to_bf16: CUDA f2bf_rn (:3909) is a pure bit recipe — BIT-EXACT vs the host transcription.
//   to_f16_limbs: hi = __float2half_rn, lo = __float2half_rn(x - h2f(hi)) — SSE2 RNE on x86
//     (the f2h_rne precedent) — BIT-EXACT vs the host.
//   gather_f16: f2h of the gathered element — BIT-EXACT vs the host (the CUDA test's shape:
//     tests/ik2_kernels_test.cu:447-467, n=37 rows of C=4608, random idx; the test there
//     scores h2f(got) vs the f32 input at 6e-4 — the f16 rounding band; here the stronger
//     bit-exact-vs-host-f2h, which implies it).
//   silu_mul_bf16: bf16 of g/(1+expf(-g))*u: no CUDA-test band exists (the draft trio); the
//     reference is the double fold + the bf16 RNE of CUDA's own recipe. expf vs RADV v_exp
//     drift ~2 ulp, invisible at 8-bit mantissa except within ~1e-5 of a rounding boundary:
//     the band is 2 bf16 ulp rel (8e-3), never looser than the f16 rows' 2e-3/1e-4 family
//     scaled to the wider quantum — measured worst reported.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif

using namespace strata;

namespace {

uint16_t f2h_rne(float f) {   // CUDA __float2half_rn on x86-64 (the rms parity precedent)
    const __m128 v = _mm_load_ss(&f);
    const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return (uint16_t) _mm_extract_epi16(h, 0);
}
float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) return (sign ? -1.0f : 1.0f) * std::ldexp((float) m, -24);
    if (e == 31) return m ? NAN : (sign ? -INFINITY : INFINITY);
    return (sign ? -1.0f : 1.0f) * std::ldexp(1.0f + (float) m / 1024.0f, (int) e - 15);
}
uint16_t f2bf_rne(float f) {   // CUDA f2bf_rn bit recipe (ik2_kernels.cu:3909)
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

int fail(const char* name, long long diffs, const char* detail) {
    std::printf("%-24s %s (%lld diffs) %s\n", name, diffs ? "FAIL" : "PASS", diffs, detail ? detail : "");
    return diffs != 0;
}

int run_add() {
    const size_t n = 4608 * 7;
    std::mt19937 rng(501);
    std::uniform_real_distribution<float> u(-4.0f, 4.0f);
    std::vector<float> a(n), b(n);
    for (auto& v : a) v = u(rng);
    for (auto& v : b) v = u(rng);
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t sa = n * 4;
    const uint64_t da = ar.alloc(sa), db = ar.alloc(sa), dy = ar.alloc(sa);
    vk::copy_h2d((void*)(uintptr_t) da, a.data(), sa, nullptr);
    vk::copy_h2d((void*)(uintptr_t) db, b.data(), sa, nullptr);
    vk::fill_d((void*)(uintptr_t) dy, 0xFE, sa, nullptr);
    ik2::k::add((const float*) strata_vk_compat::wrap((vk::DevicePtr) da),
                (const float*) strata_vk_compat::wrap((vk::DevicePtr) db), n,
                (float*) strata_vk_compat::wrap((vk::DevicePtr) dy), nullptr);
    std::vector<float> got(n);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dy, sa, nullptr);
    long long diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        const float want = a[i] + b[i];
        if (std::memcmp(&got[i], &want, 4) != 0) ++diffs;   // bit-exact: the same single add
    }
    return fail("add (bit-exact)", diffs, nullptr);
}

int run_to_bf16() {
    const size_t n = 2304 * 5;
    std::mt19937 rng(502);
    std::uniform_real_distribution<float> u(-6.0f, 6.0f);
    std::vector<float> x(n);
    for (auto& v : x) v = u(rng);
    x[0] = 0.0f; x[1] = -0.0f; x[2] = 1e-40f; x[3] = -1e-40f;   // the signed-zero / subnormal arms
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t da = ar.alloc(n * 4), dy = ar.alloc(n * 2);
    vk::copy_h2d((void*)(uintptr_t) da, x.data(), n * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) dy, 0xFE, n * 2, nullptr);
    ik2::k::to_bf16((const float*) strata_vk_compat::wrap((vk::DevicePtr) da), n,
                    (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dy), nullptr);
    std::vector<uint16_t> got(n);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dy, n * 2, nullptr);
    long long diffs = 0;
    for (size_t i = 0; i < n; ++i) if (got[i] != f2bf_rne(x[i])) ++diffs;
    return fail("to_bf16 (bit-exact)", diffs, nullptr);
}

int run_limbs() {
    const size_t n = 4608;   // the draft's C row
    std::mt19937 rng(503);
    std::uniform_real_distribution<float> u(-8.0f, 8.0f);
    std::vector<float> x(n);
    for (auto& v : x) v = u(rng);
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t da = ar.alloc(n * 4), dy = ar.alloc(n * 4);   // [2][n] u16
    vk::copy_h2d((void*)(uintptr_t) da, x.data(), n * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) dy, 0xFE, n * 4, nullptr);
    ik2::k::to_f16_limbs((const float*) strata_vk_compat::wrap((vk::DevicePtr) da), n,
                         (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dy), nullptr);
    std::vector<uint16_t> got(2 * n);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dy, n * 4, nullptr);
    long long diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint16_t hi = f2h_rne(x[i]);
        if (got[i] != hi) ++diffs;
        if (got[n + i] != f2h_rne(x[i] - h2f(hi))) ++diffs;
    }
    return fail("to_f16_limbs (bit-exact)", diffs, nullptr);
}

int run_gather() {
    // the CUDA test's shape (tests/ik2_kernels_test.cu:447): n rows of C, random permutation
    const int n = 37, C = 4608;
    std::mt19937 rng(504);
    std::uniform_real_distribution<float> u(-6.0f, 6.0f);
    std::vector<float> x((size_t) n * C);
    for (auto& v : x) v = u(rng);
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = (int) (rng() % (unsigned) n);
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t sx = (uint64_t) x.size() * 4;
    const uint64_t dx = ar.alloc(sx), di = ar.alloc((uint64_t) n * 4), dy = ar.alloc(sx / 2);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), sx, nullptr);
    vk::copy_h2d((void*)(uintptr_t) di, idx.data(), (uint64_t) n * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) dy, 0xFE, sx / 2, nullptr);
    ik2::k::gather_f16((const float*) strata_vk_compat::wrap((vk::DevicePtr) dx),
                       (const int*) strata_vk_compat::wrap((vk::DevicePtr) di), n, C,
                       (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dy), nullptr);
    std::vector<uint16_t> got((size_t) n * C);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dy, sx / 2, nullptr);
    long long diffs = 0;
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < C; ++c)
            if (got[(size_t) r * C + c] != f2h_rne(x[(size_t) idx[r] * C + c])) ++diffs;
    return fail("gather_f16 (bit-exact)", diffs, nullptr);
}

int run_silu() {
    const int T = 11, F = 2304;   // the draft's shape
    std::mt19937 rng(505);
    std::uniform_real_distribution<float> u(-12.0f, 12.0f);   // CUDA's fvec(gu.size(), 12)
    std::vector<float> gu((size_t) T * 2 * F);
    for (auto& v : gu) v = u(rng);
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t sg = (uint64_t) gu.size() * 4, so = (uint64_t) T * F * 2;
    const uint64_t dg = ar.alloc(sg), do_ = ar.alloc(so);
    vk::copy_h2d((void*)(uintptr_t) dg, gu.data(), sg, nullptr);
    vk::fill_d((void*)(uintptr_t) do_, 0xFE, so, nullptr);
    ik2::k::silu_mul_bf16((const float*) strata_vk_compat::wrap((vk::DevicePtr) dg), T, F,
                          (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) do_), nullptr);
    std::vector<uint16_t> got((size_t) T * F);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) do_, so, nullptr);
    long long diffs = 0;
    double worst = 0;
    for (int t = 0; t < T; ++t)
        for (int f = 0; f < F; ++f) {
            const double g = gu[(size_t) t * 2 * F + f], up = gu[(size_t) t * 2 * F + F + f];
            const double v = g / (1.0 + std::exp(-g)) * up;
            const uint16_t want = f2bf_rne((float) v);
            if (got[(size_t) t * F + f] != want) {
                ++diffs;
                const double rel = std::fabs(h2f(got[(size_t) t * F + f]) - h2f(want)) /
                                   (std::fabs(h2f(want)) + 1e-30);
                if (rel > worst) worst = rel;
            }
        }
    char det[96];
    std::snprintf(det, sizeof det, "worst rel %.3g (band 8e-3 = 2 bf16 ulp)", worst);
    if (worst > 8e-3) diffs += 1;   // a drift past the band fails
    return fail("silu_mul_bf16 (2 ulp)", diffs, det);
}

}  // namespace

int main() {
    int bad = 0;
    bad += run_add();
    bad += run_to_bf16();
    bad += run_limbs();
    bad += run_gather();
    bad += run_silu();
    std::printf("ik2_elem5_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
