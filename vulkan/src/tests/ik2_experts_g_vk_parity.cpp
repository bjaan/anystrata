// vulkan/src/tests/ik2_experts_g_vk_parity.cpp — the group gate/up+swiglu kernel against a
// double reference built from the NVFP4 format's definition (tests/ik2_kernels_test.cu's
// nvfp4_def :531 — the same ggml dequant the CUDA register lane implements) and the Q8_0
// definition, through the launcher's group-table path (real device arrays for blob/n/tok/
// orow — the launcher resolves them host-side, so the test builds them like the engine
// does). Shapes: ng in {1, 3}, F = 64/128, C = 512 (NVFP4 sub-blocks 32/lane x 16), sg/su
// scales on, gcap/ucap the model's (50.0). h rows score at the CUDA test's f16 band
// (2e-3/1e-4).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <x86intrin.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata;

namespace {

uint16_t f2h_sse(float f) {
    const __m128 v = _mm_load_ss(&f);
    const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return (uint16_t) _mm_extract_epi16(h, 0);
}
float h2f_u(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) return (sign ? -1.0f : 1.0f) * std::ldexp((float) m, -24);
    if (e == 31) return m ? NAN : (sign ? -INFINITY : INFINITY);
    return (sign ? -1.0f : 1.0f) * std::ldexp(1.0f + (float) m / 1024.0f, (int) e - 15);
}

double ue4m3_def(uint8_t x) {   // nvfp4_def's scale (the *0.5 folded in the CUDA test)
    if (x == 0 || x == 0x7F) return 0.0;
    const int e = (x >> 3) & 0xF, m = x & 7;
    return (e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7)) * 0.5;
}
double nvfp4_value(const uint8_t* b, size_t v) {
    static const int kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const uint8_t* blk = b + (v / 64) * 36;
    const int i = (int) (v % 64), sb = i / 16, j = i % 16;
    const uint8_t byte = blk[4 + sb * 8 + j % 8];
    return kv[j < 8 ? (byte & 0xF) : (byte >> 4)] * ue4m3_def(blk[sb]);
}

double worst_ratio = 0; size_t worst_at = 0;
double worst_got = 0, worst_want = 0;
void check(size_t i, double got, double want) {
    const double lim = 1e-4 + 2e-3 * std::fabs(want);
    const double q = std::fabs(got - want) / lim;
    if (q > worst_ratio) { worst_ratio = q; worst_at = i; worst_got = got; worst_want = want; }
}

int run_case(int ng, int F, int C, int ty) {   // ty: 40 NVFP4, 8 Q8_0
    std::mt19937 rng((unsigned) (ng * 977 + F * 131 + C * 17 + ty));
    std::uniform_real_distribution<float> u(-2.0f, 2.0f), us(0.5f, 1.5f);
    const int n_rows = ng + 2;                  // h rows: orow values (with gaps)
    const size_t rb = (size_t) C / (ty == 40 ? 64 : 32) * (ty == 40 ? 36 : 34);
    const size_t eb = rb * F;                   // gate half = up half bytes
    std::vector<uint8_t> expert(2 * eb);
    for (auto& b : expert) b = (uint8_t) (rng() & 0xFF);
    if (ty == 8) for (size_t r = 0; r < 2 * (size_t) F; ++r) {   // finite moderate f16 scales
        uint16_t h = (uint16_t) (((8 + rng() % 8) << 10) | (rng() & 0x3FF));
        expert[r * rb] = (uint8_t) h; expert[r * rb + 1] = (uint8_t) (h >> 8);
    }
    std::vector<float> x((size_t) n_rows * C);
    for (auto& v : x) v = u(rng);
    std::vector<float> sg(n_rows), su(n_rows);   // CUDA indexes sg/su by orow (the ROW), not the slot
    for (auto& v : sg) v = us(rng);
    for (auto& v : su) v = us(rng);
    const int tok[8] = {1, 0, 3, 2, 4, 5, 0, 1};    // permuted x rows (engine shapes)
    const int orow[8] = {n_rows - 1, 0, 2, 1, 3, 4, 0, 0};
    const float gcap = 50.0f, ucap = 50.0f;

    // double reference
    auto wval = [&](int half, int r, int k) -> double {   // half 0 gate, 1 up; row r; element k
        const uint8_t* b = expert.data() + (size_t) half * eb + (size_t) r * rb;
        if (ty == 40) return nvfp4_value(b, (size_t) k);
        const uint8_t* blk = b + (k / 32) * 34;
        const uint16_t hd = (uint16_t) (blk[0] | (blk[1] << 8));
        return h2f_u(hd) * (double) (int8_t) blk[2 + k % 32];
    };
    std::vector<double> want((size_t) n_rows * F, 0.0);   // only orow slots written
    for (int t = 0; t < ng; ++t) {
        const int xs = tok[t], ro = orow[t];
        for (int r = 0; r < F; ++r) {
            double og = 0, ou = 0;
            for (int k = 0; k < C; ++k) {
                og += wval(0, r, k) * x[(size_t) xs * C + k];
                ou += wval(1, r, k) * x[(size_t) xs * C + k];
            }
            const double g = og * sg[ro], u2 = ou * su[ro];
            want[(size_t) ro * F + r] = gcap * std::tanh(g / gcap) * (1.0 / (1.0 + std::exp(-g))) * ucap * std::tanh(u2 / ucap);
        }
    }

    vk::Arena& a = vk::Arena::instance();
    const uint64_t dexp = a.alloc(2 * eb), dx = a.alloc((uint64_t) x.size() * 4),
                   dsg = a.alloc((uint64_t) n_rows * 4), dsu = a.alloc((uint64_t) n_rows * 4),
                   dh = a.alloc((uint64_t) n_rows * F * 2 + 4),
                   dblob = a.alloc(8), dn = a.alloc(4), dtok = a.alloc(32), drow = a.alloc(32);
    vk::copy_h2d((void*)(uintptr_t) dexp, expert.data(), 2 * eb, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), (uint64_t) x.size() * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dsg, sg.data(), (uint64_t) n_rows * 4, nullptr);   // the kernel indexes sg/su by orow (all rows)
    vk::copy_h2d((void*)(uintptr_t) dsu, su.data(), (uint64_t) n_rows * 4, nullptr);
    const uint64_t wrapped = dexp + strata_vk_compat::kPtrBias;   // the table holds wrapped pointers
    vk::copy_h2d((void*)(uintptr_t) dblob, &wrapped, 8, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dn, &ng, 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dtok, tok, 32, nullptr);
    vk::copy_h2d((void*)(uintptr_t) drow, orow, 32, nullptr);
    vk::fill_d((void*)(uintptr_t) dh, 0xFE, (uint64_t) n_rows * F * 2 + 4, nullptr);

    ik2::k::experts_gate_up_swiglu_g((const uint8_t* const*) strata_vk_compat::wrap((vk::DevicePtr) dblob),
                                     (const int*) strata_vk_compat::wrap((vk::DevicePtr) dn),
                                     (const int*) strata_vk_compat::wrap((vk::DevicePtr) dtok),
                                     (const int*) strata_vk_compat::wrap((vk::DevicePtr) drow),
                                     1, ty, ty, (size_t) eb,
                                     (const float*) strata_vk_compat::wrap((vk::DevicePtr) dx),
                                     C, F,
                                     (const float*) strata_vk_compat::wrap((vk::DevicePtr) dsg),
                                     (const float*) strata_vk_compat::wrap((vk::DevicePtr) dsu),
                                     gcap, ucap,
                                     (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dh),
                                     nullptr, nullptr);

    std::vector<uint16_t> got((size_t) n_rows * F);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dh, (uint64_t) n_rows * F * 2 + 4, nullptr);
        for (int cc = 0; cc < 16; ++cc) std::printf(" %.4g", h2f_u(got[128 + cc]));
        for (int cc = 0; cc < 16; ++cc) std::printf(" %.4g", want[128 + cc]);
    for (int t = 0; t < ng; ++t)
        for (int r = 0; r < F; ++r)
            check((size_t) orow[t] * F + r, h2f_u(got[(size_t) orow[t] * F + r]), want[(size_t) orow[t] * F + r]);
    const bool pass = worst_ratio < 1.0;
    std::printf("experts_g ty=%d ng=%d F=%d C=%d: worst %.3f (at %zu got %.6g want %.6g) %s\n",
                ty, ng, F, C, worst_ratio, worst_at, worst_got, worst_want, pass ? "PASS" : "FAIL");
    worst_ratio = 0;
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "ik2_experts_g_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "ik2_experts_g_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }
    int bad = 0;
    bad += run_case(1, 64, 512, 40);
    bad += run_case(3, 64, 512, 40);
    bad += run_case(3, 128, 512, 8);
    std::printf("ik2_experts_g_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
