// vulkan/src/tests/ik2_attn_res_vk_parity.cpp — ik2::k::attn_res / attn_res_rms_f16 at the
// CUDA test's own bound (tests/ik2_kernels_test.cu:225-262: n x nq grid of shapes, the double
// reference — per-state r[i], per-query softmax over states, the weighted sum — at 1e-4/1e-6).
// The CUDA test's C is 4608 (the 576-thread arm, not this port); the model's width is 2304
// (the 512 arm), which is what the engine demands — shapes: n in {1,2,9}, nq in {1,3}, T=9,
// C=2304; the fused rms_f16 arm adds the per-query output RMS with and without weight rows.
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

double worst_ratio = 0; size_t worst_at = 0; const char* worst_what = "";
void check(const char* what, size_t i, double got, double want, double rtol, double atol) {
    const double lim = atol + rtol * std::fabs(want);
    const double q = std::fabs(got - want) / lim;
    if (q > worst_ratio) { worst_ratio = q; worst_at = i; worst_what = what; }
}

int run_case(int n, int nq, int T, int C, bool fused, bool with_w) {
    std::mt19937 rng((unsigned) (n * 97 + nq * 31 + (fused ? 13 : 0) + (with_w ? 7 : 0)));
    std::uniform_real_distribution<float> u(-1.5f, 1.5f);
    std::vector<std::vector<float>> st(n, std::vector<float>((size_t) T * C));
    for (auto& s : st) for (auto& v : s) v = u(rng) + 1.0f;
    std::vector<float> q((size_t) nq * C), w(with_w ? (size_t) C : 0);
    for (auto& v : q) v = u(rng) * 0.1f;
    for (auto& v : w) v = u(rng) * 0.5f;
    const float eps = 1e-6f;

    // double reference (the CUDA test's, verbatim)
    std::vector<std::vector<double>> r(n, std::vector<double>(T));
    for (int i = 0; i < n; ++i)
        for (int t = 0; t < T; ++t) {
            double ss = 0;
            for (int d = 0; d < C; ++d) ss += (double) st[i][(size_t) t * C + d] * st[i][(size_t) t * C + d];
            r[i][t] = 1.0 / std::sqrt(ss / C + eps);
        }
    std::vector<double> want((size_t) nq * T * C);
    for (int t = 0; t < T; ++t)
        for (int qi = 0; qi < nq; ++qi) {
            std::vector<double> sc(n);
            double m = -1e300, sum = 0;
            for (int i = 0; i < n; ++i) {
                double dot = 0;
                for (int d = 0; d < C; ++d) dot += (double) q[(size_t) qi * C + d] * st[i][(size_t) t * C + d] * r[i][t];
                sc[i] = dot / std::sqrt((double) C);
                m = std::max(m, sc[i]);
            }
            for (int i = 0; i < n; ++i) sum += (sc[i] = std::exp(sc[i] - m));
            for (int d = 0; d < C; ++d) {
                double a = 0;
                for (int i = 0; i < n; ++i) a += sc[i] / sum * st[i][(size_t) t * C + d] * r[i][t];
                want[((size_t) qi * T + t) * C + d] = a;
            }
        }

    vk::Arena& a = vk::Arena::instance();
    const uint64_t st_sz = (uint64_t) T * C * 4;
    std::vector<uint64_t> ds(n);
    ik2::k::ResStates rs{};
    for (int i = 0; i < n; ++i) {
        ds[i] = a.alloc(st_sz);
        vk::copy_h2d((void*)(uintptr_t) ds[i], st[i].data(), st_sz, nullptr);
        rs.st[i] = (const float*) strata_vk_compat::wrap((vk::DevicePtr) ds[i]);
    }
    const uint64_t dq = a.alloc((uint64_t) q.size() * 4);
    vk::copy_h2d((void*)(uintptr_t) dq, q.data(), (uint64_t) q.size() * 4, nullptr);

    if (!fused) {
        const uint64_t dout = a.alloc((uint64_t) want.size() * 4);
        vk::fill_d((void*)(uintptr_t) dout, 0xFE, (uint64_t) want.size() * 4, nullptr);
        ik2::k::attn_res(rs, n, (const float*) strata_vk_compat::wrap((vk::DevicePtr) dq), nq, T, C, eps,
                         (float*) strata_vk_compat::wrap((vk::DevicePtr) dout), nullptr);
        std::vector<float> got(want.size());
        vk::copy_d2h(got.data(), (void*)(uintptr_t) dout, (uint64_t) got.size() * 4, nullptr);
        for (size_t i = 0; i < got.size(); ++i) check("res", i, got[i], want[i], 1e-4, 1e-6);
    } else {
        // the fused arm: out16[qi] = RNE(want_normed * w), y32 = want_normed; norm = rows of
        // want scaled by their own rms (the CUDA reference's own second pass — computed in double)
        const uint64_t all = (uint64_t) nq * T * C * 4;   // y32/y16 span all nq rows (the launcher's per-qi spans ride into this one arena block)
        const uint64_t dy32 = a.alloc(all), dy16 = a.alloc((all + 1) / 2),
                       dw = with_w ? a.alloc((uint64_t) C * 4) : 0;
        if (with_w) vk::copy_h2d((void*)(uintptr_t) dw, w.data(), (uint64_t) C * 4, nullptr);
        std::vector<double> normed(want.size());
        for (int qi = 0; qi < nq; ++qi)
            for (int t = 0; t < T; ++t) {
                double ss = 0;
                for (int d = 0; d < C; ++d) { const double x = want[((size_t) qi * T + t) * C + d]; ss += x * x; }
                const double rs2 = 1.0 / std::sqrt(ss / C + eps);
                for (int d = 0; d < C; ++d) {
                    const size_t i = ((size_t) qi * T + t) * C + d;
                    normed[i] = want[i] * rs2 * (with_w ? (double) w[d] : 1.0);
                }
            }
        vk::fill_d((void*)(uintptr_t) dy32, 0xFE, all, nullptr);
        vk::fill_d((void*)(uintptr_t) dy16, 0xFE, (all + 1) / 2, nullptr);
        ik2::k::RmsOuts outs{};
        float* y32p = (float*) strata_vk_compat::wrap((vk::DevicePtr) dy32);
        uint16_t* y16p = (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dy16);
        const float* wp = with_w ? (const float*) strata_vk_compat::wrap((vk::DevicePtr) dw) : nullptr;
        for (int qi = 0; qi < nq; ++qi) {
            outs.y32[qi] = y32p + (size_t) qi * T * C;
            outs.y16[qi] = y16p + (size_t) qi * T * C;
            outs.w[qi] = wp;
        }
        ik2::k::attn_res_rms_f16(rs, n, (const float*) strata_vk_compat::wrap((vk::DevicePtr) dq), nq, T, C, eps, eps, outs, nullptr);
        std::vector<float> g32((size_t) nq * T * C);
        std::vector<uint16_t> g16((size_t) nq * T * C);
        vk::copy_d2h(g32.data(), (void*)(uintptr_t) dy32, (uint64_t) g32.size() * 4, nullptr);
        vk::copy_d2h(g16.data(), (void*)(uintptr_t) dy16, (uint64_t) g16.size() * 2, nullptr);
        for (size_t i = 0; i < g32.size(); ++i) check("rms32", i, g32[i], normed[i], 1e-4, 1e-6);
        for (size_t i = 0; i < g16.size(); ++i) check("rms16", i, h2f_u(g16[i]), normed[i], 2e-3, 1e-4);
    }
    const bool pass = worst_ratio < 1.0;
    std::printf("attn_res %s n=%d nq=%d: worst %.3f of bound (%s[%zu]) %s\n",
                fused ? "rms_f16" : "     res ", n, nq, worst_ratio, worst_what, worst_at, pass ? "PASS" : "FAIL");
    worst_ratio = 0;
    return pass ? 0 : 1;
}

// attn_res_jobs vs the CUDA test's law: the same values as one attn_res per job, to the bit
int run_case_jobs(int jobs, int nq, int C) {
    const int n = 9;   // the message bank: every core layer's row + h (CUDA test: n = 5; the model's pass uses n_bank = core layers + 1)
    std::mt19937 rng(777 + jobs);
    std::uniform_real_distribution<float> u(-1.5f, 1.5f);
    std::vector<std::vector<float>> st(n, std::vector<float>(C));   // T = 1 rows
    for (auto& s : st) for (auto& v : s) v = u(rng) + 1.0f;
    std::vector<float> q((size_t) jobs * nq * C);
    for (auto& v : q) v = u(rng) * 0.1f;
    const float eps = 1e-6f;

    vk::Arena& a = vk::Arena::instance();
    std::vector<uint64_t> ds(n);
    ik2::k::ResStates rs{};
    for (int i = 0; i < n; ++i) {
        ds[i] = a.alloc((uint64_t) C * 4);
        vk::copy_h2d((void*)(uintptr_t) ds[i], st[i].data(), (uint64_t) C * 4, nullptr);
        rs.st[i] = (const float*) strata_vk_compat::wrap((vk::DevicePtr) ds[i]);
    }
    const uint64_t dq = a.alloc((uint64_t) q.size() * 4);
    vk::copy_h2d((void*)(uintptr_t) dq, q.data(), (uint64_t) q.size() * 4, nullptr);
    const uint64_t djobs = a.alloc((uint64_t) jobs * nq * C * 4), done = a.alloc((uint64_t) jobs * nq * C * 4);
    vk::fill_d((void*)(uintptr_t) djobs, 0xFE, (uint64_t) jobs * nq * C * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) done, 0xFE, (uint64_t) jobs * nq * C * 4, nullptr);

    ik2::k::attn_res_jobs(rs, n, (const float*) strata_vk_compat::wrap((vk::DevicePtr) dq), nq, jobs, C, eps,
                          (float*) strata_vk_compat::wrap((vk::DevicePtr) djobs), nullptr);
    // one attn_res per job (T=1): the CUDA test's cross-check
    for (int jb = 0; jb < jobs; ++jb) {
        const uint64_t dsub = a.alloc((uint64_t) nq * C * 4);   // the job's queries at the right offset: use dq + jb*nq*C
        (void) dsub;
        ik2::k::attn_res(rs, n,
                         (const float*) strata_vk_compat::wrap((vk::DevicePtr) (dq + (uint64_t) jb * nq * C * 4)),
                         nq, 1, C, eps,
                         (float*) strata_vk_compat::wrap((vk::DevicePtr) (done + (uint64_t) jb * nq * C * 4)), nullptr);
    }
    std::vector<float> ga((size_t) jobs * nq * C), gb((size_t) jobs * nq * C);
    vk::copy_d2h(ga.data(), (void*)(uintptr_t) djobs, (uint64_t) ga.size() * 4, nullptr);
    vk::copy_d2h(gb.data(), (void*)(uintptr_t) done, (uint64_t) gb.size() * 4, nullptr);
    long long diff = 0;
    for (size_t i = 0; i < ga.size(); ++i) if (std::memcmp(&ga[i], &gb[i], 4) != 0) ++diff;
    const bool pass = diff == 0;
    std::printf("attn_res_jobs jobs=%d nq=%d: bit-identical to per-job attn_res: %s (%lld diffs)\n",
                jobs, nq, pass ? "PASS" : "FAIL", diff);
    return pass ? 0 : 1;
}

// attn_res_jobs_block vs per-job attn_res at the window's T: the block message pass, the
// same law as run_case_jobs generalized to T>1 (the CUDA launcher :6229 is launch_attn_res
// with the window's T; the .comp's (T, jobs) flattening is the CUDA grid's own shape).
int run_case_jobs_block(int jobs, int nq, int T, int C) {
    const int n = 9;
    std::mt19937 rng(1777 + jobs * 13 + T);
    std::uniform_real_distribution<float> u(-1.5f, 1.5f);
    std::vector<std::vector<float>> st(n, std::vector<float>((size_t) T * C));
    for (auto& s : st) for (auto& v : s) v = u(rng) + 1.0f;
    std::vector<float> q((size_t) jobs * nq * C);
    for (auto& v : q) v = u(rng) * 0.1f;
    const float eps = 1e-6f;
    vk::Arena& a = vk::Arena::instance();
    const uint64_t st_sz = (uint64_t) T * C * 4;
    std::vector<uint64_t> ds(n);
    ik2::k::ResStates rs{};
    for (int i = 0; i < n; ++i) {
        ds[i] = a.alloc(st_sz);
        vk::copy_h2d((void*)(uintptr_t) ds[i], st[i].data(), st_sz, nullptr);
        rs.st[i] = (const float*) strata_vk_compat::wrap((vk::DevicePtr) ds[i]);
    }
    const uint64_t dq = a.alloc((uint64_t) q.size() * 4);
    vk::copy_h2d((void*)(uintptr_t) dq, q.data(), (uint64_t) q.size() * 4, nullptr);
    const uint64_t out_sz = (uint64_t) jobs * nq * T * C * 4;
    const uint64_t djobs = a.alloc(out_sz), done = a.alloc(out_sz);
    vk::fill_d((void*)(uintptr_t) djobs, 0xFE, out_sz, nullptr);
    vk::fill_d((void*)(uintptr_t) done, 0xFE, out_sz, nullptr);
    ik2::k::attn_res_jobs_block(rs, n, (const float*) strata_vk_compat::wrap((vk::DevicePtr) dq), nq, jobs, T, C, eps,
                                (float*) strata_vk_compat::wrap((vk::DevicePtr) djobs), nullptr);
    const uint64_t row_sz = (uint64_t) nq * T * C * 4;   // a job's outputs [nq][T][C]
    for (int jb = 0; jb < jobs; ++jb)
        ik2::k::attn_res(rs, n,
                         (const float*) strata_vk_compat::wrap((vk::DevicePtr) (dq + (uint64_t) jb * nq * C * 4)),
                         nq, T, C, eps,
                         (float*) strata_vk_compat::wrap((vk::DevicePtr) (done + (uint64_t) jb * row_sz)), nullptr);
    std::vector<float> ga((size_t) jobs * nq * T * C), gb(ga.size());
    vk::copy_d2h(ga.data(), (void*)(uintptr_t) djobs, out_sz, nullptr);
    vk::copy_d2h(gb.data(), (void*)(uintptr_t) done, out_sz, nullptr);
    long long diff = 0;
    for (size_t i = 0; i < ga.size(); ++i) if (std::memcmp(&ga[i], &gb[i], 4) != 0) ++diff;
    std::printf("attn_res_jobs_block jobs=%d nq=%d T=%d: bit-identical to per-job attn_res: %s (%lld diffs)\n",
                jobs, nq, T, diff ? "FAIL" : "PASS", diff);
    return diff ? 1 : 0;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "ik2_attn_res_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "ik2_attn_res_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }
    const int T = 9, C = 2304;   // the model's width (the 512-thread vec4 arm)
    int bad = 0;
    for (int n : {1, 2, 9})
        for (int nq : {1, 3})
            bad += run_case(n, nq, T, C, false, false);
    bad += run_case_jobs(24, 2, C);   // the loop path: 24 jobs of 2 queries (the message pass)
    bad += run_case_jobs_block(24, 2, 8, C);   // the block path's message pass (kBlockMax window)
    bad += run_case(9, 1, T, C, true, true);
    bad += run_case(9, 3, T, C, true, false);
    std::printf("ik2_attn_res_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
