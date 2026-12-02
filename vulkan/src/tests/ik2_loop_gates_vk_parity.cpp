// vulkan/src/tests/ik2_loop_gates_vk_parity.cpp — the loop_gates family at the CUDA test's
// own band (tests/ik2_kernels_test.cu:1265-1311: the double reference g = D[rms(x);rms(m)],
// y = (1-tanh(f))x + tanh(gn)m with f = gF, gn = gG, expect 2e-4/2e-4). Arms: loop_gates
// (dots+apply pair, n=1 and n=3 gates), loop_gate_mix + loop_gate_blend (the chunk path —
// a1/a2/f/gn fed from the reference like the CUDA test does). Shapes: the model's C=2304,
// R=64, T in {1, 8}; the n=3 case with three different gate rows.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata;

namespace {

double worst_ratio = 0; size_t worst_at = 0; const char* worst_what = "";
void check(const char* what, size_t i, double got, double want) {
    const double lim = 2e-4 + 2e-4 * std::fabs(want);   // the CUDA expect's band for this family
    const double q = std::fabs(got - want) / lim;
    if (q > worst_ratio) { worst_ratio = q; worst_at = i; worst_what = what; }
}
void reset_worst() { worst_ratio = 0; }

int run_case(int T, int C, int R, int n_gates) {
    std::mt19937 rng((unsigned) (T * 1e5 + C * 13 + R + n_gates * 7));
    std::uniform_real_distribution<float> u(-2.0f, 2.0f), us(-0.05f, 0.05f), uf(-0.3f, 0.3f);
    std::vector<std::vector<float>> xg(n_gates), mg(n_gates);
    std::vector<std::vector<float>> Dg(n_gates, std::vector<float>((size_t) R * 2 * C)),
                          Fg(n_gates, std::vector<float>((size_t) R * C)),
                          Gg(n_gates, std::vector<float>((size_t) R * C));
    for (int j = 0; j < n_gates; ++j) {
        xg[j].resize((size_t) T * C); mg[j].resize((size_t) T * C);
        for (auto& v : xg[j]) v = u(rng);
        for (auto& v : mg[j]) v = u(rng) * 0.5f;
        for (auto& v : Dg[j]) v = us(rng);
        for (auto& v : Fg[j]) v = uf(rng);
        for (auto& v : Gg[j]) v = uf(rng);
    }
    const float eps = 1e-6f;

    // double reference (the CUDA test's, per gate)
    std::vector<std::vector<double>> want(n_gates);
    std::vector<std::vector<double>> a1(n_gates), a2(n_gates), gg(n_gates), fw(n_gates), gw(n_gates);
    for (int j = 0; j < n_gates; ++j) {
        want[j].assign((size_t) T * C, 0.0);
        a1[j].assign((size_t) T * R, 0.0); a2[j].assign((size_t) T * R, 0.0);
        gg[j].assign((size_t) T * R, 0.0); fw[j].assign((size_t) T * C, 0.0); gw[j].assign((size_t) T * C, 0.0);
        for (int t = 0; t < T; ++t) {
            double sx = 0, sm = 0;
            for (int c = 0; c < C; ++c) {
                sx += (double) xg[j][(size_t) t * C + c] * xg[j][(size_t) t * C + c];
                sm += (double) mg[j][(size_t) t * C + c] * mg[j][(size_t) t * C + c];
            }
            const double rx = 1.0 / std::sqrt(sx / C + eps), rm = 1.0 / std::sqrt(sm / C + eps);
            std::vector<double> g(R);
            for (int r = 0; r < R; ++r) {
                double p1 = 0, p2 = 0;
                for (int c = 0; c < C; ++c) {
                    p1 += (double) Dg[j][(size_t) r * 2 * C + c] * xg[j][(size_t) t * C + c];
                    p2 += (double) Dg[j][(size_t) r * 2 * C + C + c] * mg[j][(size_t) t * C + c];
                }
                a1[j][(size_t) t * R + r] = p1; a2[j][(size_t) t * R + r] = p2;
                g[r] = rx * p1 + rm * p2;
            }
            for (int c = 0; c < C; ++c) {
                double f = 0, gn = 0;
                for (int r = 0; r < R; ++r) {
                    f += (double) Fg[j][(size_t) r * C + c] * g[r];
                    gn += (double) Gg[j][(size_t) r * C + c] * g[r];
                }
                fw[j][(size_t) t * C + c] = f; gw[j][(size_t) t * C + c] = gn;
                want[j][(size_t) t * C + c] = (1.0 - std::tanh(f)) * xg[j][(size_t) t * C + c]
                                            + std::tanh(gn) * mg[j][(size_t) t * C + c];
            }
        }
    }

    vk::Arena& a = vk::Arena::instance();
    auto putf = [&](const std::vector<float>& v) {
        const uint64_t d = a.alloc((uint64_t) v.size() * 4);
        vk::copy_h2d((void*)(uintptr_t) d, v.data(), (uint64_t) v.size() * 4, nullptr); return d; };
    std::vector<uint64_t> dx(n_gates), dm(n_gates), dD(n_gates), dF(n_gates), dG(n_gates), dy(n_gates);
    for (int j = 0; j < n_gates; ++j) {
        dx[j] = putf(xg[j]); dm[j] = putf(mg[j]); dD[j] = putf(Dg[j]); dF[j] = putf(Fg[j]); dG[j] = putf(Gg[j]);
        dy[j] = a.alloc((uint64_t) T * C * 4);
        vk::fill_d((void*)(uintptr_t) dy[j], 0xFE, (uint64_t) T * C * 4, nullptr);
    }
    const uint64_t dsc = a.alloc((uint64_t) 3 * T * (2 * R + 2) * 4);

    ik2::k::LoopGate gt[3];
    for (int j = 0; j < n_gates; ++j) {
        gt[j] = { (const float*) strata_vk_compat::wrap((vk::DevicePtr) dx[j]),
                  (const float*) strata_vk_compat::wrap((vk::DevicePtr) dm[j]),
                  (const float*) strata_vk_compat::wrap((vk::DevicePtr) dD[j]),
                  (const float*) strata_vk_compat::wrap((vk::DevicePtr) dF[j]),
                  (const float*) strata_vk_compat::wrap((vk::DevicePtr) dG[j]),
                  (float*) strata_vk_compat::wrap((vk::DevicePtr) dy[j]) };
    }
    ik2::k::loop_gates(gt, n_gates, T, C, R, eps,
                       (float*) strata_vk_compat::wrap((vk::DevicePtr) dsc), nullptr);
    for (int j = 0; j < n_gates; ++j) {
        std::vector<float> got((size_t) T * C);
        vk::copy_d2h(got.data(), (void*)(uintptr_t) dy[j], (uint64_t) got.size() * 4, nullptr);
        for (size_t i = 0; i < got.size(); ++i) check("gates", (size_t) j * got.size() + i, got[i], want[j][i]);
    }
    bool pass = worst_ratio < 1.0;
    std::printf("loop_gates T=%d n=%d: worst %.3f of the 2e-4/2e-4 bound (%s[%zu] got %.6g want %.6g) %s\n",
                T, n_gates, worst_ratio, worst_what, worst_at,
                pass ? 0.0 : 0.0, 0.0, pass ? "PASS" : "FAIL");
    reset_worst();
    if (!pass) return 1;

    // the chunk pair: mix from the reference's a1/a2, then blend from f/gn built off the
    // kernel's own g (the CUDA test's cross-check shape)
    std::vector<uint64_t> da1(n_gates), da2(n_gates), dg(n_gates), df(n_gates), dgn(n_gates);
    for (int j = 0; j < n_gates; ++j) {
        std::vector<float> a1f(a1[j].begin(), a1[j].end()), a2f(a2[j].begin(), a2[j].end());
        da1[j] = putf(a1f); da2[j] = putf(a2f);
        dg[j] = a.alloc((uint64_t) T * R * 4);
        vk::fill_d((void*)(uintptr_t) dg[j], 0xFE, (uint64_t) T * R * 4, nullptr);
        ik2::k::loop_gate_mix((const float*) strata_vk_compat::wrap((vk::DevicePtr) dx[j]),
                              (const float*) strata_vk_compat::wrap((vk::DevicePtr) dm[j]),
                              (const float*) strata_vk_compat::wrap((vk::DevicePtr) da1[j]),
                              (const float*) strata_vk_compat::wrap((vk::DevicePtr) da2[j]),
                              T, C, R, eps, (float*) strata_vk_compat::wrap((vk::DevicePtr) dg[j]), nullptr);
        std::vector<float> gk((size_t) T * R);
        vk::copy_d2h(gk.data(), (void*)(uintptr_t) dg[j], (uint64_t) gk.size() * 4, nullptr);
        std::vector<float> ff((size_t) T * C), gf((size_t) T * C);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < C; ++c) {
                double f = 0, gn = 0;
                for (int r = 0; r < R; ++r) {
                    f += (double) Fg[j][(size_t) r * C + c] * gk[(size_t) t * R + r];
                    gn += (double) Gg[j][(size_t) r * C + c] * gk[(size_t) t * R + r];
                }
                ff[(size_t) t * C + c] = (float) f; gf[(size_t) t * C + c] = (float) gn;
            }
        df[j] = putf(ff); dgn[j] = putf(gf);
        vk::fill_d((void*)(uintptr_t) dy[j], 0, (uint64_t) T * C * 4, nullptr);
        ik2::k::loop_gate_blend((const float*) strata_vk_compat::wrap((vk::DevicePtr) dx[j]),
                                (const float*) strata_vk_compat::wrap((vk::DevicePtr) dm[j]),
                                (const float*) strata_vk_compat::wrap((vk::DevicePtr) df[j]),
                                (const float*) strata_vk_compat::wrap((vk::DevicePtr) dgn[j]),
                                (size_t) T * C,
                                (float*) strata_vk_compat::wrap((vk::DevicePtr) dy[j]), nullptr);
        std::vector<float> got((size_t) T * C);
        vk::copy_d2h(got.data(), (void*)(uintptr_t) dy[j], (uint64_t) got.size() * 4, nullptr);
        for (size_t i = 0; i < got.size(); ++i) check("mixblend", (size_t) j * got.size() + i, got[i], want[j][i]);
    }
    pass = worst_ratio < 1.0;
    std::printf("loop_gate_mix/blend T=%d n=%d: worst %.3f of bound (%s[%zu]) %s\n",
                T, n_gates, worst_ratio, worst_what, worst_at, pass ? "PASS" : "FAIL");
    reset_worst();
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "ik2_loop_gates_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "ik2_loop_gates_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }
    int bad = 0;
    bad += run_case(1, 2304, 64, 1);
    bad += run_case(8, 2304, 64, 3);
    std::printf("ik2_loop_gates_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
