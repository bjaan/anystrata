// vulkan/src/tests/ik2_rnn_vk_parity.cpp — ik2::k::rnn_inputs / rnn_gates (the drafter's
// RNN step). rnn_inputs is pure conversion + selection: BIT-EXACT vs the host (CUDA's
// f2bf_rn bit recipe, bf2f the exact widen). rnn_gates: the double fold at the family band
// 1e-6 + 2e-5*|want| (exp/tanh drift only; the gate's divide rides the f64 law).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata;

namespace {

uint16_t f2bf_rne(float f) {   // CUDA f2bf_rn (ik2_kernels.cu:3909)
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float bf2f(uint16_t b) { const uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; }

int run_inputs(int R, int C) {
    std::mt19937 rng(5000 + R * 31 + C);
    std::uniform_real_distribution<float> u(-8.0f, 8.0f);
    std::vector<float> state(R), hidden(C), f(C);
    for (auto& v : state) v = u(rng);
    for (auto& v : hidden) v = u(rng);
    for (auto& v : f) v = u(rng);
    const int rows = 4;
    std::vector<uint16_t> emb((size_t) rows * R);
    for (auto& v : emb) v = f2bf_rne(u(rng));
    const int prev = 2;
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t dst_ = ar.alloc((uint64_t) R * 4), demb = ar.alloc((uint64_t) emb.size() * 2),
                   dpv = ar.alloc(4), dhid = ar.alloc((uint64_t) C * 4), df = ar.alloc((uint64_t) C * 4),
                   dout = ar.alloc((uint64_t) (R + C) * 4);
    vk::copy_h2d((void*)(uintptr_t) dst_, state.data(), (uint64_t) R * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) demb, emb.data(), (uint64_t) emb.size() * 2, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dpv, &prev, 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dhid, hidden.data(), (uint64_t) C * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) df, f.data(), (uint64_t) C * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) dout, 0xFE, (uint64_t) (R + C) * 4, nullptr);
    ik2::k::rnn_inputs((const float*) strata_vk_compat::wrap((vk::DevicePtr) dst_),
                       (const uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) demb),
                       (const int*) strata_vk_compat::wrap((vk::DevicePtr) dpv),
                       (const float*) strata_vk_compat::wrap((vk::DevicePtr) dhid),
                       (const float*) strata_vk_compat::wrap((vk::DevicePtr) df),
                       R, C, (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dout), nullptr);
    std::vector<uint16_t> got((size_t) 2 * R + 2 * C);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dout, (uint64_t) got.size() * 2, nullptr);
    long long diffs = 0;
    int shown = 0;
    for (int i = 0; i < R; ++i) if (got[i] != f2bf_rne(state[i])) {
        ++diffs;
        if (shown++ < 3) std::printf("  seg0 i=%d got %04x want %04x (state %g)\n", i, got[i], f2bf_rne(state[i]), state[i]);
    }
    for (int i = 0; i < R; ++i) if (got[R + i] != emb[(size_t) prev * R + i]) {
        ++diffs;
        if (shown++ < 6) std::printf("  seg1 i=%d got %04x want %04x (emb[%d]=%04x row0=%04x)\n", i, got[R + i], emb[(size_t) prev * R + i], prev * R + i, emb[(size_t) prev * R + i], emb[i]);
    }
    for (int i = 0; i < C; ++i) if (got[2 * R + i] != f2bf_rne(hidden[i])) {
        ++diffs;
        if (shown++ < 9) std::printf("  seg2 i=%d got %04x want %04x\n", i, got[2 * R + i], f2bf_rne(hidden[i]));
    }
    for (int i = 0; i < C; ++i) if (got[2 * R + C + i] != f2bf_rne(f[i])) {
        ++diffs;
        if (shown++ < 12) std::printf("  seg3 i=%d got %04x want %04x\n", i, got[2 * R + C + i], f2bf_rne(f[i]));
    }
    std::printf("rnn_inputs R=%d C=%d (bit-exact): %s (%lld diffs)\n", R, C, diffs ? "FAIL" : "PASS", diffs);
    return diffs != 0;
}

int run_gates(int R) {
    std::mt19937 rng(5500 + R);
    std::uniform_real_distribution<float> u(-6.0f, 6.0f);
    std::vector<float> proj(3 * R), bias(3 * R), state0(R), lat_host(R);
    for (auto& v : proj) v = u(rng);
    for (auto& v : bias) v = u(rng);
    for (auto& v : state0) v = u(rng);
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t dpj = ar.alloc((uint64_t) 3 * R * 4), dbi = ar.alloc((uint64_t) 3 * R * 4),
                   dst_ = ar.alloc((uint64_t) R * 4), dla = ar.alloc((uint64_t) R * 4);
    vk::copy_h2d((void*)(uintptr_t) dpj, proj.data(), (uint64_t) 3 * R * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dbi, bias.data(), (uint64_t) 3 * R * 4, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dst_, state0.data(), (uint64_t) R * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) dla, 0xFE, (uint64_t) R * 4, nullptr);
    ik2::k::rnn_gates((const float*) strata_vk_compat::wrap((vk::DevicePtr) dpj),
                      (const float*) strata_vk_compat::wrap((vk::DevicePtr) dbi), R,
                      (float*) strata_vk_compat::wrap((vk::DevicePtr) dst_),
                      (float*) strata_vk_compat::wrap((vk::DevicePtr) dla), nullptr);
    std::vector<float> st(R), la(R);
    vk::copy_d2h(st.data(), (void*)(uintptr_t) dst_, (uint64_t) R * 4, nullptr);
    vk::copy_d2h(la.data(), (void*)(uintptr_t) dla, (uint64_t) R * 4, nullptr);
    double worst = 0; size_t at = 0;
    for (int i = 0; i < R; ++i) {
        const double gr = proj[i] + bias[i], cr = proj[R + i] + bias[R + i], orw = proj[2 * R + i] + bias[2 * R + i];
        const double gate = 1.0 / (1.0 + std::exp(-gr));
        const double want = gate * state0[i] + (1.0 - gate) * std::tanh(cr);
        const double wantl = std::tanh(orw);
        const double e1 = std::fabs(st[i] - want) / (1e-6 + 2e-5 * std::fabs(want));
        const double e2 = std::fabs(la[i] - wantl) / (1e-6 + 2e-5 * std::fabs(wantl));
        if (e1 > worst) { worst = e1; at = (size_t) i; }
        if (e2 > worst) { worst = e2; at = (size_t) i; }
    }
    std::printf("rnn_gates R=%d: worst %.3g of band %s (at %zu)\n", R, worst, worst > 1.0 ? "FAIL" : "PASS", at);
    return worst > 1.0;
}

}  // namespace

int main() {
    int bad = 0;
    bad += run_inputs(256, 2304);   // the drafter's R; the model's C
    bad += run_inputs(64, 128);
    bad += run_gates(256);
    bad += run_gates(2048);
    std::printf("ik2_rnn_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
