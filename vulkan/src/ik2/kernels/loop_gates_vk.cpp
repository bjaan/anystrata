// vulkan/src/ik2/kernels/loop_gates_vk.cpp — the launchers for ik2::k::loop_gates /
// loop_gate / loop_gate_mix / loop_gate_blend (src/ik2/ik2_kernels.cuh:153-161; the CUDA
// wrappers ik2_kernels.cu:5392-5463). Unlike the expert blob tables, LoopGate arrives as a
// HOST struct of arena-resident pointers (the engine builds gt[3] on its stack) — no
// table resolution needed, the pointers convert straight to offsets. The compact rule is
// CUDA's own (:5398): all three gates' D/F/G compact pointers set, or f32 for everyone.
// sc (the dots' output / the apply's input) rides the engine's W.lp_g buffer.
//
// The dots grid (R, n, T) x 128 and the apply grid (ceil(C/256), n, T) x 256 flatten the
// same way the .comps split them (x-fastest, CUDA's dim3 order).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {
#include "ik2_loop_dots.spv.h"
#include "ik2_loop_apply.spv.h"
#include "ik2_loop_mix_blend.spv.h"

const strata::vk::Kernel& pl_dots() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_loop_dots", ik2_loop_dots_spv,
                                                                ik2_loop_dots_spv_len, 10, 20, 128, true);
    return k;
}
const strata::vk::Kernel& pl_apply() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_loop_apply", ik2_loop_apply_spv,
                                                                ik2_loop_apply_spv_len, 16, 28, 256, false);
    return k;
}
const strata::vk::Kernel& pl_mixblend() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_loop_mix_blend", ik2_loop_mix_blend_spv,
                                                                ik2_loop_mix_blend_spv_len, 8, 20, 256, false);
    return k;
}
}  // namespace

void loop_gates(const LoopGate* gt, int n, int T, int C, int R, float eps, float* sc, cudaStream_t s) {
    if (T <= 0 || n <= 0) return;
    if (n > 3 || R > 128 || T > 65535)
        throw std::runtime_error("ik2::k::loop_gates: " + std::to_string(n) + " gates, rank " +
                                 std::to_string(R) + ", " + std::to_string(T) + " tokens (CUDA aborts too)");
    (void) s;
    bool compact = true;
    for (int j = 0; j < n; ++j)
        compact = compact && gt[j].compact[0] && gt[j].compact[1] && gt[j].compact[2];
    // gather the gate pointers (dummies for absent gates: the kernels index j < n only)
    uint64_t x[3], m[3], D[3], F[3], G[3], y[3];
    for (int j = 0; j < 3; ++j) {
        const LoopGate& g = j < n ? gt[j] : gt[0];
        x[j] = strata_vk_compat::off((void*) g.x);
        m[j] = strata_vk_compat::off((void*) g.m);
        D[j] = strata_vk_compat::off((void*) (compact ? (const void*) g.compact[0] : g.D));
        F[j] = strata_vk_compat::off((void*) (compact ? (const void*) g.compact[1] : g.F));
        G[j] = strata_vk_compat::off((void*) (compact ? (const void*) g.compact[2] : g.G));
        y[j] = strata_vk_compat::off((void*) g.y);
    }
    const uint64_t so = strata_vk_compat::off(sc);
    const uint64_t row_sz = (uint64_t) T * C * 4;         // an x/m/y row block
    const uint64_t d_sz = compact ? (uint64_t) R * 2 * C * 2 : (uint64_t) R * 2 * C * 4;
    const uint64_t fg_sz = compact ? (uint64_t) R * C * 2 : (uint64_t) R * C * 4;
    const uint64_t sc_sz = (uint64_t) n * T * (2 * R + 2) * 4;
    // a slot j < n gets its real span; the dummies (j >= n) reuse gate 0's pointer with a
    // 4-byte span (never indexed: the kernels loop j < n)
    auto szj = [&](uint64_t real) { return real; };   // (documentation: gate-0 spans below are real, 1/2 dummies)
    {   // dots
        const uint64_t bufs[10] = {x[0], x[1], x[2], m[0], m[1], m[2], D[0], D[1], D[2], so};
        const uint64_t sizes[10] = {row_sz, n > 1 ? row_sz : 4, n > 2 ? row_sz : 4,
                                    row_sz, n > 1 ? row_sz : 4, n > 2 ? row_sz : 4,
                                    d_sz, n > 1 ? d_sz : 4, n > 2 ? d_sz : 4, sc_sz};
        struct { uint32_t T, C, R, n, compact; } pc{(uint32_t) T, (uint32_t) C, (uint32_t) R, (uint32_t) n, (uint32_t) (compact ? 1 : 0)};
        strata::vk::kernel_launch_sized_rw(pl_dots(), R * n * T, bufs, sizes, 1u << 9, 10, &pc);
    }
    {   // apply
        const uint32_t gx = (uint32_t) ((C + 255) / 256);
        const uint64_t bufs[16] = {x[0], x[1], x[2], m[0], m[1], m[2], F[0], F[1], F[2],
                                   G[0], G[1], G[2], y[0], y[1], y[2], so};
        const uint64_t sizes[16] = {row_sz, n > 1 ? row_sz : 4, n > 2 ? row_sz : 4,
                                    row_sz, n > 1 ? row_sz : 4, n > 2 ? row_sz : 4,
                                    fg_sz, n > 1 ? fg_sz : 4, n > 2 ? fg_sz : 4,
                                    fg_sz, n > 1 ? fg_sz : 4, n > 2 ? fg_sz : 4,
                                    row_sz, n > 1 ? row_sz : 4, n > 2 ? row_sz : 4, sc_sz};
        struct { uint32_t C, R, n, T, gx, compact; float eps; } pc{
            (uint32_t) C, (uint32_t) R, (uint32_t) n, (uint32_t) T, gx, (uint32_t) (compact ? 1 : 0), eps};
        uint32_t rw = 1u << 12;   // Y0 written
        if (n > 1) rw |= 1u << 13;
        if (n > 2) rw |= 1u << 14;
        strata::vk::kernel_launch_sized_rw(pl_apply(), (int)(gx * n * (uint64_t) T), bufs, sizes, rw, 16, &pc);
    }
}

void loop_gate(const float* x, const float* m, const float* D, const float* F, const float* G, int T, int C, int R,
               float eps, float* sc, float* y, cudaStream_t s) {
    const LoopGate g{x, m, D, F, G, y};
    loop_gates(&g, 1, T, C, R, eps, sc, s);
}

void loop_gate_mix(const float* x, const float* m, const float* a1, const float* a2, int T, int C, int R, float eps,
                   float* g, cudaStream_t s) {
    if (T <= 0) return;
    if (R > 256) throw std::runtime_error("ik2::k::loop_gate_mix: rank " + std::to_string(R) + " (CUDA aborts too)");
    (void) s;
    const uint64_t bufs[8] = {strata_vk_compat::off(x), strata_vk_compat::off(m), strata_vk_compat::off(a1),
                              strata_vk_compat::off(a2), strata_vk_compat::off(g), strata_vk_compat::off(x),
                              strata_vk_compat::off(x), strata_vk_compat::off(x)};
    const uint64_t row_sz = (uint64_t) T * C * 4, tr_sz = (uint64_t) T * R * 4;
    const uint64_t sizes[8] = {row_sz, row_sz, tr_sz, tr_sz, tr_sz, 4, 4, 4};
    struct { uint32_t arm, C, R, n; float eps; } pc{0u, (uint32_t) C, (uint32_t) R, (uint32_t) T, eps};
    strata::vk::kernel_launch_sized_rw(pl_mixblend(), T, bufs, sizes, 1u << 4, 8, &pc);
}

void loop_gate_blend(const float* x, const float* m, const float* f, const float* gn, size_t n, float* y,
                     cudaStream_t s) {
    if (!n) return;
    (void) s;
    const uint64_t bufs[8] = {strata_vk_compat::off(x), strata_vk_compat::off(m), strata_vk_compat::off(f),
                              strata_vk_compat::off(gn), strata_vk_compat::off(x),  // G dummy (unused on blend)
                              strata_vk_compat::off(f), strata_vk_compat::off(gn),
                              strata_vk_compat::off(y)};
    const uint64_t sz = n * 4;
    const uint64_t sizes[8] = {sz, sz, sz, sz, 4, sz, sz, sz};
    struct { uint32_t arm, C, R, n; float eps; } pc{1u, 0u, 0u, (uint32_t) n, 0.0f};
    strata::vk::kernel_launch_sized_rw(pl_mixblend(), (int) ((n + 255) / 256), bufs, sizes, 1u << 7, 8, &pc);
}

}  // namespace ik2::k
