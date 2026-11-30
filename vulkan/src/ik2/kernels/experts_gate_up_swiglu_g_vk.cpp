// vulkan/src/ik2/kernels/experts_gate_up_swiglu_g_vk.cpp — the launcher for
// ik2::k::experts_gate_up_swiglu_g (src/ik2/ik2_kernels.cuh:221; the CUDA body
// experts_gate_up_swiglu_g_kernel ik2_kernels.cu:3448-3469 + run<ng> :3381-3410).
//
// The blob table is a DEVICE array of u64 expert pointers. On this backend those values are
// arena offsets + kPtrBias (ik2's dalloc lands on the arena — the compat allocation
// contract), so the launcher resolves it host-side through the staged d2h lane (one submit
// boundary: the doorbell law — host reads see device bytes only after a drain) and launches
// ONE GROUP PER DISPATCH with that group's blob bound as buffer 0 (positional bindings;
// GLSL has no u64 deref). The single-launch grouped form (u32 offset table + slots) is the
// known perf pass after first token — poly's slots-fusion history.
//
// Spans: the pool hands out one contiguous slot per expert (vmm.cpp's piece-aligned law),
// so the blob span is exact; the token rows x and the scale rows sg/su are engine arrays the
// kernel indexes loosely — bound at the arena's used() ceiling (a span inside mapped pieces,
// never straddling: the runtime's piece check stays honest, and an unported over-read would
// fault the check, not the results).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ik2::k {
namespace {
#include "ik2_experts_gate_up_swiglu_g.spv.h"

const strata::vk::Kernel& pl_egus() {
    static const strata::vk::Kernel k = strata::vk::kernel_load(
        "ik2_experts_gate_up_swiglu_g", ik2_experts_gate_up_swiglu_g_spv,
        ik2_experts_gate_up_swiglu_g_spv_len, 7, 48, 128, true);
    return k;
}

size_t mv_row_bytes(int type, int K) {   // ik2_kernels.cu:3358 (the row stride the CUDA launcher passes)
    if (type == 0) return (size_t) K * 4;
    const int bv = block_values(type), bb = (int) block_bytes(type);
    return (size_t) (K / bv) * bb;
}
}  // namespace

void experts_gate_up_swiglu_g(const uint8_t* const* blob, const int* n, const int* tok, const int* row, int G,
                              int ty_gate, int ty_up, size_t eb0, const float* x, int C, int F, const float* sg,
                              const float* su, float gcap, float ucap, uint16_t* h, cudaStream_t s,
                              const uint16_t* input16) {
    if (G <= 0) return;
    for (int ty : {ty_gate, ty_up})
        if (ty != kNVFP4 && ty != kQ8_0 && ty != 0)
            throw std::invalid_argument("experts_gate_up_swiglu_g: ggml type " + std::to_string(ty) +
                                        " off the scalar row_dot arm (port the K-quant register lanes)");
    if (input16) { /* CUDA's grouped-mma path only: the fallback reads x as f32, as here */ }
    (void) s;   // one queue

    // Drain, then read the group table host-side (the doorbell law: after a submit boundary).
    strata::vk::device_sync();
    std::vector<int> hn((size_t) G);
    strata::vk::copy_d2h(hn.data(), (void*)(uintptr_t) strata_vk_compat::off(n), (uint64_t) G * 4, nullptr);
    std::vector<uint64_t> hb((size_t) G);
    strata::vk::copy_d2h(hb.data(), (void*)(uintptr_t) strata_vk_compat::off(blob), (uint64_t) G * 8, nullptr);
    std::vector<int> hrow((size_t) G * kGroupMax), htok((size_t) G * kGroupMax);
    strata::vk::copy_d2h(hrow.data(), (void*)(uintptr_t) strata_vk_compat::off(row), (uint64_t) G * kGroupMax * 4, nullptr);
    strata::vk::copy_d2h(htok.data(), (void*)(uintptr_t) strata_vk_compat::off(tok), (uint64_t) G * kGroupMax * 4, nullptr);
    // exact spans: the kernel reads x rows tok[t]*C..+C and sg/su rows orow (the h-row index).
    // ONLY the slots t < n[g] are initialized device memory — the rest is stale arena bytes,
    // and maxing over them inflates the span past every piece (measured: a 39 TB x_span).
    uint32_t max_tok = 0, max_orow = 0;
    for (int g = 0; g < G; ++g)
        for (int t = 0; t < hn[g] && t < kGroupMax; ++t) {
            const uint32_t tk = (uint32_t) htok[(size_t) g * kGroupMax + t];
            const uint32_t or_ = (uint32_t) hrow[(size_t) g * kGroupMax + t];
            if (tk > max_tok) max_tok = tk;
            if (or_ > max_orow) max_orow = or_;
        }

    const size_t rb_gate = mv_row_bytes(ty_gate, C), rb_up = mv_row_bytes(ty_up, C);
    const uint64_t arena_used = strata::vk::Arena::instance().used();
    const uint64_t xo = strata_vk_compat::off(x), ho = strata_vk_compat::off(h);
    const uint64_t toko = strata_vk_compat::off(tok), rowo = strata_vk_compat::off(row);
    const uint64_t x_span = ((uint64_t) max_tok + 1) * C * 4;
    for (int g = 0; g < G; ++g) {
        const int ng = hn[g];
        if (ng <= 0) continue;                                    // CUDA early-outs in-kernel
        if (ng > kGroupMax)
            throw std::runtime_error("experts_gate_up_swiglu_g: group " + std::to_string(g) + " holds " +
                                     std::to_string(ng) + " tokens (kGroupMax = 8)");
        const uint64_t blob_o = hb[g] - strata_vk_compat::kPtrBias;   // the table held wrapped pointers
        if (blob_o >= arena_used)
            throw std::runtime_error("experts_gate_up_swiglu_g: blob entry is not an arena offset (host-pinned/cold tier: port the staged lane)");
        const uint64_t span = eb0 + (uint64_t) F * rb_up + 4;   // +4: the splice-read may touch one word past the last row
        if (blob_o + span > arena_used)
            throw std::runtime_error("experts_gate_up_swiglu_g: the expert slot span runs past the arena (pool layout changed)");
        uint64_t h_hi = ho;   // h bytes written by this group: max orow * F * 2 + r
        for (int t = 0; t < ng; ++t) {
            const uint64_t e = ho + ((uint64_t) (uint32_t) hrow[(size_t) g * kGroupMax + t] * F + F) * 2;
            if (e > h_hi) h_hi = e;
        }
        struct { uint32_t ng, C, F, ty_gate, ty_up, eb0, rb_gate, rb_up, has_sg, has_su; float gcap, ucap; } pc{
            (uint32_t) ng, (uint32_t) C, (uint32_t) F, (uint32_t) ty_gate, (uint32_t) ty_up,
            (uint32_t) eb0, (uint32_t) rb_gate, (uint32_t) rb_up,
            (uint32_t) (sg ? 1 : 0), (uint32_t) (su ? 1 : 0), gcap, ucap};
        const uint64_t bufs[7] = {blob_o, xo, toko + (uint64_t) g * kGroupMax * 4, rowo + (uint64_t) g * kGroupMax * 4,
                                  sg ? strata_vk_compat::off(sg) : blob_o, su ? strata_vk_compat::off(su) : blob_o, ho};
        const uint64_t scale_span = ((uint64_t) max_orow + 1) * 4;
        const uint64_t sizes[7] = {span, x_span, kGroupMax * 4, kGroupMax * 4,
                                   sg ? scale_span : 4, su ? scale_span : 4, h_hi - ho};
        strata::vk::kernel_launch_sized_rw(pl_egus(), (int) ((F + 7) / 8), bufs, sizes, 1u << 6, 7, &pc);
    }
}

}  // namespace ik2::k
