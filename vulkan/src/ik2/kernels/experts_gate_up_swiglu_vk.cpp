// vulkan/src/ik2/kernels/experts_gate_up_swiglu_vk.cpp — the launcher for
// ik2::k::experts_gate_up_swiglu (src/ik2/ik2_kernels.cuh:187; the CUDA body
// experts_gate_up_swiglu_kernel + wrapper ik2_kernels.cu:5724-5732: one block-row per SLOT s
// — blob[s], x row tok[s], scales sg[s]/su[s], h row s).
//
// Bring-up shape: dispatch the GROUP kernel once per slot with ng=1 — the group kernel's
// orow indirection covers CUDA's "h row = slot" when the launcher synthesizes orow[0] = s
// into a static scratch (one 4-byte staged h2d per dispatch; the grouped single-launch over
// all slots is the perf pass, the same road already walked for the _g entry). Spans and
// table resolution follow the _g launcher's laws (drain-then-read, arena-offset blobs,
// valid-slot maxima, +4 splice pad).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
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

size_t mv_row_bytes(int type, int K) {   // ik2_kernels.cu:3358
    if (type == 0) return (size_t) K * 4;
    const int bv = block_values(type), bb = (int) block_bytes(type);
    return (size_t) (K / bv) * bb;
}

uint64_t row_scratch() {   // the synthesized orow[0] = s (static: CUDA's global lifetime)
    static const uint64_t d = strata::vk::Arena::instance().alloc(kGroupMax * 4);
    return d;
}
}  // namespace

void experts_gate_up_swiglu(const uint8_t* const* blob, const int* tok, int S, int ty_gate, int ty_up, size_t eb0,
                            const float* x, int C, int F, const float* sg, const float* su, float gcap, float ucap,
                            uint16_t* h, cudaStream_t s) {
    if (S <= 0) return;
    for (int ty : {ty_gate, ty_up})
        if (ty != kNVFP4 && ty != kQ8_0 && ty != 0)
            throw std::invalid_argument("experts_gate_up_swiglu: ggml type " + std::to_string(ty) +
                                        " off the scalar row_dot arm");
    (void) s;
    strata::vk::device_sync();
    std::vector<uint64_t> hb((size_t) S);
    strata::vk::copy_d2h(hb.data(), (void*)(uintptr_t) strata_vk_compat::off(blob), (uint64_t) S * 8, nullptr);
    std::vector<int> htok((size_t) S);
    strata::vk::copy_d2h(htok.data(), (void*)(uintptr_t) strata_vk_compat::off(tok), (uint64_t) S * 4, nullptr);

    const size_t rb_gate = mv_row_bytes(ty_gate, C), rb_up = mv_row_bytes(ty_up, C);
    const uint64_t arena_used = strata::vk::Arena::instance().used();
    const uint64_t xo = strata_vk_compat::off(x), ho = strata_vk_compat::off(h);
    const uint64_t toko = strata_vk_compat::off(tok);
    uint32_t max_tok = 0;
    for (int i = 0; i < S; ++i) if ((uint32_t) htok[i] > max_tok) max_tok = (uint32_t) htok[i];
    const uint64_t x_span = ((uint64_t) max_tok + 1) * C * 4;
    for (int sl = 0; sl < S; ++sl) {
        const uint64_t blob_o = hb[sl] - strata_vk_compat::kPtrBias;
        if (blob_o >= arena_used)
            throw std::runtime_error("experts_gate_up_swiglu: blob entry is not an arena offset (host-pinned/cold tier)");
        const uint64_t span = eb0 + (uint64_t) F * rb_up + 4;
        if (blob_o + span > arena_used)
            throw std::runtime_error("experts_gate_up_swiglu: the expert slot span runs past the arena");
        // orow[0] = sl (the CUDA kernel's h row is the slot): one int into the static scratch
        strata::vk::copy_h2d((void*)(uintptr_t) row_scratch(), &sl, 4, nullptr);
        struct { uint32_t ng, C, F, ty_gate, ty_up, eb0, rb_gate, rb_up, has_sg, has_su; float gcap, ucap; } pc{
            1u, (uint32_t) C, (uint32_t) F, (uint32_t) ty_gate, (uint32_t) ty_up,
            (uint32_t) eb0, (uint32_t) rb_gate, (uint32_t) rb_up,
            (uint32_t) (sg ? 1 : 0), (uint32_t) (su ? 1 : 0), gcap, ucap};
        const uint64_t bufs[7] = {blob_o, xo, toko + (uint64_t) sl * 4, row_scratch(),
                                  sg ? strata_vk_compat::off(sg) : blob_o,
                                  su ? strata_vk_compat::off(su) : blob_o, ho};
        const uint64_t sizes[7] = {span, x_span, 4, 4,
                                   sg ? (uint64_t) (sl + 1) * 4 : 4, su ? (uint64_t) (sl + 1) * 4 : 4,
                                   ((uint64_t) sl + 1) * F * 2};
        strata::vk::kernel_launch_sized_rw(pl_egus(), (int) ((F + 7) / 8), bufs, sizes, 1u << 6, 7, &pc);
    }
}

}  // namespace ik2::k
