// vulkan/src/ik2/kernels/experts_down_vk.cpp — the launcher for ik2::k::experts_down
// (src/ik2/ik2_kernels.cuh:193; the CUDA body experts_down_kernel + wrapper
// ik2_kernels.cu:5709-5715: one block-row per SLOT s — blob[s] + off_down, h row s, y row s).
//
// Same bring-up shape as experts_gate_up_swiglu_vk.cpp: dispatch the GROUP down kernel once
// per slot with ng=1, synthesizing orow[0] = s into the static scratch (the group kernel
// reads h row and writes y row through orow — CUDA's per-slot form is exactly orow[s]=s).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ik2::k {
namespace {
#include "ik2_experts_down_g.spv.h"

const strata::vk::Kernel& pl_ed() {
    static const strata::vk::Kernel k = strata::vk::kernel_load(
        "ik2_experts_down_g", ik2_experts_down_g_spv, ik2_experts_down_g_spv_len,
        4, 24, 128, true);
    return k;
}

size_t mv_row_bytes(int type, int K) {   // ik2_kernels.cu:3358
    if (type == 0) return (size_t) K * 4;
    const int bv = block_values(type), bb = (int) block_bytes(type);
    return (size_t) (K / bv) * bb;
}

uint64_t row_scratch() {
    static const uint64_t d = strata::vk::Arena::instance().alloc(kGroupMax * 4);
    return d;
}
}  // namespace

void experts_down(const uint8_t* const* blob, int S, int ty_down, size_t off_down, const uint16_t* h, int C, int F,
                  float* y, cudaStream_t s) {
    if (S <= 0) return;
    if (ty_down != kNVFP4 && ty_down != kQ8_0 && ty_down != 0)
        throw std::invalid_argument("experts_down: ggml type " + std::to_string(ty_down) +
                                    " off the scalar row_dot arm");
    (void) s;
    strata::vk::device_sync();
    std::vector<uint64_t> hb((size_t) S);
    strata::vk::copy_d2h(hb.data(), (void*)(uintptr_t) strata_vk_compat::off(blob), (uint64_t) S * 8, nullptr);
    const size_t rb_down = mv_row_bytes(ty_down, F);
    const uint64_t arena_used = strata::vk::Arena::instance().used();
    const uint64_t ho = strata_vk_compat::off(h), yo = strata_vk_compat::off(y);
    const uint64_t h_span = (uint64_t) S * F * 2;
    for (int sl = 0; sl < S; ++sl) {
        const uint64_t blob_o = hb[sl] - strata_vk_compat::kPtrBias + off_down;
        if (blob_o >= arena_used)
            throw std::runtime_error("experts_down: blob entry is not an arena offset (host-pinned/cold tier)");
        const uint64_t span = (uint64_t) C * rb_down;   // exact: byte_at never reads past the last byte
        if (blob_o + span > arena_used)
            throw std::runtime_error("experts_down: the down slice runs past the arena");
        strata::vk::copy_h2d((void*)(uintptr_t) row_scratch(), &sl, 4, nullptr);
        struct { uint32_t ng, C, F, ty_down, rb_down; } pc{1u, (uint32_t) C, (uint32_t) F,
                                                           (uint32_t) ty_down, (uint32_t) rb_down};
        const uint64_t bufs[4] = {blob_o, ho, row_scratch(), yo};
        const uint64_t sizes[4] = {span, h_span, 4, (uint64_t) (sl + 1) * C * 4};
        strata::vk::kernel_launch_sized_rw(pl_ed(), (int) ((C + 15) / 16), bufs, sizes, 1u << 3, 4, &pc);
    }
}

}  // namespace ik2::k
