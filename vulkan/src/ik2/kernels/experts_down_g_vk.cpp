// vulkan/src/ik2/kernels/experts_down_g_vk.cpp — the launcher for ik2::k::experts_down_g
// (src/ik2/ik2_kernels.cuh:199; the CUDA body ik2_kernels.cu:3471-3485 + the wrapper's
// pointer-table resolution). Same group-per-dispatch shape as the gate/up launcher: drain,
// read the blob/n/row tables host-side, bind each group's down slice (blob[g] + off_down)
// as buffer 0, launch. Spans computed over the VALID slots only (the stale-tail lesson).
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
}  // namespace

void experts_down_g(const uint8_t* const* blob, const int* n, const int* row, int G, int ty_down,
                    size_t off_down, const uint16_t* h, int C, int F, float* y, cudaStream_t s) {
    if (G <= 0) return;
    if (ty_down != kNVFP4 && ty_down != kQ8_0 && ty_down != 0)
        throw std::invalid_argument("experts_down_g: ggml type " + std::to_string(ty_down) +
                                    " off the scalar row_dot arm (port the K-quant register lanes)");
    (void) s;
    strata::vk::device_sync();
    std::vector<int> hn((size_t) G);
    strata::vk::copy_d2h(hn.data(), (void*)(uintptr_t) strata_vk_compat::off(n), (uint64_t) G * 4, nullptr);
    std::vector<uint64_t> hb((size_t) G);
    strata::vk::copy_d2h(hb.data(), (void*)(uintptr_t) strata_vk_compat::off(blob), (uint64_t) G * 8, nullptr);
    std::vector<int> hrow((size_t) G * kGroupMax);
    strata::vk::copy_d2h(hrow.data(), (void*)(uintptr_t) strata_vk_compat::off(row), (uint64_t) G * kGroupMax * 4, nullptr);
    uint32_t max_orow = 0;
    for (int g = 0; g < G; ++g)
        for (int t = 0; t < hn[g] && t < kGroupMax; ++t) {
            const uint32_t orow = (uint32_t) hrow[(size_t) g * kGroupMax + t];
            if (orow > max_orow) max_orow = orow;
        }
    const size_t rb_down = mv_row_bytes(ty_down, F);
    const uint64_t arena_used = strata::vk::Arena::instance().used();
    const uint64_t ho = strata_vk_compat::off(h), yo = strata_vk_compat::off(y);
    const uint64_t rowo = strata_vk_compat::off(row);
    const uint64_t h_span = ((uint64_t) max_orow + 1) * F * 2;
    for (int g = 0; g < G; ++g) {
        const int ng = hn[g];
        if (ng <= 0) continue;
        const uint64_t blob_o = hb[g] - strata_vk_compat::kPtrBias + off_down;
        if (blob_o >= arena_used)
            throw std::runtime_error("experts_down_g: blob entry is not an arena offset (host-pinned/cold tier)");
        const uint64_t span = (uint64_t) C * rb_down + 4;   // +4: the splice-read word past the last row
        if (blob_o + span > arena_used)
            throw std::runtime_error("experts_down_g: the down slice runs past the arena");
        uint64_t y_hi = 0;
        for (int t = 0; t < ng; ++t) {
            const uint64_t e = ((uint64_t) (uint32_t) hrow[(size_t) g * kGroupMax + t] * C + C) * 4;
            if (e > y_hi) y_hi = e;
        }
        struct { uint32_t ng, C, F, ty_down, rb_down; } pc{(uint32_t) ng, (uint32_t) C, (uint32_t) F,
                                                           (uint32_t) ty_down, (uint32_t) rb_down};
        const uint64_t bufs[4] = {blob_o, ho, rowo + (uint64_t) g * kGroupMax * 4, yo};
        const uint64_t sizes[4] = {span, h_span, kGroupMax * 4, y_hi};
        strata::vk::kernel_launch_sized_rw(pl_ed(), (int) ((C + 15) / 16), bufs, sizes, 1u << 3, 4, &pc);
    }
}

}  // namespace ik2::k
