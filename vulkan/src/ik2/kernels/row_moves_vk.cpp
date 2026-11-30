// vulkan/src/ik2/kernels/row_moves_vk.cpp — the hand-written launchers behind main_vk.cpp's
// forwarded traps (migrate_ik2.py's PORTED set): gather_f16_16_kernel, scatter_add_rows_kernel
// and combine_prefill_groups of src/ik2/ik2_main.cu:1399/1410/1831 — the prefill fast path's
// row moves (the fused-qkv gather, the expert-output scatter-add, the group combine).
// The two dual-view bindings (SRC f32|f16, DST f32|f16) bind the same arena offset for the
// used view and a size-4 dummy of it for the unused one (positional bindings; the kernel
// reads only the shape's view).
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace {
#include "ik2_row_moves.spv.h"

const strata::vk::Kernel& pl_row_moves() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_row_moves", ik2_row_moves_spv,
                                                                ik2_row_moves_spv_len, 6, 24, 256, false);
    return k;
}

void launch(uint32_t shape, uint32_t n, uint32_t C, uint32_t K, uint32_t ld,
            const void* src, const int* idx, const float* wr, void* dst, uint32_t rw_dst) {
    const uint64_t src_o = strata_vk_compat::off((void*) src), dst_o = strata_vk_compat::off(dst);
    const uint64_t bufs[6] = {src_o, src_o, strata_vk_compat::off((void*) idx),
                              wr ? strata_vk_compat::off((void*) wr) : src_o, dst_o, dst_o};
    // sizes: the view the shape uses gets its real span; the other view of the SAME buffer
    // carries the same span (both bound); unused bindings are 4-byte dummies.
    const uint64_t src_sz = (shape == 0u) ? (uint64_t) n * C * 2 : (uint64_t) n * C * 4;
    const uint64_t dst_sz = (shape == 0u) ? (uint64_t) n * C * 2 : (uint64_t) n * C * 4;
    const uint64_t sizes[6] = {src_sz, src_sz, (uint64_t) (shape == 2u ? n * K : n) * 4,
                               wr ? (shape == 1u ? (uint64_t) n * 4 : (shape == 2u ? (uint64_t) (n * K + 1) * 4 : 4)) : 4,
                               dst_sz, dst_sz};
    const uint32_t pc[5]{shape, n, C, K, ld};
    strata::vk::kernel_launch_sized_rw(pl_row_moves(), (int) n, bufs, sizes, rw_dst, 6, pc);
}
}  // namespace

extern "C" void ik2vk_gather_f16_16_kernel(const uint16_t* x16, const int* idx, int n, int C, uint16_t* y16) {
    if (n <= 0) return;
    launch(0u, (uint32_t) n, (uint32_t) C, 0u, 0u, x16, idx, nullptr, y16, 1u << 5);   // DST_16 written
}

extern "C" void ik2vk_scatter_add_rows_kernel(int n, const float* y, const int* idx, const float* wr, int C,
                                              float* out, int ld) {   // n: the CUDA grid width (cnt_e)
    if (n <= 0) return;
    launch(1u, (uint32_t) n, (uint32_t) C, 0u, (uint32_t) ld, y, idx, wr, out, 1u << 4);   // DST_F32 written
}

extern "C" void ik2vk_combine_prefill_groups(int n, const float* y, const int* rows, const float* weights, int C,
                                             int K, float* out) {   // n: the CUDA grid width (T tokens)
    if (n <= 0) return;
    launch(2u, (uint32_t) n, (uint32_t) C, (uint32_t) K, 0u, y, rows, weights, out, 1u << 4);
}
