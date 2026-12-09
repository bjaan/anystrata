// vulkan/src/poly/kernels/gr_down_qwen4_vk.cpp - Qwen4-35B-A3B down projection launcher
//
#include "strata/kernels/gr.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::kernels {
namespace {
#include "gr_down_qwen4.spv.h"

const vk::Kernel& pl_gr_down_qwen4() {
    static const vk::Kernel k =
        vk::kernel_load("gr_down_qwen4", gr_down_qwen4_spv, gr_down_qwen4_spv_len, 3, 16, 256, false);
    return k;
}
}  // namespace

void gr_down_qwen4(const uint16_t* xq, const uint16_t* w_down, float* lo,
                   int64_t hc_dim, int64_t hc_lr, int64_t hc, void* stream) {
    if (hc_dim <= 0 || hc_lr <= 0 || hc <= 0) return;
    (void) stream;
    
    const uint64_t xq_o = strata_vk_compat::off(xq);
    const uint64_t wdown_o = strata_vk_compat::off(w_down);
    const uint64_t lo_o = strata_vk_compat::off(lo);
    
    const uint64_t bufs[3] = {xq_o, wdown_o, lo_o};
    // xq and w_down are BF16 (2 bytes per element), lo is FP32 (4 bytes)
    const uint64_t sizes[3] = {
        (uint64_t) hc_dim * 2,           // xq: [hc_dim] BF16
        (uint64_t) hc_lr * hc_dim * 2,   // w_down: [hc_lr, hc_dim] BF16
        (uint64_t) hc_lr * 4             // lo: [hc_lr] FP32
    };
    
    const uint32_t groups = (uint32_t) hc_lr;  // One workgroup per output row
    const uint32_t pc[3] = {(uint32_t) hc_dim, (uint32_t) hc_lr, (uint32_t) hc};
    
    // Writes lo only
    vk::kernel_launch_sized_rw(pl_gr_down_qwen4(), groups, bufs, sizes, 1u << 2, 3, pc);
}

}  // namespace strata::kernels