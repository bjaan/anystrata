// vulkan/src/poly/kernels/gr_gate_qwen4_vk.cpp - Qwen4-35B-A3B gate kernel launcher
//
#include "strata/kernels/gr.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::kernels {
namespace {
#include "gr_gate_qwen4.spv.h"

const vk::Kernel& pl_gr_gate_qwen4() {
    static const vk::Kernel k =
        vk::kernel_load("gr_gate_qwen4", gr_gate_qwen4_spv, gr_gate_qwen4_spv_len, 4, 16, 256, false);
    return k;
}
}  // namespace

void gr_gate_qwen4(const uint16_t* lq, const uint16_t* w_up, const float* xn,
                   float* gated, int64_t hc_dim, int64_t hc_lr, void* stream) {
    if (hc_dim <= 0 || hc_lr <= 0) return;
    (void) stream;
    
    const uint64_t lq_o = strata_vk_compat::off(lq);
    const uint64_t wup_o = strata_vk_compat::off(w_up);
    const uint64_t xn_o = strata_vk_compat::off(xn);
    const uint64_t gated_o = strata_vk_compat::off(gated);
    
    const uint64_t bufs[4] = {lq_o, wup_o, xn_o, gated_o};
    // lq and w_up are BF16 (2 bytes per element), xn and gated are FP32 (4 bytes)
    const uint64_t sizes[4] = {
        (uint64_t) hc_lr * 2,           // lq: [hc_lr] BF16
        (uint64_t) hc_dim * hc_lr * 2,  // w_up: [hc_dim, hc_lr] BF16
        (uint64_t) hc_dim * 4,          // xn: [hc_dim] FP32
        (uint64_t) hc_dim * 4           // gated: [hc_dim] FP32
    };
    
    const uint32_t groups = (uint32_t) hc_dim;  // One workgroup per output row
    const uint32_t pc[2] = {(uint32_t) hc_dim, (uint32_t) hc_lr};
    
    // Writes gated only
    vk::kernel_launch_sized_rw(pl_gr_gate_qwen4(), groups, bufs, sizes, 1u << 3, 4, pc);
}

}  // namespace strata::kernels