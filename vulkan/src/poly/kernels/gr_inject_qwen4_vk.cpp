// vulkan/src/poly/kernels/gr_inject_qwen4_vk.cpp - Qwen4-35B-A3B inject projection launcher
//
#include "strata/kernels/gr.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::kernels {
namespace {
#include "gr_inject_qwen4.spv.h"

const vk::Kernel& pl_gr_inject_qwen4() {
    static const vk::Kernel k =
        vk::kernel_load("gr_inject_qwen4", gr_inject_qwen4_spv, gr_inject_qwen4_spv_len, 3, 12, 256, false);
    return k;
}
}  // namespace

void gr_inject_qwen4(const uint16_t* xq, const uint16_t* w_inject, float* inject,
                     int64_t hc_dim, int64_t hc, void* stream) {
    if (hc_dim <= 0 || hc <= 0) return;
    (void) stream;
    
    const uint64_t xq_o = strata_vk_compat::off(xq);
    const uint64_t winject_o = strata_vk_compat::off(w_inject);
    const uint64_t inject_o = strata_vk_compat::off(inject);
    
    const uint64_t bufs[3] = {xq_o, winject_o, inject_o};
    // xq and w_inject are BF16 (2 bytes per element), inject is FP32 (4 bytes)
    const uint64_t sizes[3] = {
        (uint64_t) hc_dim * 2,           // xq: [hc_dim] BF16
        (uint64_t) hc * hc_dim * 2,      // w_inject: [hc, hc_dim] BF16
        (uint64_t) hc * 4                // inject: [hc] FP32
    };
    
    const uint32_t groups = (uint32_t) hc;  // One workgroup per output stream
    const uint32_t pc[2] = {(uint32_t) hc_dim, (uint32_t) hc};
    
    // Writes inject only
    vk::kernel_launch_sized_rw(pl_gr_inject_qwen4(), groups, bufs, sizes, 1u << 2, 3, pc);
}

}  // namespace strata::kernels