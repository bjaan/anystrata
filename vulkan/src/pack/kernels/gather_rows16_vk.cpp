// vulkan/src/pack/kernels/gather_rows16_vk.cpp — the Vulkan launcher for strata::prefill::gather_rows16
// (the CUDA body is src/prefill/kernels.cu:1933 gather_rows16_kernel, launched at :2614).
//
// blocks_for(n * (width/8)) sizes the grid exactly — no cap, no grid-stride loop.  width must be a
// multiple of 8: CUDA's `width / 8` truncates and silently drops a partial trailing group, which this
// reproduces rather than fixing.
//
// The caller (prefill.cpp:3834) passes N = 2560, Flash-Next's n_embd hardcoded at :129; Qwen4 uses 2048.
// The kernel takes width as a parameter, so it is not itself bound to that — the call site is.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "gather_rows16.spv.h"

const vk::Kernel& pl_gather_rows16() {
    static const vk::Kernel k =
        vk::kernel_load("gather_rows16", gather_rows16_spv, gather_rows16_spv_len, 3, 12, 256, false);
    return k;
}
}  // namespace

void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width,
                   void* stream) {
    if (n <= 0) return;
    (void) stream;
    const int64_t per = width / 8;   // row width in uint4 units; truncates as CUDA's does
    if (per <= 0) return;
    const uint64_t xo = strata_vk_compat::off(x16), so = strata_vk_compat::off(src), do_ = strata_vk_compat::off(dst16);
    const uint64_t bufs[3] = {xo, so, do_};
    // X and DST are bound as uints: eight f16 per uint4 = four uints per group.
    const uint64_t sizes[3] = {(uint64_t) n * (uint64_t) width * 2, (uint64_t) n * 4,
                               (uint64_t) n * (uint64_t) width * 2};
    const int64_t total = n * per;
    const uint32_t groups = (uint32_t) ((total + 255) / 256);
    const uint32_t pc[2] = {(uint32_t) n, (uint32_t) per};
    vk::kernel_launch_sized_rw(pl_gather_rows16(), groups, bufs, sizes, 1u << 2, 3, pc);   // writes DST only
}

}  // namespace strata::prefill
