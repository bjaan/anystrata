// vulkan/src/pack/kernels/to_f16_vk.cpp — the Vulkan launcher for strata::prefill::to_f16
// (include/strata/prefill/kernels.hpp; the CUDA body is src/prefill/kernels.cu:2083 to_f16_kernel,
// launched at :2357).
//
// The CUDA launcher caps the grid at 4096 blocks: (n+255)/256 clamped to 4096.  That cap is what makes
// the kernel a GRID-STRIDE loop rather than one element per invocation, so the group count and the
// stride are both reproduced here — passing a different stride would change which thread sees which
// element, and while f16 rounding is per-element (so the output would still match), the contract the
// parity test pins is the launch shape as much as the arithmetic.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "to_f16.spv.h"

const vk::Kernel& pl_to_f16() {
    static const vk::Kernel k = vk::kernel_load("to_f16", to_f16_spv, to_f16_spv_len, 2, 12, 256, false);
    return k;
}
}  // namespace

void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    (void) stream;
    const uint64_t xo = strata_vk_compat::off(x), yo = strata_vk_compat::off(y);
    const uint64_t bufs[2] = {xo, yo};
    // Y is bound as uints: one uint per element, the f16 image in its low 16 bits (GLSL has no 16-bit
    // storage element).  The span is n*4 to cover every word the kernel may write.
    const uint64_t sizes[2] = {(uint64_t) n * 4, (uint64_t) n * 4};
    const uint32_t groups = (uint32_t) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096);
    const uint32_t stride = groups * 256u;
    const uint32_t pc[2] = {(uint32_t) n, stride};
    vk::kernel_launch_sized_rw(pl_to_f16(), groups, bufs, sizes, 1u << 1, 2, pc);   // writes Y only
}

}  // namespace strata::prefill
