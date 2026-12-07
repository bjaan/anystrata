// vulkan/src/pack/kernels/copy_i32_vk.cpp — the Vulkan launcher for strata::prefill::copy_i32
// (the CUDA body is src/prefill/kernels.cu:2590 copy_i32_kernel, launched at :2608).
//
// The cap here is 256 blocks, not to_f16's 4096 — kernels.cu:2611 clamps `b < 256 ? b : 256`.  Both
// the group count and the stride follow from it.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "copy_i32.spv.h"

const vk::Kernel& pl_copy_i32() {
    static const vk::Kernel k =
        vk::kernel_load("copy_i32", copy_i32_spv, copy_i32_spv_len, 2, 12, 256, false);
    return k;
}
}  // namespace

void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    (void) stream;
    const uint64_t so = strata_vk_compat::off(src), do_ = strata_vk_compat::off(dst);
    const uint64_t bufs[2] = {so, do_};
    const uint64_t sizes[2] = {(uint64_t) n * 4, (uint64_t) n * 4};
    const int64_t b = (n + 255) / 256;
    const uint32_t groups = (uint32_t) (b < 256 ? b : 256);
    const uint32_t pc[2] = {(uint32_t) n, groups * 256u};
    // DST is binding 1 and is written; SRC is read only.
    vk::kernel_launch_sized_rw(pl_copy_i32(), groups, bufs, sizes, 1u << 1, 2, pc);
}

}  // namespace strata::prefill
