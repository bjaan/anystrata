// vulkan/src/pack/kernels/copy_f32_wide_vk.cpp — the Vulkan launcher for strata::prefill::copy_f32_wide
// (the CUDA body is src/prefill/kernels.cu:2596 copy_f4_kernel, with the launcher at :2601).
//
// The CUDA launcher does TWO things, and both are reproduced:
//   1. the bulk float4 copy over n4 = n/4 groups, grid capped at 4096 blocks (kernels.cu:2603);
//   2. a trailing partial group of fewer than four floats, handled by calling copy_i32 on the remainder
//      (kernels.cu:2605) — which is already ported here, so this launcher calls it rather than
//      reimplementing the tail.
// Skipping (2) would leave up to three floats uncopied for any n not divisible by four, which is a
// silent wrong answer rather than a crash; the parity test's ragged case exists to catch it.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <algorithm>
#include <cstdint>

namespace strata::prefill {
namespace {
#include "copy_f4.spv.h"

const vk::Kernel& pl_copy_f4() {
    static const vk::Kernel k =
        vk::kernel_load("copy_f4", copy_f4_spv, copy_f4_spv_len, 2, 12, 256, false);
    return k;
}
}  // namespace

void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    (void) stream;
    const int64_t n4 = n / 4;
    if (n4 > 0) {
        const uint64_t so = strata_vk_compat::off(src), do_ = strata_vk_compat::off(dst);
        const uint64_t bufs[2] = {so, do_};
        const uint64_t sizes[2] = {(uint64_t) n * 4, (uint64_t) n * 4};
        const int64_t b = std::min<int64_t>((n4 + 255) / 256, 4096);
        const uint32_t groups = (uint32_t) b;
        const uint32_t pc[2] = {(uint32_t) n4, groups * 256u};
        vk::kernel_launch_sized_rw(pl_copy_f4(), groups, bufs, sizes, 1u << 1, 2, pc);   // writes DST only
    }
    if (n % 4) {
        // The remainder: copy_i32 over the last n%4 floats, at the offset the CUDA launcher uses.
        copy_i32((int32_t*) dst + n4 * 4, (const int32_t*) src + n4 * 4, n % 4, stream);
    }
}

}  // namespace strata::prefill
