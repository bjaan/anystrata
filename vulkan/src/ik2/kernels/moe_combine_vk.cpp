// vulkan/src/ik2/kernels/moe_combine_vk.cpp — the launcher for ik2::k::moe_combine_f32
// (src/ik2/ik2_kernels.cuh:201; the CUDA wrapper ik2_kernels.cu:1800-1805: grid(T*C, 256)).
// inv indexes y's rows [T*K entries], wt [T*K], out [T*C]: exact spans from the engine's own
// row count (the launcher receives the same T/K/C the kernel does).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace ik2::k {
namespace {
#include "ik2_moe_combine.spv.h"

const strata::vk::Kernel& pl_mc() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_moe_combine", ik2_moe_combine_spv,
                                                                ik2_moe_combine_spv_len, 4, 16, 256, false);
    return k;
}
}  // namespace

void moe_combine_f32(const float* y, const int* inv, const float* wt, int T, int K, int C, float* out, bool add,
                     cudaStream_t s) {
    if (T <= 0) return;
    (void) s;
    const uint32_t pc[4] = {(uint32_t) T * (uint32_t) C, (uint32_t) K, (uint32_t) C, (uint32_t) (add ? 1 : 0)};
    const uint64_t bufs[4] = {strata_vk_compat::off(y), strata_vk_compat::off(inv),
                              strata_vk_compat::off(wt), strata_vk_compat::off(out)};
    const uint64_t sizes[4] = {(uint64_t) T * K * C * 4, (uint64_t) T * K * 4, (uint64_t) T * K * 4,
                               (uint64_t) T * C * 4};
    strata::vk::kernel_launch_sized_rw(pl_mc(), (int) (((uint64_t) T * C + 255) / 256), bufs, sizes, 1u << 3, 4, pc);
}

}  // namespace ik2::k
