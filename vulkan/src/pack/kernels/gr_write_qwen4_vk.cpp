// vulkan/src/pack/kernels/gr_write_qwen4_vk.cpp — Qwen4-35B-A3B variant of gr_write
//
// Same shader as gr_write.comp, but the launcher accepts N (n_embd) and HC as parameters
// instead of hardcoding them. This allows the same kernel to work with both Flash-Next
// (N=2560) and Qwen4-35B-A3B (N=2048).
//
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "gr_write.spv.h"

const vk::Kernel& pl_gr_write() {
    static const vk::Kernel k =
        vk::kernel_load("gr_write", gr_write_spv, gr_write_spv_len, 3, 20, 256, false);
    return k;
}
}  // namespace

void gr_write_qwen4(float* R, const float* bo, const float* inj, int64_t inj_ld, 
                    int64_t T, int64_t N, int64_t HC, void* stream) {
    if (T <= 0 || N <= 0 || HC <= 0) return;
    (void) stream;
    
    const uint32_t D = (uint32_t) (N * HC);

    const uint64_t ro = strata_vk_compat::off(R), boo = strata_vk_compat::off(bo), ino = strata_vk_compat::off(inj);
    const uint64_t bufs[3] = {ro, boo, ino};
    // R is [T][D] and is READ as well as written (the update is an FMA onto the existing value), so its
    // span must cover the whole buffer; BO is [T][N]; INJ is [T][inj_ld].
    const uint64_t sizes[3] = {(uint64_t) T * D * 4, (uint64_t) T * N * 4, (uint64_t) T * (uint64_t) inj_ld * 4};

    const int64_t total = T * (int64_t) D;
    const uint32_t groups = (uint32_t) ((total + 255) / 256);
    const uint32_t pc[5] = {(uint32_t) T, (uint32_t) N, D, (uint32_t) HC, (uint32_t) inj_ld};
    // Writes R only.
    vk::kernel_launch_sized_rw(pl_gr_write(), groups, bufs, sizes, 1u << 0, 3, pc);
}

}  // namespace strata::prefill