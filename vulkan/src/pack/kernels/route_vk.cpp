// vulkan/src/pack/kernels/route_vk.cpp — the Vulkan launcher for strata::prefill::route
// (the CUDA body is src/prefill/kernels.cu:1855 route_kernel<REG>, launched at :2563).
//
// The launcher picks REG from n_expert exactly as CUDA does: 512 -> 16, 256 -> 8.  Qwen4-35B-A3B has 256
// experts, so it takes the REG=8 arm.  CUDA instantiates the template twice; here both arms are compiled
// into ONE object and selected at run time — the rms_norm_vk.cpp pattern (it includes all four of its
// -DRMS_THREADS variants the same way), which avoids a compile-time flag the CMake target would have to
// carry per variant.
//
// ONE WARP PER TOKEN: 256 threads are 8 warps, so a block handles 8 tokens and the grid is (T+7)/8.
// K = 10 experts per token is hardcoded in CUDA (Flash-Next's expert_used_count); Qwen4 uses 8.  Ported
// verbatim rather than retuned — see the .comp header.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

// Declared here as the other trap objects do (q36_run_trap.cpp:13): there is no header for it.
namespace strata::vk_engine { void missing(const char* name); }

namespace strata::prefill {
namespace {
#include "route8.spv.h"
#include "route16.spv.h"

// REG=8 covers 256 experts; REG=16 covers 512.  Both are compiled in and chosen by n_expert at run time.
const vk::Kernel& pl_route8() {
    static const vk::Kernel k = vk::kernel_load("route8", route8_spv, route8_spv_len, 3, 4, 256, false);
    return k;
}
const vk::Kernel& pl_route16() {
    static const vk::Kernel k = vk::kernel_load("route16", route16_spv, route16_spv_len, 3, 4, 256, false);
    return k;
}
}  // namespace

void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream) {
    if (T <= 0) return;
    (void) stream;

    // CUDA's dispatch (:2564-2567): 512 experts -> REG 16, 256 -> REG 8.  Anything else falls through to
    // router_top10 there; this build compiles only the two template arms, so a third size is refused by
    // name rather than silently mis-routed — the port's law is that an unported path says so loudly.
    const vk::Kernel* k;
    uint32_t reg;
    if (n_expert == 512) { k = &pl_route16(); reg = 16; }
    else if (n_expert == 256) { k = &pl_route8(); reg = 8; }
    else {
        strata::vk_engine::missing("strata::prefill::route (n_expert is neither 256 nor 512 on this build)");
        return;
    }

    const uint64_t lo = strata_vk_compat::off(logits), io = strata_vk_compat::off(ids);
    const uint64_t wo = strata_vk_compat::off(weights);
    const uint64_t bufs[3] = {lo, io, wo};
    // LOGITS spans REG*32 per token; IDS and WOUT are [T][10], each bound as one 4-byte element.
    const uint64_t sizes[3] = {(uint64_t) T * reg * 32 * 4, (uint64_t) T * 10 * 4, (uint64_t) T * 10 * 4};

    // ONE WARP PER TOKEN: 8 warps per block, so (T+7)/8 blocks.
    const uint32_t groups = (uint32_t) ((T + 7) / 8);
    const uint32_t pc[1] = {(uint32_t) T};
    // Writes IDS and WOUT only.
    vk::kernel_launch_sized_rw(*k, groups, bufs, sizes, (1u << 1) | (1u << 2), 3, pc);
}

}  // namespace strata::prefill
