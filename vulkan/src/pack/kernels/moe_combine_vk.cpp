// vulkan/src/pack/kernels/moe_combine_vk.cpp — the Vulkan launcher for strata::prefill::moe_combine
// (the CUDA body is src/prefill/kernels.cu:1941 moe_combine_kernel, launched at :2723).
//
// The CUDA launcher PREFERS a float4 twin (moe_combine4_kernel, :1960) when Dm/shared/bo are 16-byte
// aligned, and the source comment at :1958 states the two are BITWISE EQUAL — same per-element expression,
// same k order.  This launcher runs the scalar arm unconditionally: it covers both, since the twin is a
// vectorisation of it rather than a different computation.
//
// N = 2560 and K = 10 are hardcoded in CUDA (Flash-Next's n_embd and expert_used_count).  Qwen4-35B-A3B
// uses 2048 and 8, so this kernel does not fit that model's width; ported verbatim rather than retuned.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "moe_combine.spv.h"

const vk::Kernel& pl_moe_combine() {
    static const vk::Kernel k =
        vk::kernel_load("moe_combine", moe_combine_spv, moe_combine_spv_len, 7, 16, 256, false);
    return k;
}
}  // namespace

void moe_combine(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg,
                 float* bo, int64_t T, void* stream, const float* row_sd) {
    if (T <= 0) return;
    (void) stream;
    // N is the CUDA constant, not a parameter: 2560 columns per token.
    constexpr int64_t N = 2560;
    const bool has_row_sd = row_sd != nullptr;
    const uint64_t dm = strata_vk_compat::off(Dm), sl = strata_vk_compat::off(slot), wt = strata_vk_compat::off(w);
    // `bo` is the parameter name; the local carries an `_o` suffix so it does not shadow it.
    const uint64_t sh = strata_vk_compat::off(shared), sgv = strata_vk_compat::off(sg), bo_o = strata_vk_compat::off(bo);
    // row_sd is optional: bind X in its place when null, the dummy-binding rule.
    const uint64_t rsd = has_row_sd ? strata_vk_compat::off(row_sd) : dm;
    const uint64_t bufs[7] = {dm, sl, wt, sh, sgv, bo_o, rsd};
    // Dm holds one row per SOURCE slot the router picked, which can exceed T rows; size it by what the
    // caller guarantees (T*10 slots index into it).  Under-declaring trips the arena's span check.
    const uint64_t sizes[7] = {(uint64_t) T * 10 * N * 4, (uint64_t) T * 10 * 4, (uint64_t) T * 10 * 4,
                               (uint64_t) T * N * 4,      (uint64_t) T * 4,
                               (uint64_t) T * N * 4,      has_row_sd ? (uint64_t) T * 10 * 4 : (uint64_t) T * 10 * 4};
    const uint32_t groups = (uint32_t) ((T * N + 255) / 256);
    const uint32_t pc[3] = {(uint32_t) T, (uint32_t) N, (uint32_t) (has_row_sd ? 1 : 0)};
    vk::kernel_launch_sized_rw(pl_moe_combine(), groups, bufs, sizes, 1u << 5, 7, pc);   // writes BO only
}

}  // namespace strata::prefill
