// vulkan/src/pack/kernels/gdn_gates_vk.cpp — the Vulkan launcher for strata::prefill::gdn_gates
// (the CUDA body is src/prefill/kernels.cu:313 gdn_gates_kernel, launched at :2452).
//
// blocks_for(T*HV) sizes the grid exactly — no cap, no grid-stride loop.  HV = 48 is Flash-Next's
// value-head count, hardcoded in CUDA; Qwen4-35B-A3B uses 32, so this kernel does not fit that width.
// Ported verbatim rather than retuned: see the .comp header.
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "prefill_gdn_gates.spv.h"

const vk::Kernel& pl_gdn_gates() {
    static const vk::Kernel k =
        vk::kernel_load("prefill_gdn_gates", prefill_gdn_gates_spv, prefill_gdn_gates_spv_len, 5, 16, 256, false);
    return k;
}
}  // namespace

void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T,
               void* stream) {
    if (T <= 0) return;
    (void) stream;
    // CUDA's constant, not a parameter: kernels.cu:23 declares HV = 48.
    constexpr uint32_t HV = 32;
    // Tied to the compiled geometry: a change there must break this build.
    static_assert(HV == strata::core::kCompiledGeometry.ssm_v_heads, "this launcher is compiled for core/geometry.hpp");
    const uint64_t abo = strata_vk_compat::off(ab), dto = strata_vk_compat::off(dt), sso = strata_vk_compat::off(ssm_a);
    const uint64_t gto = strata_vk_compat::off(gate), bto = strata_vk_compat::off(beta);
    const uint64_t bufs[5] = {abo, dto, sso, gto, bto};
    // AB is [T][2*HV]; GATE and BETA are [T][HV]; DT and SSMA are per-head.
    const uint64_t sizes[5] = {(uint64_t) T * 2 * HV * 4, (uint64_t) HV * 4, (uint64_t) HV * 4,
                               (uint64_t) T * HV * 4,    (uint64_t) T * HV * 4};
    const uint32_t groups = (uint32_t) ((T * HV + 255) / 256);
    const uint32_t pc[2] = {(uint32_t) T, HV};
    // Writes GATE and BETA only.
    vk::kernel_launch_sized_rw(pl_gdn_gates(), groups, bufs, sizes, (1u << 3) | (1u << 4), 5, pc);
}

}  // namespace strata::prefill
