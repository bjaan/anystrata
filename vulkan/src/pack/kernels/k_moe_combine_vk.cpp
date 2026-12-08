// vulkan/src/pack/kernels/k_moe_combine_vk.cpp — the Vulkan launcher for strata::kernels::moe_combine
// (the CUDA body is src/kernels/cuda/shared_expert.cu:145, launched at :398).
//
// This is the strata::kernels moe_combine, NOT strata::prefill::moe_combine — a different function with a
// different signature.  prefill.cpp:4478 calls this one on the pack path; verified trapped in the engine
// binary before porting.
//
// blocks of 128 threads (shared_expert.cu:44 THREADS), exact grid, no cap and no stride loop.  n_embd is a
// RUNTIME parameter here, so this launcher carries no geometry constant and needs no static_assert.
#include "strata/kernels/shared_expert.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <cstdio>

// Declared here as the other trap objects do (q36_run_trap.cpp:13): there is no header for it.
namespace strata::vk_engine { void missing(const char* name); }

namespace strata::kernels {
namespace {
#include "k_moe_combine.spv.h"

const vk::Kernel& pl_k_moe_combine() {
    static const vk::Kernel k =
        vk::kernel_load("k_moe_combine", k_moe_combine_spv, k_moe_combine_spv_len, 4, 12, 128, false);
    return k;
}
}  // namespace

void moe_combine(const float* parts, const float* weights, const float* shared, float* y, int64_t n_embd,
                 int64_t k, void* stream) {
    (void) stream;
    if (n_embd <= 0 || k <= 0) return;
    // CUDA refuses k > 64 rather than truncating (shared_expert.cu:402): "silently summing the first 64 of a
    // longer list would be a wrong answer that looks like a right one".  Reproduced through missing() so an
    // over-long list says so loudly instead.
    if (k > 64) {
        std::fprintf(stderr, "moe_combine: k = %lld exceeds 64\n", (long long) k);
        strata::vk_engine::missing("strata::kernels::moe_combine (k exceeds 64)");
        return;
    }

    const uint64_t po = strata_vk_compat::off(parts), wo = strata_vk_compat::off(weights);
    const uint64_t yo = strata_vk_compat::off(y);
    // The shared expert is optional: bind PARTS in its place when absent, the dummy-binding rule.
    const bool has_shared = shared != nullptr;
    const uint64_t so = has_shared ? strata_vk_compat::off(shared) : po;

    const uint64_t bufs[4] = {po, wo, so, yo};
    const uint64_t sizes[4] = {(uint64_t) k * (uint64_t) n_embd * 4, (uint64_t) k * 4,
                               (uint64_t) n_embd * 4,               (uint64_t) n_embd * 4};

    const uint32_t groups = (uint32_t) ((n_embd + 127) / 128);
    const uint32_t pc[3] = {(uint32_t) n_embd, (uint32_t) k, has_shared ? 1u : 0u};
    vk::kernel_launch_sized_rw(pl_k_moe_combine(), groups, bufs, sizes, 1u << 3, 4, pc);   // writes Y only
}

}  // namespace strata::kernels
