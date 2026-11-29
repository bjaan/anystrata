// vulkan/src/ik2/kernels/route_vk.cpp — the launcher for ik2::k::route (src/ik2/ik2_kernels.cuh
// :96; the CUDA wrapper :5317-5330: route_warp_kernel for E <= 512 — the model's E=128 — and
// route_kernel (128 threads, dynamic shared E floats) above; the block arm is refused by name
// until an E > 512 model demands it). K must fit the kernel's 16-slot registers (CUDA aborts
// too; the launcher refuses with a name).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {
#include "ik2_route.spv.h"

const strata::vk::Kernel& pl_route() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_route", ik2_route_spv,
                                                                ik2_route_spv_len, 4, 12, 32, true);
    return k;
}
}  // namespace

void route(const float* logits, const float* bias, int T, int E, int K, float scale, int* top, float* w,
           cudaStream_t s) {
    if (T <= 0) return;
    if (K < 1 || K > 16) throw std::runtime_error("ik2::k::route: K " + std::to_string(K) + " (CUDA aborts too)");
    if (E > 512) throw std::invalid_argument("ik2::k::route: E > 512 needs the block arm (port route_kernel)");
    (void) s;
    struct { uint32_t E, K; float scale; } pcreal{(uint32_t) E, (uint32_t) K, scale};
    const uint64_t bufs[4] = {strata_vk_compat::off(logits), strata_vk_compat::off(bias),
                              strata_vk_compat::off(top), strata_vk_compat::off(w)};
    const uint64_t sizes[4] = {(uint64_t) T * E * 4, (uint64_t) E * 4,
                               (uint64_t) T * K * 4, (uint64_t) T * K * 4};
    strata::vk::kernel_launch_sized_rw(pl_route(), T, bufs, sizes, (1u << 2) | (1u << 3), 4, &pcreal);
}

}  // namespace ik2::k
