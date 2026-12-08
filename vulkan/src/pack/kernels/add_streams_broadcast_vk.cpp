// vulkan/src/pack/kernels/add_streams_broadcast_vk.cpp — the Vulkan launcher for strata::kernels::add_streams_broadcast
// (the CUDA body is src/kernels/cuda/verify_kernels.cu:610, launched at :711).
//
// prefill.cpp:1691 calls it UNCONDITIONALLY on every layer, so a trap here ends the run.
// dim3(ceil(n*hc/256), n_tok) flattened into x; the shader derives both dimensions.
#include "strata/kernels/verify_kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::kernels {
namespace {
#include "add_streams_broadcast.spv.h"

const vk::Kernel& pl_add_streams_broadcast() {
    static const vk::Kernel k =
        vk::kernel_load("add_streams_broadcast", add_streams_broadcast_spv, add_streams_broadcast_spv_len, 3, 8, 256,
                        false);
    return k;
}
}  // namespace

void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    (void) stream;
    if (n_embd <= 0 || hc <= 0 || n_tok <= 0) return;

    const uint64_t ho = strata_vk_compat::off(h), eo = strata_vk_compat::off(e), ro = strata_vk_compat::off(R);
    const uint64_t bufs[3] = {ho, eo, ro};
    const uint64_t sizes[3] = {(uint64_t) n_tok * (uint64_t) n_embd * hc * 4,
                               (uint64_t) n_tok * (uint64_t) n_embd * 4,
                               (uint64_t) n_tok * (uint64_t) n_embd * hc * 4};

    // dim3(ceil(n*hc/256), n_tok), flattened.
    const uint32_t per_tok = (uint32_t) ((n_embd * hc + 255) / 256);
    const uint32_t groups = per_tok * (uint32_t) n_tok;

    const uint32_t pc[2] = {(uint32_t) n_embd, (uint32_t) hc};
    vk::kernel_launch_sized_rw(pl_add_streams_broadcast(), groups, bufs, sizes, 1u << 2, 3, pc);   // writes R only
}

}  // namespace strata::kernels
