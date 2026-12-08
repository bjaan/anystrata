// vulkan/src/pack/kernels/ple_ops_vk.cpp — the Vulkan launcher for the seven small kernels ple_block launches
// (src/kernels/cuda/ple.cu: gnorm_kernel :308, to_bf16_kernel :326, bf16_gemv_kernel :334, gate_kernel :339,
// bcast_kernel :342, conv_kernel :347, add3_kernel :350).
//
// They share ONE shader selected by pc.mode because they share block_sum (:74) — four separate shaders would be
// four chances to disagree on the reduction's fold.
//
// WHY THESE MATTER: Qwen4-35B-A3B carries ple.layers = 5, so per-layer embeddings run on five of its layers and
// prefill.cpp:2913/:2926 calls both entry points. They were trapped, which ended the run.
#include "strata/kernels/ple.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::kernels {
namespace {
#include "ple_ops.spv.h"

const vk::Kernel& pl_ple_ops() {
    static const vk::Kernel k = vk::kernel_load("ple_ops", ple_ops_spv, ple_ops_spv_len, 7, 40, 256, false);
    return k;
}
}  // namespace

// One launch of one mode. The buffers not used by a mode bind A in their place (the dummy rule), which is what
// every other multi-mode kernel here does.
void ple_op(uint32_t mode, const void* a, const void* b, void* c, uint64_t n_embd, uint64_t hc, uint64_t hc_dim,
            uint64_t nhist, uint64_t kern, uint64_t dil, float eps, float inv_sqrt_n, uint64_t n_out,
            const void* d3, void* stream) {
    (void) stream;
    const uint64_t ao = strata_vk_compat::off(a), bo = strata_vk_compat::off(b);
    const uint64_t co = strata_vk_compat::off(c);
    // The uint views of A and B: the modes whose inputs are bf16/f16 bit patterns read them through these.
    // Binding 3 is conv's weights and binding 4 is add3's THIRD input; both fall back to A when unused. Binding 4
    // was wired to A unconditionally, so add3 computed a+b+a — the shader reads bd.v[i] there.
    const uint64_t d3o = d3 ? strata_vk_compat::off(d3) : ao;
    const uint64_t bufs[7] = {ao, bo, co, d3o, d3o, ao, bo};
    // Each mode's widths PER SLOT: a single value for A and B was wrong for bcast (which reads `value` of
    // n_embd and `gate` of hc) and for conv (history nhist*hc_dim, norm hc_dim). Over-declaring overran the arena
    // pieces and the runtime rejected the launch.
    uint64_t w_a = hc_dim, w_b = hc_dim;
    if (mode == 0u || mode == 3u) { w_a = hc * n_embd; w_b = hc * n_embd; }   // gnorm / gate: one stream each
    else if (mode == 2u) { w_a = n_embd; w_b = n_out * n_embd; }              // gemv: the input vector, the matrix
    else if (mode == 4u) { w_a = n_embd; w_b = hc; }                          // bcast: value, gate
    else if (mode == 5u) { w_a = nhist * hc_dim; w_b = hc_dim; }              // conv: the history, the norm
    // Bindings 3 and 4 carry d3 when present and A otherwise (the dummy rule), so their declared size must follow
    // whichever is bound. Declaring a width of its own overran a smaller piece holding A.
    const uint64_t w_d3 = (d3 != nullptr) ? ((mode == 5u) ? kern * hc_dim * 2 : hc_dim * 4) : w_a * 4;
    const uint64_t sizes[7] = {w_a * 4, w_b * 4, hc_dim * 4, w_d3, w_d3, w_a * 4, w_b * 4};

    uint32_t pc[10];
    pc[0] = mode;
    pc[1] = (uint32_t) n_embd;
    pc[2] = (uint32_t) hc;
    pc[3] = (uint32_t) hc_dim;
    pc[4] = (uint32_t) nhist;
    pc[5] = (uint32_t) kern;
    pc[6] = (uint32_t) dil;
    std::memcpy(&pc[7], &eps, 4);
    std::memcpy(&pc[8], &inv_sqrt_n, 4);
    pc[9] = (uint32_t) n_out;

    // The grid depends on the mode: the per-stream kernels use one block per stream, the elementwise ones a
    // strided grid over their width.
    const uint64_t width = (mode == 0u || mode == 3u) ? hc : ((mode == 5u || mode == 6u || mode == 4u) ? hc_dim
                                                                                                        : n_embd);
    const uint32_t groups = (uint32_t) ((width + 255) / 256);
    vk::kernel_launch_sized_rw(pl_ple_ops(), groups, bufs, sizes, 1u << 2, 7, pc);   // writes C only
}

}  // namespace strata::kernels
