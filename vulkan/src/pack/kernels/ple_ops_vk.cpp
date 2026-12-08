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
    static const vk::Kernel k = vk::kernel_load("ple_ops", ple_ops_spv, ple_ops_spv_len, 7, 48, 256, false);   // twelve fields
    return k;
}
}  // namespace

// One launch of one mode. The buffers not used by a mode bind A in their place (the dummy rule), which is what
// every other multi-mode kernel here does.
void ple_op(uint32_t mode, const void* a, const void* b, void* c, uint64_t n_embd, uint64_t hc, uint64_t hc_dim,
            uint64_t nhist, uint64_t kern, uint64_t dil, float eps, float inv_sqrt_n, uint64_t n_out,
            const void* d3, void* stream, uint64_t n_rows_in = 0, uint64_t t_count_in = 0) {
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
    // rms_rep's gamma repeats per hyper-connection stream, so it is hc*n_embd — declaring it n_embd
    // clamped the reads past the first stream and only some rows came out right.
    else if (mode == 7u) { w_a = n_rows_in * n_embd; w_b = hc * n_embd; }
    else if (mode == 8u) { w_a = n_rows_in * n_embd; w_b = n_embd; }   // broadcast_batch: value, gate
    else if (mode == 9u) { w_a = hc_dim * nhist; w_b = t_count_in * hc_dim; }       // conv_residual: history, norm
    else if (mode == 10u) { w_a = hc_dim * nhist; w_b = t_count_in * hc_dim; }      // history_batch: same
    // Bindings 3 and 4 carry d3 when present and A otherwise (the dummy rule), so their declared size must follow
    // whichever is bound. Declaring a width of its own overran a smaller piece holding A.
    const uint64_t w_d3 = (d3 != nullptr) ? ((mode == 5u) ? kern * hc_dim * 2 : hc_dim * 4) : w_a * 4;
    // C's width follows the MODE, not one formula: rms_rep and broadcast_batch write rows*n_embd,
    // conv_residual_batch writes t*hc_dim, and history_batch writes the history itself (hc_dim*nhist). A single
    // expression over-declared history_batch's output by a factor of nhist and the runtime rejected the launch.
    uint64_t w_c = hc_dim;
    if (mode == 7u || mode == 8u) w_c = n_rows_in * n_embd;
    else if (mode == 9u) w_c = t_count_in * hc_dim;
    else if (mode == 10u) w_c = hc_dim * nhist;
    const uint64_t sizes[7] = {w_a * 4, w_b * 4, w_c * 4, w_d3, w_d3, w_a * 4, w_b * 4};

    uint32_t pc[12];   // twelve fields: the batch modes add n_rows and t_count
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
    // The batch modes' row and token counts — fields 10 and 11.
    pc[10] = (uint32_t) n_rows_in;
    pc[11] = (uint32_t) t_count_in;

    // The grid depends on the mode: the per-stream kernels use one block per stream, rms_rep ONE BLOCK PER ROW,
    // and the elementwise ones a strided grid over their width. Assuming hc_dim for the batch modes left
    // rms_rep's blocks short of the rows, so nothing was written.
    uint64_t width = n_embd;
    if (mode == 0u || mode == 3u) width = hc;                        // gnorm / gate: one block per stream
    else if (mode == 4u || mode == 5u || mode == 6u) width = hc_dim; // bcast / conv / add3: elementwise
    else if (mode == 7u) width = n_rows_in * 256;                       // rms_rep: one block per row
    else if (mode == 8u) width = n_rows_in * n_embd;                    // broadcast_batch
    else if (mode == 9u) width = t_count_in * hc_dim;                   // conv_residual_batch
    else if (mode == 10u) width = hc_dim;                            // history_batch: one thread per channel
    const uint32_t groups = (uint32_t) ((width + 255) / 256);
    vk::kernel_launch_sized_rw(pl_ple_ops(), groups, bufs, sizes, 1u << 2, 7, pc);   // writes C only
}

}  // namespace strata::kernels
