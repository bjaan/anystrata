// vulkan/src/pack/kernels/qsa_block_topk_vk.cpp — the Vulkan launcher for strata::kernels::qsa_block_topk
// (the CUDA body is src/kernels/cuda/qsa_select.cu:63 block_topk_kernel, launched at :1934).
//
// prefill.cpp:3161 calls this UNCONDITIONALLY, so it cannot be declined the way qsa_block_scores_tc was — a trap
// here ends the run. ONE BLOCK of 256 threads (TOPK_T) per query.
#include "strata/kernels/qsa_select.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <cstdio>

namespace strata::kernels {
namespace {
#include "qsa_block_topk.spv.h"

constexpr int TOPK_T = 256;   // qsa_select.cu:25

const vk::Kernel& pl_qsa_block_topk() {
    static const vk::Kernel k =
        vk::kernel_load("qsa_block_topk", qsa_block_topk_spv, qsa_block_topk_spv_len, 3, 12, TOPK_T, false);
    return k;
}
}  // namespace

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    (void) stream;
    (void) active_blocks;
    if (nq <= 0) return;
    // CUDA's own validation (:1937), reproduced.
    if (s.idx_block != 4 || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        return;
    }

    const uint64_t sco = strata_vk_compat::off(scores), sto = strata_vk_compat::off(steps);
    const uint64_t io = strata_vk_compat::off(ids);
    const uint64_t bufs[3] = {sco, sto, io};
    const uint64_t sizes[3] = {(uint64_t) nq * max_blocks * 4, (uint64_t) nq * 4 * 4, (uint64_t) nq * cap * 4};

    // One block per query: the grid is dim3(nq).
    const uint32_t pc[3] = {(uint32_t) max_blocks, (uint32_t) cap, (uint32_t) s.idx_block};
    vk::kernel_launch_sized_rw(pl_qsa_block_topk(), (uint32_t) nq, bufs, sizes, 1u << 2, 3, pc);
}

}  // namespace strata::kernels
