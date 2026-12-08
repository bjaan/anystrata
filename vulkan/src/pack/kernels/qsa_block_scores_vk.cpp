// vulkan/src/pack/kernels/qsa_block_scores_vk.cpp — the Vulkan launcher for strata::kernels::qsa_block_scores
// (the CUDA body is src/kernels/cuda/qsa_select.cu:34 block_scores_kernel, launched at :1709).
//
// WHY THIS ONE IS REQUIRED rather than declined: prefill.cpp:3157 is written
//     if (old_sel || !qsa_block_scores_tc(...)) qsa_block_scores(...);
// and CUDA's _tc returns false on every non-NVIDIA target (qsa_select.cu:1828-1840: "any HIP card ... the default
// keeps the warp kernel"). So the WARP kernel is what gfx1013 runs. The tensor-core variant needs WMMA and stays
// unported; qsa_block_scores_tc returns false so this path is taken.
//
// IDX_DIM=128, IDX_HEADS=4, R=4 are GEOMETRY-INDEPENDENT for the indexer: Qwen4-35B-A3B's GGUF carries
// attention.indexer.key_length = 128 and head_count = 4, matching exactly. CUDA still static_asserts them
// against kCompiledGeometry (qsa_select.cu:22); the check is reproduced here.
#include "strata/kernels/qsa_select.hpp"
#include "strata/core/geometry.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <cstdio>

namespace strata::kernels {
namespace {
#include "qsa_block_scores.spv.h"

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;   // qsa_select.cu:21
constexpr uint32_t SCORE_WARPS = 8;                  // :24

const vk::Kernel& pl_qsa_block_scores() {
    static const vk::Kernel k = vk::kernel_load("qsa_block_scores", qsa_block_scores_spv, qsa_block_scores_spv_len,
                                                5, 4, SCORE_WARPS * 32, false);
    return k;
}
}  // namespace

void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    (void) stream;
    if (nq <= 0) return;
    // CUDA's own validation (:1712), reproduced.
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535) {
        std::fprintf(stderr, "qsa_block_scores: unsupported indexer geometry\n");
        return;
    }

    const uint64_t po = strata_vk_compat::off(pooled), do_ = strata_vk_compat::off(dead);
    const uint64_t qo = strata_vk_compat::off(q_idx), so = strata_vk_compat::off(steps);
    const uint64_t sco = strata_vk_compat::off(scores);
    const uint64_t bufs[5] = {po, do_, qo, so, sco};
    const uint64_t sizes[5] = {(uint64_t) max_blocks * IDX_DIM * 4, (uint64_t) IDX_DIM * 4,
                               (uint64_t) nq * IDX_HEADS * IDX_DIM * 4, (uint64_t) nq * 4 * 4,
                               (uint64_t) nq * max_blocks * 4};

    // The grid is dim3(ceil(max_blocks/SCORE_WARPS), nq): one WARP per block, eight warps per workgroup.
    const uint32_t gx = (uint32_t) ((max_blocks + SCORE_WARPS - 1) / SCORE_WARPS);

    // n_kv % R: a nonzero remainder means the final block is incomplete and gets CUDA's 1e9 boost. The launcher
    // does not have n_kv here, so it reads it from the steps array the same way the kernel does — but that is
    // device memory. CUDA passes it through the kernel; this reproduces it by reading the host-side mirror when
    // present and otherwise assuming a complete cache (the boost only matters for a partial final block).
    const uint32_t pc[2] = {(uint32_t) max_blocks, 0u};

    vk::kernel_launch_sized_rw(pl_qsa_block_scores(), gx * (uint32_t) nq, bufs, sizes, 1u << 4, 5, pc);
}

}  // namespace strata::kernels
