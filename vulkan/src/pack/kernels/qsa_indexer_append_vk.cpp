// vulkan/src/pack/kernels/qsa_indexer_append_vk.cpp — the Vulkan launcher for strata::kernels::native_qsa_indexer_append
// and native_qsa_indexer_append_batch (src/kernels/cuda/native_qsa_indexer.cu:335 and :340).
//
// ONE BLOCK of 256 threads (<<<1,THREADS>>>), so the grid is trivial.  Both entry points funnel into
// append_steps; append() is the n_steps=1 case and append_batch the chunked one.
//
// UNLIKE MOST KERNELS IN THIS PORT, D/R/ROT ARE GEOMETRY-INDEPENDENT: native_qsa_indexer.cu:36 fixes
// D=128, R=4, ROT=64, and Qwen4-35B-A3B's indexer matches exactly (measured from its GGUF header:
// attention.indexer.key_length = 128, rope.dimension_count = 64).  The launcher validates them and refuses on
// a mismatch, as CUDA does at :274 — so this carries no static_assert against kCompiledGeometry.
#include "strata/kernels/native_qsa_indexer.hpp"   // native_qsa_indexer_append
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/qsa.hpp"          // QsaIndexerBuffers, QsaShapes
#include "strata/kernels/rope_scaling.hpp"  // RopeScaling, RopeKernelArgs, rope_scaling_invalid
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

// Declared here as the other trap objects do (q36_run_trap.cpp:13): there is no header for it.
namespace strata::vk_engine { void missing(const char* name); }

namespace strata::kernels {
namespace {
#include "qsa_indexer_append.spv.h"

constexpr int D = 128, R = 4, ROT = 64, THREADS = 256;   // native_qsa_indexer.cu:36

const vk::Kernel& pl_qsa_indexer_append() {
    static const vk::Kernel k =
        vk::kernel_load("qsa_indexer_append", qsa_indexer_append_spv, qsa_indexer_append_spv_len, 7, 64, THREADS, false);
    return k;
}

// The shared body of both entry points (native_qsa_indexer.cu:269 append_steps).
void append_steps(const float* raw, const int32_t* relative_pos_device, int pos_stride, int n_steps, int32_t pos_base,
                  const float* gamma, float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s,
                  int64_t max_cells, const RopeScaling& scaling, void* stream) {
    (void) stream;
    if (n_steps <= 0) return;
    // CUDA's own validation (:274), reproduced: a geometry mismatch, an unaligned position base, a bad capacity
    // or epsilon, or invalid frequency scaling all throw rather than compute something wrong.
    if (s.idx_dim != D || s.idx_block != R || s.n_rot != ROT || max_cells < 1 || max_cells > INT32_MAX ||
        pos_base < 0 || pos_base % R || int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) ||
        epsilon <= 0.0f || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument(
            "native QSA indexer requires fixed geometry, aligned position base, positive capacity/epsilon, valid "
            "frequency/scaling and explicit stream");

    const uint64_t ro = strata_vk_compat::off(raw), po = strata_vk_compat::off(relative_pos_device);
    const uint64_t go = strata_vk_compat::off(gamma);
    const uint64_t to = strata_vk_compat::off(b.tail), do_ = strata_vk_compat::off(b.dead);
    const uint64_t plo = strata_vk_compat::off(b.pooled), bo = strata_vk_compat::off(b.block_pos);
    const uint64_t bufs[7] = {ro, po, go, to, do_, plo, bo};

    // The spans CUDA validates (:281-283).  block_pos is one int32.
    const uint64_t sizes[7] = {(uint64_t) n_steps * D * 4, (uint64_t) n_steps * 4, (uint64_t) D * 4,
                               (uint64_t) (R - 1) * D * 4, (uint64_t) D * 4,
                               (uint64_t) (max_cells / R + 1) * D * 4, 4};

    const RopeKernelArgs k = scaling.kernel_args(ROT);
    uint32_t pc[11];
    pc[0] = (uint32_t) pos_stride;
    pc[1] = (uint32_t) n_steps;
    pc[2] = (uint32_t) pos_base;
    pc[3] = (uint32_t) max_cells;
    std::memcpy(&pc[4], &epsilon, 4);
    // theta_scale = freq_base^(-2/ROT), exactly as the launcher computes it (:285).
    const float theta_scale = std::pow((float) scaling.freq_base, -2.0f / ROT);
    std::memcpy(&pc[5], &theta_scale, 4);
    std::memcpy(&pc[6], &k.freq_scale, 4);
    std::memcpy(&pc[7], &k.corr_low, 4);
    std::memcpy(&pc[8], &k.corr_high, 4);
    std::memcpy(&pc[9], &k.ext_factor, 4);
    std::memcpy(&pc[10], &k.attn_factor, 4);

    // Writes TAIL, DEAD, POOLED and BLOCKPOS.
    const uint32_t rw = (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6);
    vk::kernel_launch_sized_rw(pl_qsa_indexer_append(), 1u, bufs, sizes, rw, 7, pc);
}
}  // namespace

void native_qsa_indexer_append_steps(const float* raw, const int32_t* relative_pos_device, int pos_stride,
                                     int n_steps, int32_t pos_base, const float* gamma, float epsilon,
                                     const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling& scaling, void* stream) {
    append_steps(raw, relative_pos_device, pos_stride, n_steps, pos_base, gamma, epsilon, b, s, max_cells, scaling,
                 stream);
}

void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device, int32_t pos_base,
                               const float* gamma, float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s,
                               int64_t max_cells, const RopeScaling& scaling, void* stream) {
    append_steps(raw, relative_pos_device, 0, 1, pos_base, gamma, epsilon, b, s, max_cells, scaling, stream);
}

// CUDA's batch form (native_qsa_indexer.cu:340) is FOUR kernels — append_first, append_blocks and append_tail
// — deriving the positions from p0 and n internally rather than reading a position array.  It is the engine's
// DEFAULT path: prefill.cpp:3133 makes the per-token form opt-in behind STRATA_INDEXER_PER_TOKEN=1.
//
// All four share ONE shader selected by pc.mode, because they share norm_scale and pooled_value — so they
// cannot drift apart in how they reduce or rotate.  An earlier draft routed this through append_steps with a
// reinterpret_cast of `raw` as the position pointer; it COMPILED and would have produced garbage, since there
// is no position array in this form at all.
void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                                     float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling& scaling, void* stream) {
    (void) stream;
    if (n <= 0) return;
    // CUDA's own validation (:344), reproduced.
    if (s.idx_dim != D || s.idx_block != R || s.n_rot != ROT || p0 < 0 || p0 + n > max_cells ||
        max_cells > INT32_MAX || pos_base < 0 || pos_base % R || int64_t(pos_base) + max_cells > INT32_MAX ||
        !std::isfinite(epsilon) || epsilon <= 0.0f || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer (batch): bad geometry, positions, parameters or scaling");

    const float theta_scale = std::pow((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);

    const uint64_t ro = strata_vk_compat::off(raw), go = strata_vk_compat::off(gamma);
    const uint64_t to = strata_vk_compat::off(b.tail), do_ = strata_vk_compat::off(b.dead);
    const uint64_t plo = strata_vk_compat::off(b.pooled), bo = strata_vk_compat::off(b.block_pos);
    // The position array is unused in the batch modes; bind RAW in its place (the dummy rule).
    const uint64_t bufs[7] = {ro, ro, go, to, do_, plo, bo};
    const uint64_t sizes[7] = {(uint64_t) n * D * 4, (uint64_t) n * D * 4, (uint64_t) D * 4,
                               (uint64_t) (R - 1) * D * 4, (uint64_t) D * 4,
                               (uint64_t) (max_cells / R + 1) * D * 4, 4};

    // The completed blocks: those whose last cell (4b+3) lies in [p0, p0+n) — CUDA's own arithmetic (:363-365).
    const int64_t first = (p0 <= R - 1) ? 0 : (p0 - (R - 1) + R - 1) / R;
    const int64_t last = (p0 + n - 1 >= R - 1) ? (p0 + n - 1 - (R - 1)) / R : -1;

    auto launch = [&](uint32_t mode, uint32_t groups, uint32_t rw) {
        uint32_t pc[16];
        pc[0] = 0u;                    // pos_stride: unused in the batch modes
        pc[1] = 0u;                    // n_steps: unused
        pc[2] = (uint32_t) pos_base;
        pc[3] = (uint32_t) max_cells;
        std::memcpy(&pc[4], &epsilon, 4);
        std::memcpy(&pc[5], &theta_scale, 4);
        std::memcpy(&pc[6], &k.freq_scale, 4);
        std::memcpy(&pc[7], &k.corr_low, 4);
        std::memcpy(&pc[8], &k.corr_high, 4);
        std::memcpy(&pc[9], &k.ext_factor, 4);
        std::memcpy(&pc[10], &k.attn_factor, 4);
        pc[11] = mode;
        pc[12] = (uint32_t) n;
        pc[13] = (uint32_t) p0;
        pc[14] = (uint32_t) (first >= 0 ? first : 0);
        pc[15] = (uint32_t) (last >= 0 ? last : 0);
        vk::kernel_launch_sized_rw(pl_qsa_indexer_append(), groups, bufs, sizes, rw, 7, pc);
    };

    // append_first: only when p0 == 0 — one block, writing POOLED[0] and DEAD.
    if (p0 == 0) launch(1u, 1u, (1u << 5) | (1u << 4));
    // append_blocks: one block per completed cell, writing POOLED (and the carry on the last).
    if (last >= first) launch(2u, (uint32_t) (last - first + 1), (1u << 5) | (1u << 6));
    // append_tail: CUDA launches dim3(R-1, D); this shader's workgroup is THREADS wide, so one block per slot.
    for (uint32_t slot = 0; slot < (uint32_t) (R - 1); ++slot) launch(3u, 1u, 1u << 3);
}

}  // namespace strata::kernels
