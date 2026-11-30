// vulkan/src/ik2/kernels/attn_probs_vk.cpp — the launchers for ik2::k::attn_probs_bias_f16
// and attn_probs_f16 (src/ik2/ik2_kernels.cuh:78-81; the CUDA wrappers ik2_kernels.cu:5206-
// 5218/:5196-5204: dim3(Tq, H) x kBlk=256, one .comp two arms). The r-dot arm binds BIAS as
// a dummy (never read); the bias-table arm binds R/PROJ as dummies. out16 is written in
// place per row [H][Tq][nk]; every f16 row starts word-aligned (nk even: the model's head
// counts and key windows are even — the launcher refuses an odd nk rather than scribble
// the neighbor's low half through the packed-word merge).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {
#include "ik2_attn_probs.spv.h"

const strata::vk::Kernel& pl_probs() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_attn_probs", ik2_attn_probs_spv,
                                                                ik2_attn_probs_spv_len, 6, 40, 256, false);
    return k;
}

void launch(const float* lg, uint16_t* out16, int H, int Tq, int nk, int qpos0, int kpos0, float qk_scale,
            const float* r, const float* proj, const float* bias, int d_rel, int extent, int window,
            const float* sink, uint32_t arm) {
    if (nk & 1) throw std::invalid_argument("attn_probs: odd nk would scribble the packed-word neighbor (port the byte lane)");
    const uint64_t lgo = strata_vk_compat::off(lg), oo = strata_vk_compat::off(out16);
    const uint64_t lg_sz = (uint64_t) H * Tq * nk * 4;
    const uint64_t bufs[6] = {
        lgo, oo,
        r ? strata_vk_compat::off(r) : lgo,
        proj ? strata_vk_compat::off(proj) : lgo,
        bias ? strata_vk_compat::off(bias) : lgo,
        sink ? strata_vk_compat::off(sink) : lgo,
    };
    const uint64_t sizes[6] = {
        lg_sz, (uint64_t) H * Tq * nk * 2,
        r ? (uint64_t) Tq * H * d_rel * 4 : 4,
        proj ? (uint64_t) extent * d_rel * 4 : 4,
        bias ? (uint64_t) Tq * H * extent * 4 : 4,
        sink ? (uint64_t) Tq * H * 4 : 4,
    };
    struct { uint32_t H, Tq, nk, qpos0, kpos0; float qk_scale; uint32_t d_rel, extent, window, arm; } pc{
        (uint32_t) H, (uint32_t) Tq, (uint32_t) nk, (uint32_t) qpos0, (uint32_t) kpos0, qk_scale,
        (uint32_t) d_rel, (uint32_t) extent, (uint32_t) window, arm};
    strata::vk::kernel_launch_sized_rw(pl_probs(), (int)(Tq * (size_t) H), bufs, sizes, 1u << 1, 6, &pc);
}
}  // namespace

void attn_probs_bias_f16(const float* lg, uint16_t* out16, int H, int Tq, int nk, int qpos0, int kpos0,
                         float qk_scale, const float* bias, int extent, int window, const float* sink, cudaStream_t s) {
    if (H <= 0 || Tq <= 0 || nk <= 0) return;
    (void) s;
    launch(lg, out16, H, Tq, nk, qpos0, kpos0, qk_scale, nullptr, nullptr, bias, 0, extent, window, sink, 0u);
}

void attn_probs_f16(const float* lg, uint16_t* out16, int H, int Tq, int nk, int qpos0, int kpos0, float qk_scale,
                    const float* r, int d_rel, const float* proj, int extent, int window, const float* sink,
                    cudaStream_t s) {
    if (H <= 0 || Tq <= 0 || nk <= 0) return;
    (void) s;
    launch(lg, out16, H, Tq, nk, qpos0, kpos0, qk_scale, r, proj, nullptr, d_rel, extent, window, sink, 1u);
}

}  // namespace ik2::k
