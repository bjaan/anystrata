// vulkan/src/ik2/kernels/prep_qkv_r_vk.cpp — the launchers for ik2::k::prep_qkv_r_f16 /
// _f16_at / _f16_block (src/ik2/ik2_kernels.cuh:228/324/471; the CUDA bodies ik2_kernels.cu:
// 5153-5183 — three parameter arms of ONE template instantiation; the .comp carries all of
// them behind push flags). q/r rows are in place (CUDA aliases); kc/vc/q16 are the f16-pair
// caches; the sink trio binds only when given (dummies otherwise, the conv4 precedent).
// The vec4 fast arm's contract (CUDA checks it per row): D == 128 and 16-byte alignment of
// the q/k/v rows — the launcher refuses anything else by name rather than silently take the
// loop arm with a different fold order than CUDA's (CUDA's own fallback IS the loop arm;
// every engine row is D == 128, the model's head width).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {
#include "ik2_prep_qkv_r_f16.spv.h"

const strata::vk::Kernel& pl_prep() {
    static const strata::vk::Kernel k = strata::vk::kernel_load(
        "ik2_prep_qkv_r_f16", ik2_prep_qkv_r_f16_spv, ik2_prep_qkv_r_f16_spv_len, 13, 68, 32,
        true);   // force_subgroup32: the CUDA warps are 32 lanes (PORT-NOTES subgroup law)
    return k;
}

struct Pc {
    uint32_t T, H, KVh, D, d_rel;
    float qk_clip, rel_clip, eps, alpha, n_floor;
    uint32_t pos0, kv_cap, q_ld, r_ld, flags, sink_k;
};

void launch(Pc& pc, int groups,
            float* q, const float* q_clip, const float* k_in, uint16_t* kc,
            const float* v_in, uint16_t* vc, float* r, const float* r_clip,
            const int* pos, uint16_t* q16,
            const uint16_t* sink_w, const float* sink_x, float* sink_y,
            int T, int H, int KV, int D, int d_rel) {
    const uint64_t xq = (uint64_t) T * H * D * 4;
    const uint64_t xkv = (uint64_t) T * KV * D * 4;
    const uint64_t xr = (uint64_t) T * H * d_rel * 4;
    const uint64_t xkc = (uint64_t) (pc.kv_cap > 0 ? pc.kv_cap : pc.pos0 + T) * KV * D * 2;
    const uint64_t o0 = strata_vk_compat::off(q);
    const uint64_t bufs[13] = {
        o0,
        q_clip ? strata_vk_compat::off(q_clip) : o0,
        strata_vk_compat::off(k_in),
        strata_vk_compat::off(kc),
        strata_vk_compat::off(v_in),
        strata_vk_compat::off(vc),
        strata_vk_compat::off(r),
        r_clip ? strata_vk_compat::off(r_clip) : strata_vk_compat::off(r),
        pos ? strata_vk_compat::off(pos) : o0,
        q16 ? strata_vk_compat::off(q16) : o0,
        sink_w ? strata_vk_compat::off(sink_w) : o0,
        sink_x ? strata_vk_compat::off(sink_x) : o0,
        sink_y ? strata_vk_compat::off(sink_y) : o0,
    };
    const uint64_t sizes[13] = {
        xq, q_clip ? (uint64_t) H * D * 4 : 4, xkv, xkc, xkv, xkc, xr,
        r_clip ? (uint64_t) H * d_rel * 4 : 4,
        pos ? (uint64_t) (T > 0 ? T : 1) * 4 : 4,
        q16 ? (uint64_t) T * H * D * 2 : 4,
        sink_w ? (uint64_t) H * pc.sink_k * 2 : 4,
        sink_x ? (uint64_t) T * pc.sink_k * 4 : 4,
        sink_y ? (uint64_t) T * H * 4 : 4,
    };
    // writes: q(0), kc(3), vc(5), r(6), q16(9), sy(12 when sink)
    uint32_t rw = (1u << 0) | (1u << 3) | (1u << 5) | (1u << 6);
    if (q16) rw |= 1u << 9;
    if (sink_y) rw |= 1u << 12;
    strata::vk::kernel_launch_sized_rw(pl_prep(), groups, bufs, sizes, rw, 13, &pc);
}
}  // namespace

void prep_qkv_r_f16(float* q, const float* q_clip, const float* k_in, uint16_t* kc, const float* v_in, uint16_t* vc,
                    float* r, const float* r_clip, int T, int H, int KV, int D, int d_rel, float qk_clip,
                    float rel_clip, float eps, const int* pos, float alpha, float n_floor, int pos0, int kv_cap,
                    cudaStream_t s) {
    if (T <= 0) return;
    if (D != 128) throw std::invalid_argument("prep_qkv_r_f16: D != 128 (the CUDA vec4 arm's contract; port the loop arm)");
    (void) s;
    Pc pc{(uint32_t) T, (uint32_t) H, (uint32_t) KV, (uint32_t) D, (uint32_t) d_rel,
          qk_clip, rel_clip, eps, alpha, n_floor,
          (uint32_t) pos0, (uint32_t) kv_cap, 0, 0,
          (uint32_t) ((q_clip ? 1u : 0u) | (r_clip ? 2u : 0u) | (pos ? 4u : 0u)), 0};
    launch(pc, T * (2 * H + 2 * KV), q, q_clip, k_in, kc, v_in, vc, r, r_clip, pos, nullptr,
           nullptr, nullptr, nullptr, T, H, KV, D, d_rel);
}

void prep_qkv_r_f16_at(float* q, const float* q_clip, const float* k_in, uint16_t* kc, const float* v_in, uint16_t* vc,
                       float* r, const float* r_clip, int H, int KV, int D, int d_rel, float qk_clip, float rel_clip,
                       float eps, const int* pos, bool log_scale, float alpha, float n_floor, int kv_cap,
                       uint16_t* q16, cudaStream_t s, const uint16_t* sink_w, const float* sink_x, int sink_k,
                       float* sink_y) {
    if (D != 128) throw std::invalid_argument("prep_qkv_r_f16_at: D != 128 (the vec4 arm's contract)");
    (void) s;
    const uint32_t sk = sink_w ? (uint32_t) sink_k : 0;
    Pc pc{1, (uint32_t) H, (uint32_t) KV, (uint32_t) D, (uint32_t) d_rel,
          qk_clip, rel_clip, eps, alpha, n_floor,
          0, (uint32_t) kv_cap, 0, 0,
          (uint32_t) ((q_clip ? 1u : 0u) | (r_clip ? 2u : 0u) | (log_scale && pos ? 4u : 0u) |
                      (q16 ? 8u : 0u) | (sink_w ? 16u : 0u) | (pos ? 32u : 0u)), sk};
    launch(pc, 2 * H + 2 * KV + (sink_w ? H : 0), q, q_clip, k_in, kc, v_in, vc, r, r_clip,
           log_scale ? pos : pos, q16, sink_w, sink_x, sink_y, 1, H, KV, D, d_rel);
}

void prep_qkv_r_f16_block(float* q, int q_ld, const float* q_clip, const float* k_in, uint16_t* kc, const float* v_in,
                          uint16_t* vc, float* r, int r_ld, const float* r_clip, int T, int H, int KV, int D,
                          int d_rel, float qk_clip, float rel_clip, float eps, const int* pos, bool log_scale,
                          float alpha, float n_floor, int kv_cap, uint16_t* q16, cudaStream_t s,
                          const uint16_t* sink_w, const float* sink_x, int sink_k, float* sink_y) {
    if (T <= 0) return;
    if (D != 128) throw std::invalid_argument("prep_qkv_r_f16_block: D != 128 (the vec4 arm's contract)");
    (void) s;
    const uint32_t sk = sink_w ? (uint32_t) sink_k : 0;
    Pc pc{(uint32_t) T, (uint32_t) H, (uint32_t) KV, (uint32_t) D, (uint32_t) d_rel,
          qk_clip, rel_clip, eps, alpha, n_floor,
          0, (uint32_t) kv_cap, (uint32_t) q_ld, (uint32_t) r_ld,
          (uint32_t) ((q_clip ? 1u : 0u) | (r_clip ? 2u : 0u) | (log_scale && pos ? 4u : 0u) |
                      (q16 ? 8u : 0u) | (sink_w ? 16u : 0u) | (pos ? 32u : 0u)), sk};
    launch(pc, T * (2 * H + 2 * KV) + (sink_w ? T * H : 0), q, q_clip, k_in, kc, v_in, vc, r, r_clip,
           log_scale ? pos : pos, q16, sink_w, sink_x, sink_y, T, H, KV, D, d_rel);
}

}  // namespace ik2::k
