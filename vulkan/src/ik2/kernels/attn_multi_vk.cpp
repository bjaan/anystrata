// vulkan/src/ik2/kernels/attn_multi_vk.cpp — the launchers for ik2::k::attn_multi /
// attn_multi_f16 (src/ik2/ik2_kernels.cuh:71; the CUDA body attn_multi_impl
// (ik2_kernels.cu:5784-5799): split kernel grid(H,P,nq)x128 then combine grid(H,nq)x128,
// P = min(128, max(1, (nk+63)/64)) — the split arm of the one .comp, launched twice with
// the same parameter block, the conv4 sequence pattern). attn_decode_f16 (the z=1 shape) and the F32-cache
// attn_multi stay named traps: the engine's served path is the f16 cache, the bring-up
// order follows the model's demands.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {
#include "ik2_attn_multi_f16.spv.h"

const strata::vk::Kernel& pl_multi() {
    static const strata::vk::Kernel k = strata::vk::kernel_load(
        "ik2_attn_multi_f16", ik2_attn_multi_f16_spv, ik2_attn_multi_f16_spv_len,
        8, 68, 128, true);   // force_subgroup32: the CUDA warps are 32 lanes
    return k;
}

struct Pc {
    uint32_t arm, H, Hkv, P, nq;
    uint32_t kv_cap, k0, nk, qpos0;
    float qk_scale;
    uint32_t d_rel, extent, window;
    float v_inv;
};

}  // namespace

void attn_multi_f16(const float* q, const float* r, const float* sink, const uint16_t* kc, const uint16_t* vc,
                    int kv_cap, int nq, int H, int Hkv, int k0, int nk, int qpos0, float qk_scale, const float* proj,
                    int d_rel, int extent, int window, float* scratch, float* out, cudaStream_t s) {
    if (d_rel > 32) throw std::runtime_error("ik2::k::attn_multi: d_rel > 32 (the CUDA impl aborts too)");
    (void) s;
    const int P = std::min(128, std::max(1, (nk + 63) / 64));
    Pc pc{0, (uint32_t) H, (uint32_t) Hkv, (uint32_t) P, (uint32_t) nq,
          (uint32_t) kv_cap, (uint32_t) k0, (uint32_t) nk, (uint32_t) qpos0, qk_scale,
          (uint32_t) d_rel, (uint32_t) extent, (uint32_t) window, 1.0f};
    const uint64_t cache_rows = kv_cap > 0 ? (uint64_t) kv_cap : (uint64_t) (k0 + nk);
    Pc* p = &pc;
    const uint64_t part_sz = (uint64_t) nq * H * P * 130 * 4;
    const uint64_t cache_sz = cache_rows * Hkv * 128 * 2;
    const uint64_t bufs[8] = {
        strata_vk_compat::off(q), strata_vk_compat::off(r),
        strata_vk_compat::off(kc), strata_vk_compat::off(vc),
        proj ? strata_vk_compat::off(proj) : strata_vk_compat::off(q),
        strata_vk_compat::off(scratch),
        sink ? strata_vk_compat::off(sink) : strata_vk_compat::off(q),
        strata_vk_compat::off(out),
    };
    const uint64_t sizes[8] = {
        (uint64_t) nq * H * 128 * 4, (uint64_t) nq * H * d_rel * 4,
        cache_sz, cache_sz, proj ? (uint64_t) extent * d_rel * 4 : 4, part_sz,
        sink ? (uint64_t) nq * H * 4 : 4, (uint64_t) nq * H * 128 * 4,
    };
    strata::vk::kernel_launch_sized_rw(pl_multi(), (int)(H * (size_t) P * nq), bufs, sizes, 1u << 5, 8, p);
    p->arm = 1;
    strata::vk::kernel_launch_sized_rw(pl_multi(), (int)(H * (size_t) nq), bufs, sizes, 1u << 7, 8, p);
}

void attn_decode_f16(const float* q, const float* r, const float* sink, const uint16_t* kc, const uint16_t* vc,
                     int kv_cap, int H, int Hkv, int D, int k0, int nk, int qpos, float qk_scale, const float* proj,
                     int d_rel, int extent, int window, float* scratch, float* out, cudaStream_t s) {
    if (D != 128 || d_rel > 32) throw std::runtime_error("ik2::k::attn_decode: D != 128 or d_rel > 32 (the CUDA impl aborts too)");
    (void) s;
    const int P = std::min(128, std::max(1, (nk + 63) / 64));   // attn_decode_impl:5916
    const uint64_t cache_rows = kv_cap > 0 ? (uint64_t) kv_cap : (uint64_t) (k0 + nk);
    const uint64_t cache_sz = cache_rows * Hkv * 128 * 2;
    const uint64_t bufs[8] = {
        strata_vk_compat::off(q), strata_vk_compat::off(r),
        strata_vk_compat::off(kc), strata_vk_compat::off(vc),
        proj ? strata_vk_compat::off(proj) : strata_vk_compat::off(q),
        strata_vk_compat::off(scratch),
        strata_vk_compat::off(sink),
        strata_vk_compat::off(out),
    };
    const uint64_t sizes[8] = {
        (uint64_t) H * 128 * 4, (uint64_t) H * d_rel * 4,
        cache_sz, cache_sz, proj ? (uint64_t) extent * d_rel * 4 : 4,
        P == 1 ? 4 : (uint64_t) H * P * 130 * 4,
        (uint64_t) H * 4, (uint64_t) H * 128 * 4,
    };
    if (P == 1) {   // the single-launch arm (attn_decode_kernel, .comp arm 2)
        Pc pc{2, (uint32_t) H, (uint32_t) Hkv, 1, 1,
              (uint32_t) kv_cap, (uint32_t) k0, (uint32_t) nk, (uint32_t) qpos, qk_scale,
              (uint32_t) d_rel, (uint32_t) extent, (uint32_t) window, 1.0f};
        strata::vk::kernel_launch_sized_rw(pl_multi(), H, bufs, sizes, 1u << 7, 8, &pc);
        return;
    }
    Pc pc{0, (uint32_t) H, (uint32_t) Hkv, (uint32_t) P, 1,
          (uint32_t) kv_cap, (uint32_t) k0, (uint32_t) nk, (uint32_t) qpos, qk_scale,
          (uint32_t) d_rel, (uint32_t) extent, (uint32_t) window, 1.0f};
    strata::vk::kernel_launch_sized_rw(pl_multi(), (int)(H * (size_t) P), bufs, sizes, 1u << 5, 8, &pc);
    pc.arm = 1;
    strata::vk::kernel_launch_sized_rw(pl_multi(), (int) H, bufs, sizes, 1u << 7, 8, &pc);
}

}  // namespace ik2::k
