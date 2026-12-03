// vulkan/src/ik2/kernels/unpack_kv_fp8_vk.cpp — the launcher for ik2::k::unpack_kv_fp8_to_f16
// (contract ik2_kernels.cuh; CUDA ik2_kernels.cu:6042: the vec4 arm when KD % 4 == 0 — the
// engine's KD = KV*D always is; the scalar strided arm refused by name). The CUDA grid is
// dim3(ceil(kd4/bx), min(nk, 65535)) x bx (bx = min(256, kd4)); the runtime launches 1D
// groups, so the .comp's (d4, row) needs a 2D grid — kernel_launch_sized takes groups_x
// only; the row loop strides by gl_NumWorkGroups.y, which is 1 here, so bx = the whole
// kd4 width and the row loop runs j = 0.. nk-1 in one column of groups. Spans: kc/vc cover
// the ring slots (k0 + nk) * KD, k_out16/v_out16 nk * KD f16.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {
#include "ik2_unpack_kv_fp8.spv.h"

const strata::vk::Kernel& pl() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_unpack_kv_fp8", ik2_unpack_kv_fp8_spv,
                                                                ik2_unpack_kv_fp8_spv_len, 4, 32, 256, false);
    return k;
}
}  // namespace

void unpack_kv_fp8_to_f16(const uint8_t* kc, const uint8_t* vc, int kv_cap, int k0, int nk, int KD,
                          float k_inv_scale, float v_inv_scale, uint16_t* k_out16, uint16_t* v_out16,
                          cudaStream_t s) {
    if (nk <= 0 || KD <= 0) return;
    if (KD & 3) throw std::invalid_argument("ik2::k::unpack_kv_fp8_to_f16: KD % 4 != 0 (the scalar arm is not ported)");
    (void) s;
    const int kd4 = KD >> 2;
    const int bx = std::min(256, kd4);
    const uint64_t bufs[4] = {strata_vk_compat::off((void*) kc), strata_vk_compat::off((void*) vc),
                              k_out16 ? strata_vk_compat::off(k_out16) : strata_vk_compat::off((void*) kc),
                              v_out16 ? strata_vk_compat::off(v_out16) : strata_vk_compat::off((void*) vc)};
    const uint64_t src_rows = (uint64_t) (kv_cap > 0 ? kv_cap : (k0 + nk)) * KD;
    const uint64_t dst = (uint64_t) nk * KD * 2;   // f16 bytes
    const uint64_t sizes[4] = {src_rows, src_rows, k_out16 ? dst : 4, v_out16 ? dst : 4};
    struct { uint32_t kd4, nk, kv_cap, k0; float k_inv, v_inv; uint32_t has_k, has_v; } pc{
        (uint32_t) kd4, (uint32_t) nk, (uint32_t) kv_cap, (uint32_t) k0, k_inv_scale, v_inv_scale,
        (uint32_t) (k_out16 != nullptr), (uint32_t) (v_out16 != nullptr)};
    // one column of groups (row loop inside): groups = ceil(kd4 / bx)
    strata::vk::kernel_launch_sized_rw(pl(), (kd4 + bx - 1) / bx, bufs, sizes,
                                       (k_out16 ? 1u << 2 : 0u) | (v_out16 ? 1u << 3 : 0u), 4, &pc);
}

}  // namespace ik2::k
