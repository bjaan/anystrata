// vulkan/src/ik2/kernels/attn_flash_f16_vk.cpp — the launcher for ik2::k::attn_flash_f16.
// 
// This is a scalar-lane rewrite of CUDA's attn_flash_f16_kernel for gfx1013 (no tensor cores).
// The CUDA kernel uses mma.sync, ldmatrix, cp.async which are unavailable on this GPU.
// 
// The Vulkan shader follows the attn_multi_f16 pattern: one query per workgroup iteration,
// scalar dot products with explicit fma chains, online softmax in log2 domain.
//
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {

#include "ik2_attn_flash_f16.spv.h"

const strata::vk::Kernel& pl_flash() {
    static const strata::vk::Kernel k = strata::vk::kernel_load(
        "ik2_attn_flash_f16", ik2_attn_flash_f16_spv, ik2_attn_flash_f16_spv_len,
        8, 68, 128, true);   // force_subgroup32: the CUDA warps are 32 lanes
    return k;
}

struct Pc {
    uint32_t arm;                    // 0 = split, 1 = combine
    uint32_t H, Hkv, P, nq;          // heads, KV heads, splits, queries
    uint32_t kv_cap, k0, nk, qpos0;  // cache capacity, key range, position offset
    float qk_scale;                  // attention scale (1/sqrt(d))
    uint32_t d_rel, extent, window;  // relative bias params
    float v_inv;                     // inverse value scale for FP8
};

}  // namespace

void attn_flash_f16(const uint16_t* q16, int q_ld, const uint16_t* kc, const uint16_t* vc, 
                    int kv_cap, int H, int KV, int D, int Tq, int qpos0, float qk_scale,
                    const float* bias, int extent, int window, const float* sink, 
                    float* out, int o_ld, float* scratch, size_t scratch_floats, 
                    int n_split, cudaStream_t s) {
    
    if (D != 128) {
        throw std::runtime_error("ik2::k::attn_flash_f16: D must be 128");
    }
    
    (void)s;  // Vulkan runtime handles synchronization
    
    // Calculate number of splits based on available scratch space
    // Each split needs: nq * H * 130 floats (M, sum, and 128 output dims)
    const int max_splits_by_scratch = (int)(scratch_floats / ((size_t)Tq * H * 130));
    const int P = std::min(n_split, std::max(1, max_splits_by_scratch));
    
    // Set up push constants for split kernel
    Pc pc{
        0,  // arm = split
        (uint32_t)H, (uint32_t)KV, (uint32_t)P, (uint32_t)Tq,
        (uint32_t)kv_cap, 0, (uint32_t)(qpos0 + Tq), (uint32_t)qpos0,
        qk_scale,
        0, (uint32_t)extent, (uint32_t)window,
        1.0f  // v_inv = 1.0 for FP16 cache
    };
    
    // Calculate buffer sizes
    const uint64_t cache_rows = kv_cap > 0 ? (uint64_t)kv_cap : (uint64_t)(qpos0 + Tq);
    const uint64_t cache_sz = cache_rows * KV * 128 * 2;  // f16 pairs
    const uint64_t part_sz = (uint64_t)Tq * H * P * 130 * 4;
    
    // Bind buffers: Q, R (unused for flash), KC, VC, PROJ (bias), PART, SINK, OUT
    const uint64_t bufs[8] = {
        strata_vk_compat::off(q16),
        strata_vk_compat::off(bias),  // Using bias buffer as R placeholder
        strata_vk_compat::off(kc),
        strata_vk_compat::off(vc),
        strata_vk_compat::off(bias),
        strata_vk_compat::off(scratch),
        sink ? strata_vk_compat::off(sink) : strata_vk_compat::off(q16),
        strata_vk_compat::off(out),
    };
    
    const uint64_t sizes[8] = {
        (uint64_t)Tq * H * 128 * 2,  // Q in f16
        (uint64_t)Tq * H * extent * 4,  // bias/proj
        cache_sz,
        cache_sz,
        (uint64_t)extent * 4,  // proj size
        part_sz,
        sink ? (uint64_t)Tq * H * 4 : 4,
        (uint64_t)Tq * H * 128 * 4,  // output in f32
    };
    
    // Launch split kernel: grid = (nq * H * P)
    strata::vk::kernel_launch_sized_rw(pl_flash(), (int)(Tq * (size_t)H * P), bufs, sizes, 1u << 5, 8, &pc);
    
    // Launch combine kernel: grid = (nq * H)
    pc.arm = 1;
    strata::vk::kernel_launch_sized_rw(pl_flash(), (int)(Tq * (size_t)H), bufs, sizes, 1u << 7, 8, &pc);
}

}  // namespace ik2::k