// vulkan/src/ik2/kernels/rope_neox_vk.cpp — the launcher for ik2::k::rope_neox
// (contract ik2_kernels.cuh:377; CUDA ik2_kernels.cu:5480: dim3(rows, heads) x 64, in
// place). The CUDA kernel computes inv = 1/powf(theta, 2i/128) IN the kernel; RADV's
// hardware pow chain drifts (the head_norm_rope law), so the launcher carries the exact
// table inv[i] = (float)(1.0 / pow(double theta, double(2*i)/128)) — CUDA's powf is
// correctly-rounded-to-few-ulp, the double pow rounded once is as good, and the table is
// cached per theta in the arena (the head_norm_rope_vk.cpp mantissa-table precedent).
// The CUDA grid dim3(rows, heads) flattens x-fastest: the linear workgroup id is
// row + h*rows (the .comp recovers both); groups = rows * heads.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

namespace {
inline uint32_t fbits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
}

namespace ik2::k {
namespace {
#include "ik2_rope_neox.spv.h"

const strata::vk::Kernel& pl_rope() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_rope_neox", ik2_rope_neox_spv,
                                                                ik2_rope_neox_spv_len, 3, 8, 64, false);
    return k;
}

// the 64-entry inverse-frequency table for a theta, uploaded once per theta
uint64_t inv_table(float theta) {
    static std::mutex m;
    static std::vector<std::pair<uint32_t, uint64_t>> cache;
    std::lock_guard<std::mutex> lk(m);
    const uint32_t tb = fbits(theta);
    for (auto& e : cache) if (e.first == tb) return e.second;
    float tab[64];
    const double td = theta;
    for (int i = 0; i < 64; ++i) tab[i] = (float) (1.0 / std::pow(td, (double) (2 * i) / 128.0));
    const uint64_t off = strata::vk::Arena::instance().alloc(sizeof tab);
    strata::vk::copy_h2d((void*) (uintptr_t) off, tab, sizeof tab, nullptr);
    cache.push_back({tb, off});
    return off;
}
}  // namespace

void rope_neox(float* x, int rows, int heads, const int* pos, float theta, cudaStream_t s) {
    if (rows <= 0) return;
    (void) s;
    const uint64_t xo = strata_vk_compat::off(x), po = strata_vk_compat::off((void*) pos);
    const uint64_t mo = inv_table(theta);
    const uint64_t span = (uint64_t) rows * heads * 128 * 4;   // the whole [rows][heads][128] (in place)
    const uint64_t bufs[3] = {xo, po, mo};
    const uint64_t sizes[3] = {span, (uint64_t) rows * 4, 64 * 4};
    struct { uint32_t heads, rows; } pc{(uint32_t) heads, (uint32_t) rows};
    strata::vk::kernel_launch_sized_rw(pl_rope(), rows * heads, bufs, sizes, 1u, 3, &pc);   // X read+written
}

}  // namespace ik2::k
