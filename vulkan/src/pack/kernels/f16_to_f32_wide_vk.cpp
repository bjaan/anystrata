// vulkan/src/pack/kernels/f16_to_f32_wide_vk.cpp — the Vulkan launcher for strata::prefill::f16_to_f32_wide
// (the CUDA body is src/prefill/kernels.cu:2678 f16_to_f32_wide_kernel, launched at :2706).
//
// NOT a grid-stride kernel: the CUDA one takes one index per thread and returns past the end, with
// blocks_for(n/8) sizing the grid exactly.  The group count here follows that, and the push constant
// carries n/8 — the GROUP count, as kernels.cu:2708 passes it — not the element count.
//
// A trailing partial group of fewer than eight f16 values is not processed: integer division truncates
// in CUDA too, so this reproduces that rather than rounding up.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "f16_to_f32_wide.spv.h"

const vk::Kernel& pl_f16_to_f32_wide() {
    static const vk::Kernel k =
        vk::kernel_load("f16_to_f32_wide", f16_to_f32_wide_spv, f16_to_f32_wide_spv_len, 2, 8, 256, false);
    return k;
}
}  // namespace

void f16_to_f32_wide(float* dst, const uint16_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    (void) stream;
    const int64_t n8 = n / 8;   // groups of eight f16 values, truncated as CUDA's does
    if (n8 <= 0) return;
    const uint64_t so = strata_vk_compat::off(src), do_ = strata_vk_compat::off(dst);
    const uint64_t bufs[2] = {so, do_};
    // SRC is read as uints (four per group); DST as floats (eight per group).  Span the whole arrays:
    // a partial trailing group leaves dst's tail untouched, exactly as CUDA does.
    const uint64_t sizes[2] = {(uint64_t) n * 2, (uint64_t) n * 4};
    const uint32_t groups = (uint32_t) ((n8 + 255) / 256);
    const uint32_t pc[1] = {(uint32_t) n8};
    vk::kernel_launch_sized_rw(pl_f16_to_f32_wide(), groups, bufs, sizes, 1u << 1, 2, pc);   // writes DST only
}

}  // namespace strata::prefill
