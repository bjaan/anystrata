// vulkan/src/ik2/kernels/unpack_segments_vk.cpp — the launcher behind main_vk.cpp's forwarded
// unpack_segments4_kernel / unpack_segments_kernel (the migrated trap surface reaching the
// engine's own launches). The CUDA pair is ik2_main.cu:498-523 (float4 and scalar arms of one
// scatter); this port binds the six destinations always (the runtime's bindings are positional)
// with size-4 dummies for the absent segments, and pre-divides the segment bounds for the vec4
// arm (the launcher checked every width % 4 == 0 before choosing it, exactly as CUDA's `vec`
// predicate did from the same pointers).
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace {
#include "ik2_unpack_segments.spv.h"
}

extern "C" void ik2vk_unpack_segments(const float* src, int T, float* const dst[6], const int off[7], int n, int vec4) {
    using namespace strata;
    static const vk::Kernel k = vk::kernel_load("ik2_unpack_segments", ik2_unpack_segments_spv,
                                                ik2_unpack_segments_spv_len, 7, 44, 256, false);
    const int stride = off[n];
    const uint32_t per_row = vec4 ? (uint32_t) stride / 4u : (uint32_t) stride;
    struct { uint32_t per_row, T, n, is4, off[7]; } pc{per_row, (uint32_t) T, (uint32_t) n, (uint32_t) vec4, {}};
    for (int s = 0; s <= 6; ++s) pc.off[s] = vec4 ? (uint32_t) off[s] / 4u : (uint32_t) off[s];

    const uint64_t src_o = strata_vk_compat::off((void*) src);
    // the absent segments bind src's first word as a dummy (a valid mapped span the kernel
    // never reads nor writes in this launch: n selects the arms)
    uint64_t bufs[7] = {src_o, src_o, src_o, src_o, src_o, src_o, src_o};
    uint64_t sizes[7] = {(uint64_t) T * stride * 4, 4, 4, 4, 4, 4, 4};
    // the exact write set (the barrier-elision law: a wrong mask is a race, not a slowdown):
    // buffer 0 (src) read; only the segment destinations this launch's n actually reaches.
    uint32_t rw_mask = 0u;
    for (int s = 0; s < n && s < 6; ++s) {
        const uint64_t w = (uint64_t) (off[s + 1] - off[s]) * 4;   // bytes a segment row
        bufs[1 + s] = strata_vk_compat::off(dst[s]);
        sizes[1 + s] = (uint64_t) T * w;
        rw_mask |= 1u << (1 + s);
    }
    const int groups = (int) (((uint64_t) per_row * (uint64_t) T + 255) / 256);
    vk::kernel_launch_sized_rw(k, groups, bufs, sizes, rw_mask, 7, &pc);
}

