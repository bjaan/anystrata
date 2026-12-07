// vulkan/src/pack/kernels/rope_vk.cpp — the Vulkan launcher for strata::prefill::rope
// (the CUDA body is src/prefill/kernels.cu:2004 rope_kernel<TAB>, launched at :2750).
//
// The CUDA launcher branches on whether a cos/sin table exists and instantiates the kernel as a
// TEMPLATE PARAMETER (<true>/<false>), so TAB is compile-time there.  Here it is a push constant
// (has_tab): the .comp takes the same two paths at run time, which keeps one SPIR-V for both.
//
// ONE BLOCK PER (token, head) ROW with 32 threads — a warp, one thread per frequency pair.  The grid
// is T*heads, not an element count; getting this wrong rotates the wrong elements rather than failing.
//
// theta_scale, the resolved kernel args and the table all come from RopeScaling exactly as CUDA does:
//   theta_scale = freq_base^(-2/64)
//   k           = scaling.kernel_args(64)     (the identity constants when scaling is `none`)
//   rt          = rope_table_for(scaling)     (null unless STRATA_ROPE_TABLE=1 and it was built)
#include "strata/prefill/kernels.hpp"
#include "strata/kernels/mrope.hpp"   // RopeTab, mrope_table() — the table path and the M-RoPE positions
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>

namespace strata::prefill {
namespace {
#include "rope.spv.h"

const vk::Kernel& pl_rope() {
    // 4 bindings: X (the row data), MTAB, TAB_COS, TAB_SIN.  Push constants are 13 fields.
    static const vk::Kernel k =
        vk::kernel_load("rope", rope_spv, rope_spv_len, 4, 40, 32, false);
    return k;
}
}  // namespace

void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const strata::kernels::RopeScaling& scaling, void* stream) {
    if (T <= 0) return;
    (void) stream;
    // The same validity rule the engine applies at startup (generate.cpp); CUDA exits here too.
    if (const char* why = strata::kernels::rope_scaling_invalid(scaling)) {
        std::fprintf(stderr, "prefill rope: invalid rope scaling: %s\n", why);
        std::exit(1);
    }
    const float theta_scale = std::pow((float) scaling.freq_base, -2.0f / 64.0f);
    const strata::kernels::RopeKernelArgs k = scaling.kernel_args(64);
    const strata::kernels::RopeTab rt = strata::kernels::rope_table_for(scaling);

    const uint64_t xo = strata_vk_compat::off(x);
    // MTAB, TAB_COS and TAB_SIN are optional; bind X in their place when absent (the dummy rule).
    const int32_t* mtab = strata::kernels::mrope_table();
    const uint64_t mo = mtab ? strata_vk_compat::off(mtab) : xo;
    const uint64_t co = rt.cos ? strata_vk_compat::off(rt.cos) : xo;
    const uint64_t si = rt.sin ? strata_vk_compat::off(rt.sin) : xo;

    const uint64_t bufs[4] = {xo, mo, co, si};
    const uint64_t sizes[4] = {(uint64_t) T * (uint64_t) ld * 4,
                               mtab ? (uint64_t) (pos0 + T) * 3 * 4 : (uint64_t) T * 4,
                               rt.cos ? (uint64_t) rt.max_pos * 32 * 4 : (uint64_t) T * 4,
                               rt.sin ? (uint64_t) rt.max_pos * 32 * 4 : (uint64_t) T * 4};

    // ONE BLOCK PER ROW: the grid is T*heads, and each block's 32 threads cover one row's pairs.
    const uint32_t groups = (uint32_t) (T * heads);
    uint32_t pc[13];
    pc[0] = (uint32_t) heads;
    pc[1] = (uint32_t) dim;
    pc[2] = (uint32_t) ld;
    pc[3] = (uint32_t) pos0;
    std::memcpy(&pc[4], &theta_scale, 4);
    std::memcpy(&pc[5], &k.freq_scale, 4);
    std::memcpy(&pc[6], &k.corr_low, 4);
    std::memcpy(&pc[7], &k.corr_high, 4);
    std::memcpy(&pc[8], &k.ext_factor, 4);
    std::memcpy(&pc[9], &k.attn_factor, 4);
    pc[10] = mtab ? 1u : 0u;
    pc[11] = (rt.cos != nullptr && rt.sin != nullptr) ? 1u : 0u;
    pc[12] = (uint32_t) rt.max_pos;

    // Writes X only — the rotation is IN PLACE, as in CUDA.
    vk::kernel_launch_sized_rw(pl_rope(), groups, bufs, sizes, 1u << 0, 4, pc);
}

}  // namespace strata::prefill
