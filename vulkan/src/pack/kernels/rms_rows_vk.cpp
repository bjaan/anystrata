// vulkan/src/pack/kernels/rms_rows_vk.cpp — the Vulkan launcher for strata::prefill::rms_rows
// (include/strata/prefill/kernels.hpp:123; the CUDA body is src/prefill/kernels.cu:1991
// rms_rows_kernel with its block_sum at :87, launched at :2736).
//
// The CUDA launcher fixes grid = rows and block = 256, so this compiles ONE variant rather than the
// poly rms_norm's four sum_threads sizes: the strided ss loop's iteration partition — the thing an
// fp sum turns on — is therefore identical by construction.
//
// x is normalised IN PLACE (the CUDA kernel writes r[c] back), so X is bound read-write and there
// is no separate output buffer; the rw mask names that write set for the barrier-elision law.
//
// cols and ld are distinct on purpose: CUDA normalises over `cols` but walks a stride of `ld`, so a
// padded row keeps its tail untouched. Binding X at rows*ld bounds every element the kernel may read.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <cstring>

namespace strata::prefill {
namespace {
#include "rms_rows.spv.h"

const vk::Kernel& pl_rms_rows() {
    static const vk::Kernel k = vk::kernel_load("rms_rows", rms_rows_spv, rms_rows_spv_len, 2, 16, 256, false);
    return k;
}
}  // namespace

void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    (void) stream;   // the compat lane submits and waits; there is no caller stream to order against
    const uint64_t xo = strata_vk_compat::off(x);
    const uint64_t wo = w ? strata_vk_compat::off(w) : xo;
    const uint64_t bufs[2] = {xo, wo};
    const uint64_t sizes[2] = {(uint64_t) rows * (uint64_t) ld * 4, (uint64_t) cols * 4};
    uint32_t eps_bits;
    std::memcpy(&eps_bits, &eps, 4);
    const uint32_t pc[3] = {(uint32_t) cols, (uint32_t) ld, eps_bits};
    // X is written in place: bit 0 of the rw mask.
    vk::kernel_launch_sized_rw(pl_rms_rows(), (uint32_t) rows, bufs, sizes, 1u << 0, 2, pc);
}

}  // namespace strata::prefill
