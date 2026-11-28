// vulkan/src/ik2/kernels/decode_f16_vk.cpp — the Vulkan launcher for ik2::k::decode_f16
// (src/ik2/ik2_kernels.cuh:412; the CUDA wrapper is ik2_kernels.cu:6063-6088: five specialized
// kernels by format/alignment, all computing decode_value -> f2h; the port routes every shape
// through the scalar .comp — identical values, Maya's split is throughput — and the fast lanes
// come back as perf work, per format). Demanded at load by the Q/K/V dense staging
// (main_vk.cpp:486). Two output elements per thread through one packed u32 (the ushort-std430
// law); n must be a multiple of the type's block values (every engine call site: rows of C,
// full expert blocks) — anything else is refused by name, never half-decoded.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {
#include "ik2_decode_f16.spv.h"

const strata::vk::Kernel& pl_decode_f16() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("decode_f16", ik2_decode_f16_spv,
                                                                ik2_decode_f16_spv_len, 2, 8, 256, false);
    return k;
}
}  // namespace

void decode_f16(int type, const uint8_t* blocks, size_t n, uint16_t* out, cudaStream_t s) {
    if (n == 0) return;
    const size_t bv = (size_t) block_values(type), bb = block_bytes(type);
    if (!bv) throw std::invalid_argument("decode_f16: ggml type " + std::to_string(type) + " is not one of the six ik2 decodes");
    if (n % bv) throw std::invalid_argument("decode_f16: n is not a whole number of blocks (port the partial-tail arm)");
    const uint64_t bo = strata_vk_compat::off(blocks), oo = strata_vk_compat::off(out);
    if (bo % 4 || oo % 4)
        throw std::invalid_argument("decode_f16: the blocks/out arena offsets must be word-aligned (port the byte lane)");
    (void) s;   // one queue (the to_f16 precedent)
    const uint32_t pc[2] = {(uint32_t) type, (uint32_t) n};
    const uint64_t bufs[2] = {bo, oo};
    // the span the kernel touches: whole blocks rounded up to u32 words (byte_at reads one word
    // per byte: the last block's bytes reach at most 3 past their end — inside the tensor's own
    // block count, and the value used is always the one the CUDA body reads), and n/2 out words.
    const size_t blocks_bytes = (n / bv) * bb;
    const uint64_t sizes[2] = {(blocks_bytes + 3) / 4 * 4, (n / 2) * 4};
    strata::vk::kernel_launch_sized_rw(pl_decode_f16(), (int) ((n / 2 + 255) / 256), bufs, sizes, 2u, 2, pc);
}

}  // namespace ik2::k
