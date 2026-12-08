// vulkan/src/pack/kernels/iq_dequant_vk.cpp — the Vulkan launcher for strata::kernels::iq_dequant_f16
// (the CUDA body is src/kernels/cuda/iq_kernels.cu:3529, kernel at :2490).
//
// ONE BLOCK PER SUPER-BLOCK of 256 weights with 32 threads.  n must be a multiple of 256 and the type must be
// one this build decodes; CUDA exits on either violation (kernels.cu:3530), and so does this — by name, through
// vk_engine::missing, rather than silently truncating or decoding wrong.
//
// Only Q4_K (12) is ported so far.  Qwen4-35B-A3B's UD-Q4_K_M also needs Q5_K (13), IQ4_XS (23) and Q6_K (14);
// those stay trapped, which is correct behaviour — the port's law is that an unported path says so loudly.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <cstdio>

// Declared here as the other trap objects do (q36_run_trap.cpp:13): there is no header for it.
namespace strata::vk_engine { void missing(const char* name); }

namespace strata::kernels {
namespace {
#include "iq_dequant.spv.h"

const vk::Kernel& pl_iq_dequant() {
    // Five push-constant fields now: ty, n_blocks, has_scale, out_base, stride.
    static const vk::Kernel k = vk::kernel_load("iq_dequant", iq_dequant_spv, iq_dequant_spv_len, 3, 20, 32, false);
    return k;
}

// The types this build decodes.  Q4_K only for now; the rest are recorded so the refusal names what is missing.
// Q4_K (12) and Q5_K (13): the two types Qwen4-35B-A3B's UD-Q4_K_M uses for its experts.  IQ4_XS (23) and
// Q6_K (14) are still unported and refuse by name.
bool type_ported(int t) { return t == 12 || t == 13 || t == 14 || t == 23; }

// The block size in bytes: Q4_K is 144, Q5_K is 176 (dm@0 + scales@12 + qh@32 + qs@128).
int64_t block_bytes(int t) {
    // Q4_K 144, Q5_K 176 (the extra qh plane), IQ4_XS 136 (d@0 + scales_h@2 + scales_l@4 + qs@8),
    // Q6_K 210 (ql@0 + qh@128 + scales@192 + d@208) — NOT word-aligned, which is why the shader reads it
    // through byte-level helpers.
    if (t == 13) return 176;
    if (t == 23) return 136;
    if (t == 14) return 210;
    return 144;
}
}  // namespace

void iq_dequant_f16(int t, const void* src, int64_t n, uint16_t* dst, void* stream, const float* scale) {
    (void) stream;
    if (n <= 0) return;
    // CUDA's own checks (kernels.cu:3530): a non-multiple of 256 or an unknown type exits.  Here they refuse by
    // name instead, which is the port's law — an unported path says so rather than answering with a wrong kernel.
    if (n % 256 != 0) {
        strata::vk_engine::missing("strata::kernels::iq_dequant_f16 (n is not a multiple of 256)");
        return;
    }
    if (!type_ported(t)) {
        std::fprintf(stderr, "iq_dequant_f16: type %d is not ported to Vulkan yet (Q4_K=12, Q5_K=13, IQ4_XS=23 and Q6_K=14 are)\n", t);
        strata::vk_engine::missing("strata::kernels::iq_dequant_f16 (type not ported)");
        return;
    }

    const int64_t n_blocks = n / 256;
    const uint64_t so = strata_vk_compat::off(src), do_ = strata_vk_compat::off(dst);
    // The scale buffer is optional (the NVFP4 tail).  Bind SRC in its place when absent.
    const bool has_scale = scale != nullptr;
    const uint64_t sco = has_scale ? strata_vk_compat::off(scale) : so;

    const uint64_t bufs[3] = {so, do_, sco};
    // SRC holds 144 bytes per super-block for Q4_K; DST is one uint per weight.
    const uint64_t sizes[3] = {(uint64_t) n_blocks * (uint64_t) block_bytes(t), (uint64_t) n * 4, has_scale ? 4 : 4};

    const uint32_t pc[5] = {(uint32_t) t, (uint32_t) n_blocks, has_scale ? 1u : 0u, 0u, 0u};
    // Writes DST only.
    vk::kernel_launch_sized_rw(pl_iq_dequant(), (uint32_t) n_blocks, bufs, sizes, 1u << 1, 3, pc);
}

// iq_dequant_gu_f16 (kernels.cu:3560): the gate/up half.  The decode is IDENTICAL to iq_dequant_f16's; only
// the destination differs — r = i/per_row, c = i%per_row, parity from blockIdx.y, dst = ((2r+parity)*per_row
// + c)*QK_K, so gate and up INTERLEAVE per super-block.  Two launches, one per parity, each binding that
// parity's source at 0 — which matches CUDA's blockIdx.y exactly and keeps the shader free of branches.
void iq_dequant_gu_f16(int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst,
                       void* stream, const float* tail) {
    (void) stream;
    if (n_embd % 256 != 0 || !type_ported(t)) {
        strata::vk_engine::missing("strata::kernels::iq_dequant_gu_f16 (type or n_embd not servable here)");
        return;
    }
    const int64_t per_row = n_embd / 256;
    const int64_t total = n_ff * per_row;          // super-blocks per parity
    const uint64_t do_ = strata_vk_compat::off(dst);
    const uint64_t to = tail ? strata_vk_compat::off(tail) : do_;

    for (int parity = 0; parity < 2; ++parity) {
        const void* src = parity ? up : gate;
        const uint64_t so = strata_vk_compat::off(src);
        const uint64_t bufs[3] = {so, do_, to};
        // The output holds gate AND up INTERLEAVED: 2*n_ff rows of n_embd each.  Sizing it n_ff*n_embd
        // declared half the range the kernel writes and the runtime clamped the tail — measured: with
        // per_row=1 the third block's destination fell outside the span.
        const uint64_t sizes[3] = {(uint64_t) total * (uint64_t) block_bytes(t),
                                   (uint64_t) n_ff * 2 * (uint64_t) n_embd * 4, tail ? 8 : 4};

        // The shader derives r = i/per_row and c = i%per_row itself, so only per_row and parity are passed.
        const uint32_t pc[5] = {(uint32_t) t, (uint32_t) total, 0u, (uint32_t) per_row, (uint32_t) parity};
        vk::kernel_launch_sized_rw(pl_iq_dequant(), (uint32_t) total, bufs, sizes, 1u << 1, 3, pc);
    }
}

}  // namespace strata::kernels
