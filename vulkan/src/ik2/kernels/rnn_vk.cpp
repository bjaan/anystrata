// vulkan/src/ik2/kernels/rnn_vk.cpp — the launchers for ik2::k::rnn_inputs / rnn_gates
// (contracts ik2_kernels.cuh:390/394; CUDA ik2_kernels.cu:5518-5526: grid(2R+2C, 256) and
// grid(R, 256)). The drafter's RNN step: the input row [state | emb[prev] | hidden | f]
// bf16-packed, then the gated update in place. R = 256 on the draft path (ik2_draft.cu's
// d->R), C = 2304/4608 — both even (the packed-word law).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {
#include "ik2_rnn.spv.h"

const strata::vk::Kernel& pl() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_rnn", ik2_rnn_spv, ik2_rnn_spv_len,
                                                                8, 12, 256, false);
    return k;
}
}  // namespace

void rnn_inputs(const float* state, const uint16_t* emb, const int* prev, const float* hidden, const float* f, int R,
                int C, uint16_t* out, cudaStream_t s) {
    (void) s;
    if (R <= 0 || C <= 0) return;
    // emb's row count is not in the signature: the kernel reads emb[prev*R .. +R], so the
    // span must cover (prev+1)*R elements — prev resolved host-side after a drain (the
    // doorbell law; CUDA reads it as *prev in the kernel, one int).
    strata::vk::device_sync();
    int hprev = 0;
    strata::vk::copy_d2h(&hprev, (void*)(uintptr_t) strata_vk_compat::off((void*) prev), 4, nullptr);
    if (hprev < 0) hprev = 0;
    const uint64_t st = strata_vk_compat::off((void*) state), em = strata_vk_compat::off((void*) emb);
    const uint64_t pv = strata_vk_compat::off((void*) prev), hd = strata_vk_compat::off((void*) hidden);
    const uint64_t ff = strata_vk_compat::off((void*) f), oo = strata_vk_compat::off(out);
    const uint64_t bufs[8] = {st, em, pv, hd, ff, oo, st, st};
    const uint64_t esz = (uint64_t) (hprev + 1) * R * 2;   // the farthest emb byte read
    const uint64_t sizes[8] = {(uint64_t) R * 4, esz, 4, (uint64_t) C * 4, (uint64_t) C * 4,
                               (uint64_t) (R + C) * 4, 4, 4};   // out: (2R+2C)/2 words = (R+C)*4 bytes
    struct { uint32_t shape, R, C; } pc{0u, (uint32_t) R, (uint32_t) C};
    strata::vk::kernel_launch_sized_rw(pl(), (int) ((2 * R + 2 * C + 511) / 512), bufs, sizes, 1u << 5, 8, &pc);
}

void rnn_gates(const float* proj, const float* bias, int R, float* state, float* latent, cudaStream_t s) {
    (void) s;
    if (R <= 0) return;
    const uint64_t pj = strata_vk_compat::off((void*) proj), bi = strata_vk_compat::off((void*) bias);
    const uint64_t st = strata_vk_compat::off(state), la = strata_vk_compat::off(latent);
    const uint64_t bufs[8] = {st, st, st, st, bi, st, pj, la};
    const uint64_t r4 = (uint64_t) R * 4, sz = (uint64_t) 3 * R * 4;
    const uint64_t sizes[8] = {r4, 4, 4, 4, sz, r4, sz, r4};   // STATE spans its own R floats
    struct { uint32_t shape, R, C; } pc{1u, (uint32_t) R, 0u};
    strata::vk::kernel_launch_sized_rw(pl(), (R + 255) / 256, bufs, sizes, (1u << 0) | (1u << 7), 8, &pc);
}

}  // namespace ik2::k
