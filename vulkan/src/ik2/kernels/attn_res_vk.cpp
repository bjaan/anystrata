// vulkan/src/ik2/kernels/attn_res_vk.cpp — the launchers for ik2::k::attn_res,
// attn_res_jobs and attn_res_rms_f16 (src/ik2/ik2_kernels.cuh:52/57/65; the CUDA bodies
// launch_attn_res<false/true> :5151-5197: the vec4 arm at 512 threads for C <= 4096 — the
// model's C=2304 — 576 for C==4608 and the scalar arm otherwise, both refused by name until
// demanded). ResStates' 12 pointers become 12 positional storage bindings: the first n bind
// their real spans, the rest size-4 dummies (the runtime has no device-pointer indirection).
// The rw mask states each entry's write set exactly (the barrier-elision law).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {
#include "ik2_attn_res.spv.h"

constexpr int kResBuffs = 12;
constexpr int kNAll = 23;   // 12 states + q + 3 w + 3 y32 + 3 y16 + out

const strata::vk::Kernel& pl_attn_res() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_attn_res", ik2_attn_res_spv,
                                                                ik2_attn_res_spv_len, kNAll, 28, 512, true);
    return k;
}

struct Pc { uint32_t T, C, n, nq; float res_eps, rms_eps; uint32_t flags; };

void launch(const ResStates& states, int n, const float* q, int nq, int T, int C, float res_eps, float rms_eps,
            float* out, const RmsOuts& outs, bool fused, int jobs) {
    if (T <= 0 || jobs < 1) return;
    if (n < 1 || n > kResMax || nq < 1 || nq > 3)
        throw std::runtime_error("ik2::k::attn_res: n " + std::to_string(n) + ", nq " + std::to_string(nq) + " (CUDA aborts too)");
    if ((C & 3) || C > 4096)
        throw std::invalid_argument("ik2::k::attn_res: C % 4 != 0 or C > 4096 (the vec4-512 arm; C==4608 needs the 576 twin)");
    const uint64_t st_sz = (uint64_t) T * C * 4;
    uint64_t bufs[kNAll], sizes[kNAll];
    // the .comp binds all 23 slots always; the unused ones (states past n, the w/y32/y16 rows
    // past nq) must not be garbage: every dummy is a size-4 span of q (a mapped word the
    // kernel never reads when its flag is clear).
    const uint64_t qo = strata_vk_compat::off(q);
    for (int i = 0; i < kNAll; ++i) { bufs[i] = qo; sizes[i] = 4; }
    for (int i = 0; i < kResBuffs; ++i) {
        bufs[i] = i < n ? strata_vk_compat::off(states.st[i]) : strata_vk_compat::off(q);
        sizes[i] = i < n ? st_sz : 4;
    }
    bufs[12] = strata_vk_compat::off(q);
    sizes[12] = (uint64_t) jobs * nq * C * 4;
    uint32_t flags = fused ? 1u : 0u, rw = 0u;
    for (int qi = 0; qi < nq; ++qi) {
        bufs[13 + qi] = outs.w[qi] ? strata_vk_compat::off(outs.w[qi]) : strata_vk_compat::off(q);
        sizes[13 + qi] = outs.w[qi] ? (uint64_t) C * 4 : 4;
        if (outs.w[qi]) flags |= 1u << (1 + qi);
        bufs[16 + qi] = outs.y32[qi] ? strata_vk_compat::off(outs.y32[qi]) : strata_vk_compat::off(q);
        sizes[16 + qi] = outs.y32[qi] ? (uint64_t) T * C * 4 : 4;
        if (outs.y32[qi]) { flags |= 1u << (4 + qi); rw |= 1u << (16 + qi); }
        bufs[19 + qi] = outs.y16[qi] ? strata_vk_compat::off(outs.y16[qi]) : strata_vk_compat::off(q);
        sizes[19 + qi] = outs.y16[qi] ? ((uint64_t) T * C * 2 + 3) / 4 * 4 : 4;   // f16 rows, word-rounded
        if (outs.y16[qi]) { flags |= 1u << (7 + qi); rw |= 1u << (19 + qi); }
    }
    if (!fused) {
        bufs[22] = strata_vk_compat::off(out);
        sizes[22] = (uint64_t) jobs * nq * T * C * 4;
        rw |= 1u << 22;
    } else {
        bufs[22] = strata_vk_compat::off(q);
        sizes[22] = 4;
    }
    flags |= (uint32_t) jobs << 10;   // the .comp splits the linear group id (t + T*job)
    Pc pc{(uint32_t) T, (uint32_t) C, (uint32_t) n, (uint32_t) nq, res_eps, rms_eps, flags};
    strata::vk::kernel_launch_sized_rw(pl_attn_res(), (int)(T * jobs), bufs, sizes, rw, kNAll, &pc);
}
}  // namespace

void attn_res(const ResStates& states, int n, const float* q, int nq, int T, int C, float eps, float* out,
              cudaStream_t s) {
    (void) s;
    launch(states, n, q, nq, T, C, eps, 0.0f, out, RmsOuts{}, false, 1);
}

void attn_res_jobs(const ResStates& states, int n, const float* q, int nq, int jobs, int C, float eps, float* out,
                   cudaStream_t s) {
    (void) s;
    launch(states, n, q, nq, 1, C, eps, 0.0f, out, RmsOuts{}, false, jobs);
}

// attn_res_jobs_block (contract ik2_kernels.cuh:213; CUDA ik2_kernels.cu:6229): the block
// path's message pass — the same launch_attn_res<false> with the window's T and jobs = the
// core's layers; the .comp's (T, jobs) flattening is already the CUDA grid's shape.
void attn_res_jobs_block(const ResStates& states, int n, const float* q, int nq, int jobs, int T, int C, float eps,
                         float* out, cudaStream_t s) {
    (void) s;
    launch(states, n, q, nq, T, C, eps, 0.0f, out, RmsOuts{}, false, jobs);
}

void attn_res_rms_f16(const ResStates& states, int n, const float* q, int nq, int T, int C, float res_eps,
                      float rms_eps, const RmsOuts& outs, cudaStream_t s) {
    (void) s;
    launch(states, n, q, nq, T, C, res_eps, rms_eps, nullptr, outs, true, 1);
}

}  // namespace ik2::k
