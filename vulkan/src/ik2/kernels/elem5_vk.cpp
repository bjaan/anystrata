// vulkan/src/ik2/kernels/elem5_vk.cpp — the launchers for ik2::k::add / to_bf16 /
// to_f16_limbs / gather_f16 / silu_mul_bf16 (contracts ik2_kernels.cuh:136/371/190/111/388;
// CUDA wrappers ik2_kernels.cu:5333/5469/5381/5333-region/5514 — all grid(ceil(n,256)) x 256
// elementwise). One .comp, five shapes (the loop_gates_vk.cpp precedent). n is the CUDA
// element count; the .comp packs two elements a thread, so every shape demands an EVEN n —
// the engine's rows (C, T*C, n*C, T*F) all are; an odd n is refused by name rather than
// silently rounded up into a different fold.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {
#include "ik2_elem5.spv.h"

const strata::vk::Kernel& pl_elem5() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_elem5", ik2_elem5_spv,
                                                                ik2_elem5_spv_len, 6, 16, 256, false);
    return k;
}

// shape 0 add: A=a B=b IDX=none Y=by; 1 to_bf16: A=x Y=bo; 2 limbs: A=x Y=bo Y2=bo2;
// 3 gather: A=x IDX=idx Y=bo; 4 silu: A=gu Y=bo. Unused bindings ride a 4-byte dummy of a
// bound buffer (the positional-binding law).
void launch(uint32_t shape, uint64_t n, uint32_t C, uint32_t F,
            const void* a, const void* b, const int* idx, void* y, void* y2, uint32_t rw) {
    if (n & 1u) throw std::invalid_argument("ik2::k::elem5: odd n — the pair-packed arm refuses it by name");
    const uint64_t ao = strata_vk_compat::off((void*) a);
    const uint64_t bufs[6] = {ao,
                              b ? strata_vk_compat::off((void*) b) : ao,
                              idx ? strata_vk_compat::off((void*) idx) : ao,
                              strata_vk_compat::off(y),
                              strata_vk_compat::off(y),
                              y2 ? strata_vk_compat::off(y2) : strata_vk_compat::off(y)};
    const uint64_t f32n = n * 4, u16n = n * 2;   // an element's bytes by view
    const uint64_t sizes[6] = {
        shape == 4u ? 2 * f32n : f32n,                                   // A: f32; silu's gu is [T][2F] = 2n
        b ? f32n : 4,
        idx ? (uint64_t) (n / (C ? C : 1)) * 4 : 4,                       // idx: n/C rows
        shape == 0u ? f32n : 4,                                          // Y_F32 (add only)
        shape == 0u ? 4 : u16n,                                          // Y_16 (the 16-bit shapes)
        y2 ? u16n : 4};                                                  // Y2_16 (limbs' lo)
    struct { uint32_t shape, n, C, F; } pc{shape, (uint32_t) n, C, F};
    strata::vk::kernel_launch_sized_rw(pl_elem5(), (int) ((n / 2 + 255) / 256), bufs, sizes, rw, 6, &pc);
}
}  // namespace

void add(const float* a, const float* b, size_t n, float* y, cudaStream_t s) {
    if (!n) return;
    (void) s;
    launch(0u, (uint64_t) n, 0, 0, a, b, nullptr, y, nullptr, 1u << 3);   // Y_F32 written
}

void to_bf16(const float* x, size_t n, uint16_t* y, cudaStream_t s) {
    if (!n) return;
    (void) s;
    launch(1u, (uint64_t) n, 0, 0, x, nullptr, nullptr, y, nullptr, 1u << 4);
}

void to_f16_limbs(const float* x, size_t n, uint16_t* y, cudaStream_t s) {
    if (!n) return;
    (void) s;
    // CUDA writes y[0..n) and y[n..2n): ONE buffer, the lo stream starts at byte n*2 — the
    // arena offset + the element base ride the same allocation (the launcher passes y and
    // y+n as separate bindings: the same buffer, one span each).
    uint16_t* lo = reinterpret_cast<uint16_t*>(
        strata_vk_compat::wrap(strata_vk_compat::off(y) + (uint64_t) n * 2));
    launch(2u, (uint64_t) n, 0, 0, x, nullptr, nullptr, y, lo, (1u << 4) | (1u << 5));
}

void gather_f16(const float* x, const int* idx, int n, int C, uint16_t* y, cudaStream_t s) {
    if (n <= 0) return;
    (void) s;
    launch(3u, (uint64_t) n * C, (uint32_t) C, 0, x, nullptr, idx, y, nullptr, 1u << 4);
}

void silu_mul_bf16(const float* gu, int T, int F, uint16_t* out, cudaStream_t s) {
    if (T <= 0 || F <= 0) return;
    (void) s;
    launch(4u, (uint64_t) T * F, 0, (uint32_t) F, gu, nullptr, nullptr, out, nullptr, 1u << 4);
}

}  // namespace ik2::k
