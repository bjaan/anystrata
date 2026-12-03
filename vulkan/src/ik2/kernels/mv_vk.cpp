// vulkan/src/ik2/kernels/mv_vk.cpp — the launchers for ik2::k::mv_f16 / mv_q8p /
// mv_q8p_conv / decode_q8p_f16 (contracts ik2_kernels.cuh:307/281/302/304; CUDA
// ik2_kernels.cu:5918/5909/5893/5913). One .comp, three shapes (the mv.comp binding map).
// The MvConv / MvAlt structs arrive as HOST structs of arena-resident pointers (the engine
// builds them on its stack — the loop_gates precedent): converted straight to offsets, no
// table resolution. The conv arms' y (cv.y) is a SEPARATE buffer from the product's y (the
// CUDA kernel writes cv.y[c] for a claimed row and y[row] only for an unclaimed one).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {
#include "ik2_mv.spv.h"

constexpr int kNB = 17;   // the mv.comp binding count

const strata::vk::Kernel& pl() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_mv", ik2_mv_spv, ik2_mv_spv_len,
                                                                kNB, 80, 128, true);   // force_subgroup32
    return k;
}

struct Pc {
    uint32_t shape, N, K;
    uint32_t c0_r0, c0_n, c0_heads, c0_dyn, c0_res;
    uint32_t c1_r0, c1_n, c1_heads, c1_dyn, c1_res;
    uint32_t a0_r0, a0_n, a1_r0, a1_n;
    uint32_t x_ld, y_ld, T;
};

// bind a slot to a present buffer (with its span) or a 4-byte dummy of the base
struct Binder {
    const void* base;
    uint64_t bufs[kNB], sizes[kNB];
    explicit Binder(const void* b) : base(b) {
        const uint64_t o = strata_vk_compat::off((void*) b);
        for (int i = 0; i < kNB; ++i) { bufs[i] = o; sizes[i] = 4; }
    }
    void set(int slot, const void* p, uint64_t bytes) {
        bufs[slot] = strata_vk_compat::off((void*) p); sizes[slot] = bytes;
    }
};
}  // namespace

void mv_f16(const uint16_t* W, int N, int K, const float* x, float* y, cudaStream_t s) {
    if (N <= 0) return;
    (void) s;
    Binder B(x);
    B.set(0, W, (uint64_t) N * K * 2);          // W's f16 pairs
    B.set(2, x, (uint64_t) K * 4);              // the input row
    B.set(3, y, (uint64_t) N * 4);
    Pc pc{}; pc.shape = 0u; pc.N = (uint32_t) N; pc.K = (uint32_t) K;
    pc.x_ld = (uint32_t) K; pc.y_ld = (uint32_t) N; pc.T = 1u;   // (shape 0: one row, the tok term is 0)
    strata::vk::kernel_launch_sized_rw(pl(), (N + 3) / 4, B.bufs, B.sizes, 1u << 3, kNB, &pc);
}

// mv_f16_rows (contract ik2_kernels.cuh:447; CUDA :3712/6247): T input rows x the same W,
// the outputs strided by y_ld. The CUDA grid is dim3(ceil(N/4), T); shape 3 of the .comp.
void mv_f16_rows(const uint16_t* W, int N, int K, const float* x, int x_ld, int T, float* y, int y_ld,
                 cudaStream_t s) {
    if (N <= 0 || T <= 0) return;
    (void) s;
    Binder B(x);
    B.set(0, W, (uint64_t) N * K * 2);
    B.set(2, x, (uint64_t) ((uint64_t) (T - 1) * x_ld + K) * 4);
    B.set(3, y, (uint64_t) ((uint64_t) (T - 1) * y_ld + N) * 4);
    Pc pc{}; pc.shape = 3u; pc.N = (uint32_t) N; pc.K = (uint32_t) K;
    pc.x_ld = (uint32_t) x_ld; pc.y_ld = (uint32_t) y_ld; pc.T = (uint32_t) T;
    const int nb = (N + 3) / 4;
    strata::vk::kernel_launch_sized_rw(pl(), nb * T, B.bufs, B.sizes, 1u << 3, kNB, &pc);
}

// f16_limbs_rows (contract ik2_kernels.cuh; CUDA :3722/6252): T rows of C -> out [T][2C]
// hi|lo limbs. shape 4 of the .comp; N = T*C.
void f16_limbs_rows(const float* x, int T, int C, uint16_t* out, cudaStream_t s) {
    if (T <= 0 || C <= 0) return;
    (void) s;
    Binder B(x);
    B.set(2, x, (uint64_t) (uint64_t) T * C * 4);
    B.set(6, out, (uint64_t) (uint64_t) T * 2 * C * 2);   // O16
    Pc pc{}; pc.shape = 4u; pc.N = (uint32_t) ((uint64_t) T * C); pc.K = (uint32_t) C;
    strata::vk::kernel_launch_sized_rw(pl(), (int) (((uint64_t) T * C + 255) / 256), B.bufs, B.sizes, 1u << 6, kNB, &pc);
}

void mv_q8p_conv(const int8_t* q, const uint16_t* d, int N, int K, const float* x, float* y, const MvConv& c0,
                 const MvConv& c1, cudaStream_t s, const MvAlt& a0, const MvAlt& a1) {
    if (N <= 0) return;
    if (K % 128) throw std::invalid_argument("ik2::k::mv_q8p: K % 128 != 0 (CUDA aborts too)");
    (void) s;
    Binder B(x);
    B.set(0, q, (uint64_t) N * K);              // the i8 words
    B.set(1, d, (uint64_t) N * (K >> 5) * 2);   // the block scales (u16)
    B.set(2, x, (uint64_t) K * 4);
    B.set(3, y, (uint64_t) N * 4);
    if (a0.x && a0.n) B.set(4, a0.x, (uint64_t) K * 4);   // an alt input: ONE row of K (the
    if (a1.x && a1.n) B.set(5, a1.x, (uint64_t) K * 4);   // claimed rows share it)
    B.set(6, x, 4);                             // decode's O16 unused here
    auto bind_conv = [&](int arm, const MvConv& cv) {
        const int h = 7 + arm * 5;              // H, WC, DY, RS, Y
        if (!cv.n) return;
        B.set(h + 0, cv.hist, (uint64_t) 3 * cv.n * 4);
        B.set(h + 1, cv.w, (uint64_t) cv.n * 4 * 4);
        if (cv.dyn) B.set(h + 2, cv.dyn, (uint64_t) cv.heads * 4 * 4);
        if (cv.res) B.set(h + 3, cv.res, (uint64_t) cv.n * 4);
        B.set(h + 4, cv.y, (uint64_t) cv.n * 4);
    };
    bind_conv(0, c0);
    bind_conv(1, c1);
    Pc pc{};
    pc.shape = 1u; pc.N = (uint32_t) N; pc.K = (uint32_t) K;
    pc.c0_r0 = (uint32_t) c0.r0; pc.c0_n = (uint32_t) c0.n; pc.c0_heads = (uint32_t) c0.heads;
    pc.c0_dyn = (uint32_t) (c0.dyn != nullptr); pc.c0_res = (uint32_t) (c0.res != nullptr);
    pc.c1_r0 = (uint32_t) c1.r0; pc.c1_n = (uint32_t) c1.n; pc.c1_heads = (uint32_t) c1.heads;
    pc.c1_dyn = (uint32_t) (c1.dyn != nullptr); pc.c1_res = (uint32_t) (c1.res != nullptr);
    pc.a0_r0 = (uint32_t) a0.r0; pc.a0_n = (uint32_t) (a0.x ? a0.n : 0);
    pc.a1_r0 = (uint32_t) a1.r0; pc.a1_n = (uint32_t) (a1.x ? a1.n : 0);
    uint32_t rw = 1u << 3;
    if (c0.n) rw |= (1u << 7) | (1u << 11);   // H0, Y0
    if (c1.n) rw |= (1u << 12) | (1u << 16);  // H1, Y1
    strata::vk::kernel_launch_sized_rw(pl(), (N + 3) / 4, B.bufs, B.sizes, rw, kNB, &pc);
}

void mv_q8p(const int8_t* q, const uint16_t* d, int N, int K, const float* x, float* y, cudaStream_t s) {
    mv_q8p_conv(q, d, N, K, x, y, MvConv{}, MvConv{}, s);
}

void decode_q8p_f16(const int8_t* q, const uint16_t* d, size_t n, uint16_t* out, cudaStream_t s) {
    if (!n) return;
    (void) s;
    if (n & 1u) throw std::invalid_argument("ik2::k::decode_q8p_f16: odd n (the pair-packed arm)");
    Binder B(q);
    B.set(0, q, (uint64_t) n);                  // the i8 words
    B.set(1, d, ((uint64_t) n + 31) / 32 * 2);  // the scales: n/32 u16 (word-rounded)
    B.set(6, out, (uint64_t) n * 2);            // O16: the f16 pairs
    Pc pc{}; pc.shape = 2u; pc.N = (uint32_t) n; pc.K = 0;
    strata::vk::kernel_launch_sized_rw(pl(), (int) ((n + 255) / 256), B.bufs, B.sizes, 1u << 6, kNB, &pc);
}

}  // namespace ik2::k
