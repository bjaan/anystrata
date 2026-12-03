// vulkan/src/ik2/kernels/route2_vk.cpp — the launchers for ik2::k::route_rows (contract
// ik2_kernels.cuh:477; CUDA ik2_kernels.cu:6232: route_rows_kernel<<<T, nt, smem>>>),
// ik2::k::route_token (:317; CUDA :5936 route_token_kernel<<<1+extra, nt, smem>>>, the
// fused route+gather block 0) and ik2::k::route_gather (:312; CUDA :5924
// route_gather_kernel<<<1, ceil(S/32)*32>>>). One .comp, three shapes (the route2.comp
// header). E <= 256 (nt <= 256): the model's E = 128; CUDA's rank arm reaches E <= 1024
// with nt up to 1024, refused here by name (the launcher falls back is NOT wired — the
// engine's E is fixed at 128/384/512; 384 and 512 exceed 256 and go through route(), not
// these). route_token's x/packed/x_limbs block-1 arms: CUDA runs them only when
// experts_mma_fits or IK2_EXPERT_LIMB, both off by law — refused by name.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>

namespace ik2::k {
namespace {
#include "ik2_route2.spv.h"

const strata::vk::Kernel& pl() {
    static const strata::vk::Kernel k = strata::vk::kernel_load("ik2_route2", ik2_route2_spv,
                                                                ik2_route2_spv_len, 14, 48, 256, false);
    return k;
}

// the 14 bindings for a route shape; absent tables bind a 4-byte dummy of a present one
struct B { uint64_t o[14]; uint64_t sz[14]; };
}  // namespace

// shape 0/1: logits[T][E], bias[E]; writes top[T*K], w[T*K]; shape 1 also the gather tables
static void launch_route(uint32_t shape, uint32_t T, const float* logits, const float* bias, int E, int K,
                         float scale, int* top, float* w,
                         const uint8_t* const* tab, const float* sg_t, const float* su_t, const float* sd_t,
                         const uint8_t** blob, int* tok, int* inv, float* sg, float* su, float* wt) {
    if (E > 256) throw std::runtime_error("ik2::k::route_rows/token: E " + std::to_string(E) + " > 256 (nt arm)");
    if (K > 16) throw std::runtime_error("ik2::k::route_rows/token: K " + std::to_string(K) + " > 16 (kRouteMax)");
    const uint64_t lo = strata_vk_compat::off((void*) logits), bo = strata_vk_compat::off((void*) bias);
    const uint64_t to = strata_vk_compat::off(top), wo = strata_vk_compat::off(w);
    const uint64_t tb = tab ? strata_vk_compat::off((void*) tab) : lo;
    const uint64_t sgt = sg_t ? strata_vk_compat::off((void*) sg_t) : lo;
    const uint64_t sut = su_t ? strata_vk_compat::off((void*) su_t) : lo;
    const uint64_t sdt = sd_t ? strata_vk_compat::off((void*) sd_t) : lo;
    const uint64_t bl = blob ? strata_vk_compat::off((void*) blob) : to;
    const uint64_t tk = tok ? strata_vk_compat::off((void*) tok) : to;
    const uint64_t iv = inv ? strata_vk_compat::off((void*) inv) : to;
    const uint64_t sgg = sg ? strata_vk_compat::off((void*) sg) : wo;
    const uint64_t suu = su ? strata_vk_compat::off((void*) su) : wo;
    const uint64_t wtt = wt ? strata_vk_compat::off((void*) wt) : wo;
    const uint64_t bufs[14] = {lo, bo, to, wo, tb, sgt, sut, sdt, bl, tk, iv, sgg, suu, wtt};
    const uint64_t rowE = (uint64_t) T * E * 4, rowK = (uint64_t) T * K * 4, eb = (uint64_t) E * 4;
    const uint64_t e8 = (uint64_t) E * 8;   // the blob table's u64 words
    const uint64_t sizes[14] = {rowE, eb, rowK, rowK,
                                tab ? e8 : 4, sg_t ? eb : 4, su_t ? eb : 4, sd_t ? eb : 4,
                                blob ? (uint64_t) T * K * 8 : 4, tok ? rowK : 4, inv ? rowK : 4,
                                sg ? rowK : 4, su ? rowK : 4, wt ? rowK : 4};
    struct { uint32_t E, K, T, shape; float scale; uint32_t S, K2, has_sg, has_su, has_sd, p2, p3; } pc{
        (uint32_t) E, (uint32_t) K, T, shape, scale, (uint32_t) T * (uint32_t) K, (uint32_t) K,
        (uint32_t) (sg_t != nullptr), (uint32_t) (su_t != nullptr), (uint32_t) (sd_t != nullptr), 0, 0};
    const uint32_t rw = shape == 0u ? ((1u << 2) | (1u << 3))
                                    : ((1u << 2) | (1u << 3) | (1u << 8) | (1u << 9) | (1u << 10) |
                                       (1u << 11) | (1u << 12) | (1u << 13));
    strata::vk::kernel_launch_sized_rw(pl(), (int) T, bufs, sizes, rw, 14, &pc);
}

void route_rows(const float* logits, const float* bias, int T, int E, int K, float scale, int* top, float* w,
                cudaStream_t s) {
    if (T <= 0) return;
    (void) s;
    launch_route(0u, (uint32_t) T, logits, bias, E, K, scale, top, w, nullptr, nullptr, nullptr, nullptr,
                 nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
}

void route_token(const float* logits, const float* bias, int E, int K, float scale, const uint8_t* const* tab,
                 const float* sg_t, const float* su_t, const float* sd_t, int* top, float* w, const uint8_t** blob,
                 int* tok, int* inv, float* sg, float* su, float* wt, cudaStream_t s, const float* x, int width,
                 void* packed, bool q8, uint16_t* x_limbs) {
    (void) s;
    if (x_limbs || packed)
        throw std::runtime_error("ik2::k::route_token: the x/packed/x_limbs arm is env-gated off (port with the tensor lanes)");
    launch_route(1u, 1u, logits, bias, E, K, scale, top, w, tab, sg_t, su_t, sd_t, blob, tok, inv, sg, su, wt);
}

void route_gather(const int* top, const float* w, const uint8_t* const* tab, const float* sg_t, const float* su_t,
                  const float* sd_t, int S, int K, const uint8_t** blob, int* tok, int* inv, float* sg, float* su,
                  float* wt, cudaStream_t s) {
    if (S <= 0) return;
    if (S > 256) throw std::runtime_error("ik2::k::route_gather: " + std::to_string(S) + " slots > 256 (the nt arm)");
    (void) s;
    // the table holds E wrapped pointers but E is not in the signature: the kernel reads
    // tab[top[i]], so the span must cover max(top)+1 entries. Drain, then resolve host-side
    // (the doorbell law, the experts_gate_up_swiglu_g precedent) — over-declaring past the
    // allocation crosses a piece end and the launcher's span check would throw.
    strata::vk::device_sync();
    std::vector<int> htop((size_t) S);
    strata::vk::copy_d2h(htop.data(), (void*)(uintptr_t) strata_vk_compat::off((void*) top), (uint64_t) S * 4, nullptr);
    uint64_t maxe = 0;
    for (int i = 0; i < S; ++i) if ((uint64_t) htop[i] > maxe) maxe = (uint64_t) htop[i];
    const uint64_t to = strata_vk_compat::off((void*) top), wo = strata_vk_compat::off((void*) w);
    const uint64_t tb = tab ? strata_vk_compat::off((void*) tab) : to;
    const uint64_t sgt = sg_t ? strata_vk_compat::off((void*) sg_t) : to;
    const uint64_t sut = su_t ? strata_vk_compat::off((void*) su_t) : to;
    const uint64_t sdt = sd_t ? strata_vk_compat::off((void*) sd_t) : to;
    const uint64_t bl = strata_vk_compat::off((void*) blob), tk = strata_vk_compat::off((void*) tok);
    const uint64_t iv = strata_vk_compat::off((void*) inv), sgg = strata_vk_compat::off((void*) sg);
    const uint64_t suu = strata_vk_compat::off((void*) su), wtt = strata_vk_compat::off((void*) wt);
    const uint64_t bufs[14] = {to, to, to, wo, tb, sgt, sut, sdt, bl, tk, iv, sgg, suu, wtt};
    const uint64_t sK = (uint64_t) S * 4;
    const uint64_t tspan = (maxe + 1) * 8;
    const uint64_t sspan = (maxe + 1) * 4;   // the sg/su/sd tables: same E, f32
    const uint64_t sizes[14] = {4, 4, sK, sK,
                                tab ? tspan : 4, sg_t ? sspan : 4, su_t ? sspan : 4, sd_t ? sspan : 4,
                                (uint64_t) S * 8, sK, sK, sK, sK, sK};
    struct { uint32_t E, K, T, shape; float scale; uint32_t S, K2, has_sg, has_su, has_sd, p2, p3; } pc{
        0, (uint32_t) K, 0, 2u, 0.0f, (uint32_t) S, (uint32_t) K,
        (uint32_t) (sg_t != nullptr), (uint32_t) (su_t != nullptr), (uint32_t) (sd_t != nullptr), 0, 0};
    const uint32_t rw = (1u << 8) | (1u << 9) | (1u << 10) | (1u << 11) | (1u << 12) | (1u << 13);
    strata::vk::kernel_launch_sized_rw(pl(), 1, bufs, sizes, rw, 14, &pc);
}

}  // namespace ik2::k
