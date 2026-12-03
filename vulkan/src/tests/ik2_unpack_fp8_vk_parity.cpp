// vulkan/src/tests/ik2_unpack_fp8_vk_parity.cpp — ik2::k::unpack_kv_fp8_to_f16 at the CUDA
// test's own law (tests/ik2_kernels_test.cu:1872-1893): all 254 finite E4M3FN byte values
// -> BIT-for-bit equality vs the exact FP16 of the decoded value, and the ring-wrap slot
// mapping. At scale 1.0 the f16 -> f32 -> *1 -> f16 round trip is lossless, so the output
// word must equal e4m3fn_to_f16(byte) exactly (CUDA's e4m3fn_to_f32 = widen(e4m3fn_to_f16),
// the non-890 arm the validation ran). At scale s the reference is f2h(h2f(f16) * s).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif

using namespace strata;

namespace {

uint16_t f2h_rne(float f) {
    const __m128 v = _mm_load_ss(&f);
    const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return (uint16_t) _mm_extract_epi16(h, 0);
}
float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) return (sign ? -1.0f : 1.0f) * std::ldexp((float) m, -24);
    if (e == 31) return m ? NAN : (sign ? -INFINITY : INFINITY);
    return (sign ? -1.0f : 1.0f) * std::ldexp(1.0f + (float) m / 1024.0f, (int) e - 15);
}
uint16_t e4m3_to_f16(uint8_t q) {   // CUDA e4m3fn_to_f16's non-890 arm (:97)
    const uint16_t sign = (uint16_t) (q & 0x80u) << 8;
    const uint32_t mag = q & 0x7Fu;
    if (mag == 0x7Fu) return sign | 0x7FFFu;
    if (mag < 8u) { const uint16_t kSub[8] = {0,0x1800,0x1C00,0x1E00,0x2000,0x2100,0x2200,0x2300};
        return sign | kSub[mag]; }
    return sign | (uint16_t) ((mag << 7) + 0x2000u);
}

int run_byte_domain(float scale) {
    const int KD = 256;   // one row of every byte value
    std::vector<uint8_t> bytes(KD);
    for (int i = 0; i < KD; ++i) bytes[i] = (uint8_t) i;
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t dk = ar.alloc(KD), dv = ar.alloc(KD), dok = ar.alloc((uint64_t) KD * 2),
                   dov = ar.alloc((uint64_t) KD * 2);
    vk::copy_h2d((void*)(uintptr_t) dk, bytes.data(), KD, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dv, bytes.data(), KD, nullptr);
    vk::fill_d((void*)(uintptr_t) dok, 0xFE, (uint64_t) KD * 2, nullptr);
    vk::fill_d((void*)(uintptr_t) dov, 0xFE, (uint64_t) KD * 2, nullptr);
    ik2::k::unpack_kv_fp8_to_f16((const uint8_t*) strata_vk_compat::wrap((vk::DevicePtr) dk),
                                 (const uint8_t*) strata_vk_compat::wrap((vk::DevicePtr) dv),
                                 0, 0, 1, KD, scale, scale,
                                 (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dok),
                                 (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dov), nullptr);
    std::vector<uint16_t> gk(KD), gv(KD);
    vk::copy_d2h(gk.data(), (void*)(uintptr_t) dok, (uint64_t) KD * 2, nullptr);
    vk::copy_d2h(gv.data(), (void*)(uintptr_t) dov, (uint64_t) KD * 2, nullptr);
    long long diffs = 0;
    int shown = 0;
    for (int i = 0; i < KD; ++i) {
        if (i == 0x7F || i == 0xFF) continue;   // the NaN bytes (0x7F / 0xFF): CUDA returns finite 0x7FFF; skip per the cache-has-no-NaN law
        const uint16_t want = scale == 1.0f ? e4m3_to_f16((uint8_t) i)
                                            : f2h_rne(h2f(e4m3_to_f16((uint8_t) i)) * scale);
        if (gk[i] != want || gv[i] != want) {
            ++diffs;
            if (shown++ < 5) std::printf("  byte %02x: got %04x/%04x want %04x\n", i, gk[i], gv[i], want);
        }
    }
    std::printf("unpack_kv_fp8 byte-domain scale=%g: %s (%lld diffs)\n", scale, diffs ? "FAIL" : "PASS", diffs);
    return diffs ? 1 : 0;
}

int run_ring() {
    // kv_cap=4 slots, k0=2, nk=6: rows read slots 2,3,0,1,2,3 (the wrap)
    const int KD = 8, cap = 4, nk = 6;
    std::vector<uint8_t> cache((size_t) cap * KD);
    for (int i = 0; i < cap * KD; ++i) cache[i] = (uint8_t) (i + 1);   // nonzero finite bytes
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t dk = ar.alloc(cache.size()), dok = ar.alloc((uint64_t) nk * KD * 2);
    vk::copy_h2d((void*)(uintptr_t) dk, cache.data(), cache.size(), nullptr);
    vk::fill_d((void*)(uintptr_t) dok, 0xFE, (uint64_t) nk * KD * 2, nullptr);
    ik2::k::unpack_kv_fp8_to_f16((const uint8_t*) strata_vk_compat::wrap((vk::DevicePtr) dk),
                                 (const uint8_t*) strata_vk_compat::wrap((vk::DevicePtr) dk),
                                 cap, 2, nk, KD, 1.0f, 1.0f,
                                 (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dok), nullptr, nullptr);
    std::vector<uint16_t> got((size_t) nk * KD);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dok, (uint64_t) got.size() * 2, nullptr);
    long long diffs = 0;
    for (int j = 0; j < nk; ++j)
        for (int d = 0; d < KD; ++d) {
            const int slot = (2 + j) % cap;
            if (got[(size_t) j * KD + d] != e4m3_to_f16(cache[(size_t) slot * KD + d])) ++diffs;
        }
    std::printf("unpack_kv_fp8 ring wrap k0=2 nk=%d cap=%d: %s (%lld diffs)\n", nk, cap, diffs ? "FAIL" : "PASS", diffs);
    return diffs ? 1 : 0;
}

}  // namespace

int main() {
    int bad = 0;
    bad += run_byte_domain(1.0f);
    bad += run_byte_domain(0.5f);
    bad += run_ring();
    std::printf("ik2_unpack_fp8_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
