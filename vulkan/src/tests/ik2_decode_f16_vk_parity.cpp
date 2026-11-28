// vulkan/src/tests/ik2_decode_f16_vk_parity.cpp — ik2::k::decode_f16 on Vulkan, at the
// in-tree bound. tests/ik2_kernels_test.cu's decode leg (567-592) is the contract: device F16
// = "the value rounded" vs the host decode (|h2f(got) - want| <= 4.9e-4*|want| + 6e-8, exact
// for NVFP4). The port does its own RNE encode (f16_rn_bits, the to_f16 law), so the honest
// assertion here is stronger and free: bit-for-bit against the SSE2 round-to-nearest-even of
// decode_host's f32 — the same instruction CUDA's __float2half_rn compiles to on x86-64.
// Random blocks per format (finite moderate scales, the CUDA test's rule), every ggml type id
// ik2 decodes: Q8_0, Q5_K, Q6_K, IQ3_XXS, IQ4_XS, NVFP4.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"   // wrap(): the launcher takes compat device pointers (kPtrBias)

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif

using namespace strata;

namespace {

uint16_t f2h_rne(float f) {   // CUDA __float2half_rn on x86-64: SSE2 cvtps_ph, RNE, no flush
    const __m128 v = _mm_load_ss(&f);
    const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return (uint16_t) _mm_extract_epi16(h, 0);
}

constexpr int kTypes[] = {ik2::k::kQ8_0, ik2::k::kQ5_K, ik2::k::kQ6_K,
                          ik2::k::kIQ3_XXS, ik2::k::kIQ4_XS, ik2::k::kNVFP4};

// random blocks of `type` whose f16 scales are finite and moderate (ik2_kernels_test.cu:597:
// "random blocks of the type whose F16 scales are finite and moderate"): fill the whole block
// with random bytes, then overwrite the scale fields with finite moderate f16 patterns so no
// decode path sees an inf/NaN scale.
void rand_blocks(std::mt19937& rng, int type, std::vector<uint8_t>& raw, size_t n_blocks) {
    std::uniform_int_distribution<int> byte(0, 255);
    raw.assign(n_blocks * ik2::k::block_bytes(type), 0);
    for (auto& v : raw) v = (uint8_t) byte(rng);
    auto put_h = [&](size_t off, uint16_t h) { raw[off] = (uint8_t) h; raw[off + 1] = (uint8_t) (h >> 8); };
    // moderate f16: exponent 112..126 (2^-15..2^-1), random small mantissa
    auto moderate = [&]() { uint16_t e = (uint16_t) (112 + rng() % 15); return (uint16_t) ((e << 10) | (rng() & 0x3FF)); };
    for (size_t b = 0; b < n_blocks; ++b) {
        const size_t o = b * ik2::k::block_bytes(type);
        switch (type) {
            case ik2::k::kQ8_0:  put_h(o, moderate()); break;
            case ik2::k::kQ5_K:  put_h(o, moderate()); put_h(o + 2, moderate()); break;
            case ik2::k::kQ6_K:  put_h(o + 208, moderate()); break;
            case ik2::k::kIQ3_XXS: put_h(o, moderate()); break;
            case ik2::k::kIQ4_XS: put_h(o, moderate()); break;
            case ik2::k::kNVFP4:   // e4m3 block scales: cap the exponent field so ue4m3 stays <= 448
                for (int s = 0; s < 4; ++s) raw[o + s] = (uint8_t) (raw[o + s] & 0x7E);  // no NaN, no 0x7F
                break;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool selftest = argc > 1 && std::strcmp(argv[1], "--selftest") == 0;
    (void) selftest;
    const size_t n_blocks = 512;

    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "ik2_decode_f16_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "ik2_decode_f16_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    std::mt19937 rng(20261127);
    long long total = 0, exact = 0, mism = 0;
    for (const int type : kTypes) {
        std::vector<uint8_t> raw;
        rand_blocks(rng, type, raw, n_blocks);
        const size_t n = n_blocks * (size_t) ik2::k::block_values(type);

        std::vector<float> hostf(n);
        ik2::k::decode_host(type, raw.data(), n, hostf.data());
        std::vector<uint16_t> want(n);
        for (size_t i = 0; i < n; ++i) want[i] = f2h_rne(hostf[i]);

        vk::Arena& a = vk::Arena::instance();
        const uint64_t bs = ((raw.size() + 3) / 4) * 4, os = n * 2;
        const uint64_t db = a.alloc(bs), dout16 = a.alloc(os);
        vk::copy_h2d((void*)(uintptr_t) db, raw.data(), raw.size(), nullptr);
        vk::fill_d((void*)(uintptr_t) dout16, 0xFE, os, nullptr);

        ik2::k::decode_f16(type, (const uint8_t*) strata_vk_compat::wrap((strata::vk::DevicePtr) db), n,
                         (uint16_t*) strata_vk_compat::wrap((strata::vk::DevicePtr) dout16), nullptr);

        std::vector<uint16_t> got(n / 2 * 2);
        vk::copy_d2h(got.data(), (void*)(uintptr_t) dout16, os, nullptr);

        long long bad = 0; size_t at = 0;
        for (size_t i = 0; i < n; ++i) {
            if (got[i] != want[i]) { if (!bad) at = i; ++bad; }
        }
        total += (long long) n; exact += (long long) (n - bad); mism += bad;
        std::printf("decode_f16 type %2d: %zu blocks, %zu values, bit-exact %zu, first diff at %zu (want %04X got %04X)\n",
                    type, n_blocks, n, n - (size_t) bad, bad ? at : 0,
                    bad ? want[at] : 0, bad ? got[at] : 0);
        if (bad) break;
    }

    const bool pass = mism == 0 && total > 0;
    std::printf("ik2_decode_f16_vk_parity %s (%lld values, %lld exact)\n", pass ? "PASS" : "FAIL", total, exact);
    return pass ? 0 : 1;
}
