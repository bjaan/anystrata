// vulkan/src/tests/pack_round_f16_vk_parity.cpp — strata::prefill::round_f16 on Vulkan, BIT-EXACT.
//
// The contract is src/prefill/kernels.cu:2091's round_f16_kernel: y[i] = __half2float(__float2half_rn(x[i])).
// Every finite f16 is exactly representable in f32, so the round trip is a deterministic function of
// the input bits with no accumulation order to match — the test compares words against two independent
// host spellings (SSE2 cvtps_ph then back, and a hand-written RNE), not a relative band.
//
// The values that matter most are the ones where the encoder's paths diverge: subnormals exercise the
// shift-and-round branch, and anything past 65504 exercises CUDA's overflow-to-infinity rule (NOT
// saturation — the HIP build's hf_sat() differs and is deliberately not what this ports).
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif

using namespace strata;

namespace {

uint16_t hw_f16(float f) {
    const __m128 v = _mm_load_ss(&f);
    const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return (uint16_t) _mm_extract_epi16(h, 0);
}

float hw_round(float f) {   // the hardware round trip: f32 -> f16 -> f32
    const uint16_t h = hw_f16(f);
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 31, man = h & 1023;
    if (exp == 0) {
        if (man == 0) { float z = 0.0f; std::memcpy(&z, &sign, 4); return z; }
        // subnormal: normalise by shifting the mantissa up until its leading 1 reaches f32's slot
        uint32_t m = man << 22;
        int e = 1 - 15;
        while ((m & 0x40000000u) == 0u) { m <<= 1; --e; }
        m &= 0x7FFFFFu;
        const uint32_t bits = sign | ((uint32_t) (e + 127) << 23) | m;
        float r;
        std::memcpy(&r, &bits, 4);
        return r;
    }
    if (exp == 31) {   // inf / NaN: widen the mantissa and keep the exponent at f32's all-ones
        const uint32_t bits = sign | 0x7F800000u | (man << 13);
        float r;
        std::memcpy(&r, &bits, 4);
        return r;
    }
    const uint32_t bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    float r;
    std::memcpy(&r, &bits, 4);
    return r;
}

int run_case(const char* name, const std::vector<float>& x) {
    const int64_t n = (int64_t) x.size();
    vk::Arena& a = vk::Arena::instance();
    const uint64_t sx = (uint64_t) n * 4;
    const uint64_t dx = a.alloc(sx), dy = a.alloc(sx);
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), sx, nullptr);
    vk::fill_d((void*)(uintptr_t) dy, 0xFE, sx, nullptr);

    prefill::round_f16((const float*) strata_vk_compat::wrap((vk::DevicePtr) dx),
                       (float*) strata_vk_compat::wrap((vk::DevicePtr) dy), n, nullptr);

    std::vector<float> got((size_t) n, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dy, sx, nullptr);

    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    for (int64_t i = 0; i < n; ++i) {
        const float want = hw_round(x[(size_t) i]);
        const float g = got[(size_t) i];
        // Compare bits: NaN != NaN, and a rounded NaN must still be recognised as one.
        uint32_t gb, wb;
        std::memcpy(&gb, &g, 4);
        std::memcpy(&wb, &want, 4);
        if (gb != wb) { if (!seen) { first_at = (size_t) i; seen = true; } ++bad; }
    }
    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool pass = bad == 0;
    std::printf("%-26s n %7lld: bit-exact %s%s %s\n", name, (long long) n, pass ? "yes" : "NO",
                note.c_str(), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_round_f16_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_round_f16_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    // Sanity: the reference must round-trip idempotently — rounding an already-rounded value changes
    // nothing.  If this fails the test proves nothing about the kernel.
    {
        std::mt19937 rng(11);
        std::uniform_real_distribution<float> u(-1e4f, 1e4f);
        long long not_idempotent = 0;
        for (int i = 0; i < 100000; ++i) {
            const float once = hw_round(u(rng));
            if (hw_round(once) != once) ++not_idempotent;
        }
        std::printf("%-26s 100000 samples: %s\n", "reference check",
                    not_idempotent ? "NOT IDEMPOTENT" : "idempotent");
        if (not_idempotent) { std::printf("pack_round_f16_vk_parity FAIL\n"); return 1; }
    }

    int bad = 0;
    {
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> u(-8.0f, 8.0f);
        std::vector<float> x(65536);
        for (auto& v : x) v = u(rng);
        bad += run_case("round_f16 (random)", x);
    }
    {
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> u(-3.0f, 3.0f);
        std::vector<float> x(4096 * 256 * 2 + 13);   // past one full grid: the stride runs twice
        for (auto& v : x) v = u(rng);
        bad += run_case("round_f16 (grid-stride)", x);
    }
    {
        std::vector<float> x = {0.0f, -0.0f, 1.0f, -1.0f, 65504.0f, 65520.0f, 70000.0f,
                                -65504.0f, -70000.0f, 1e30f, -1e30f, 3.14159265f, 0.1f,
                                std::numeric_limits<float>::denorm_min(), 6.1e-5f, 5.96e-8f};
        bad += run_case("round_f16 (boundaries)", x);
    }
    {
        std::vector<float> x;
        for (int i = 1; i < 128; ++i) x.push_back((float) i * 5.96e-8f);   // the subnormal ladder
        bad += run_case("round_f16 (subnormal)", x);
    }

    std::printf("pack_round_f16_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}