// vulkan/src/tests/pack_to_f16_vk_parity.cpp — strata::prefill::to_f16 on Vulkan, BIT-EXACT.
//
// The contract is src/prefill/kernels.cu:2083's to_f16_kernel: y[i] = hf(x[i]) where hf is
// __half_as_ushort(__float2half_rn(f)) (:44).  Rounding a finite f32 to f16 is a deterministic
// function of the input bits — there is no accumulation order to match, unlike rms_rows — so this
// test compares WORDS, not a relative band.  A tolerance here would hide an encoder bug.
//
// The reference is the host's own RNE conversion, spelled the same way the in-tree .comp spells it:
// sign/exp/man with round-to-nearest-even and the subnormal shift-and-round path.  Both sides are
// checked against a third spelling (the hardware cvtps_ph via SSE2) on the finite range, so the test
// is not merely self-consistent.
//
// Values beyond f16's range are included on purpose: CUDA's hf() OVERFLOWS TO INFINITY rather than
// saturating (the HIP build's hf_sat() is a different function and is not what this ports).  Getting
// that backwards would be a silent wrong-answer bug, so the boundary is pinned explicitly.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif

using namespace strata;

namespace {

// The hardware spelling: CUDA __float2half_rn on x86-64 is SSE2 cvtps_ph, RNE, no flush.
uint16_t hw_f16(float f) {
    const __m128 v = _mm_load_ss(&f);
    const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return (uint16_t) _mm_extract_epi16(h, 0);
}

// The reference spelling: the same algorithm the .comp carries, written independently here.
uint16_t ref_f16(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    const uint32_t sign = (b >> 16u) & 0x8000u;
    int exp = int((b >> 23u) & 0xFFu) - 127 + 15;
    uint32_t man = b & 0x7FFFFFu;
    // A NaN is exponent-field 0xFF with a nonzero mantissa; an overflow is not.  Testing "man != 0"
    // alone would misread an overflowing finite value as a NaN.  CUDA gives 0x7E00 for qNaN and
    // 0x7C00 for 1e30 — both confirmed against the hardware conversion below.
    if (((b >> 23u) & 0xFFu) == 0xFFu && man != 0u) return (uint16_t) (sign | 0x7E00u);
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    if (exp <= 0) {
        man |= 0x800000u;
        const uint32_t sh = uint32_t(1 - exp) + 13u;
        uint32_t h = (sh >= 32u) ? 0u : (man >> sh);
        const uint32_t rem = (sh >= 32u) ? 0u : (man & ((1u << sh) - 1u));
        if (sh < 32u && (rem > (1u << (sh - 1u)) || (rem == (1u << (sh - 1u)) && (h & 1u) != 0u))) h++;
        return (uint16_t) (sign | h);
    }
    uint32_t hman = man >> 13u;
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hman & 1u) != 0u)) {
        hman++;
        if (hman == 0x400u) { hman = 0u; exp++; if (exp >= 31) return (uint16_t) (sign | 0x7C00u); }
    }
    return (uint16_t) (sign | (uint32_t(exp) << 10u) | hman);
}

int run_case(const char* name, const std::vector<float>& x) {
    const int64_t n = (int64_t) x.size();
    vk::Arena& a = vk::Arena::instance();
    const uint64_t sx = (uint64_t) n * 4, sy = (uint64_t) n * 4;
    const uint64_t dx = a.alloc(sx), dy = a.alloc(sy);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), sx, nullptr);
    vk::fill_d((void*)(uintptr_t) dy, 0xFE, sy, nullptr);

    // X must be the WRAPPED arena pointer, not the host vector: the launcher resolves arguments
    // through strata_vk_compat::off(), which only understands arena offsets.  Passing x.data()
    // hands it a raw host address and the runtime rejects it as crossing a piece.
    prefill::to_f16((const float*) strata_vk_compat::wrap((vk::DevicePtr) dx),
                    (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dy), n, nullptr);

    std::vector<uint32_t> got((size_t) n, 0u);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dy, sy, nullptr);

    long long mismatch_hw = 0, mismatch_ref = 0;
    size_t first_at = 0;
    bool seen = false;
    for (int64_t i = 0; i < n; ++i) {
        const uint16_t g = (uint16_t) (got[(size_t) i] & 0xFFFFu);
        const uint16_t h = hw_f16(x[(size_t) i]);
        const uint16_t r = ref_f16(x[(size_t) i]);
        if (g != h) { if (!seen) { first_at = (size_t) i; seen = true; } ++mismatch_hw; }
        if (g != r) ++mismatch_ref;
    }
    const bool pass = mismatch_hw == 0 && mismatch_ref == 0;
    // The trailing note is a std::string; %s takes const char*, so spell it out rather than passing
    // the temporary directly (a dangling pointer once the ternary's lifetime ends).
    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    std::printf("%-26s n %6lld: vs hardware %s, vs reference %s%s %s\n", name, (long long) n,
                mismatch_hw ? "MISMATCH" : "bit-exact", mismatch_ref ? "MISMATCH" : "bit-exact",
                note.c_str(), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_to_f16_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_to_f16_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    // Sanity first: the two host spellings must agree, or the test proves nothing.
    {
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> u(-1e5f, 1e5f);
        long long disagree = 0;
        for (int i = 0; i < 200000; ++i) {
            const float v = u(rng);
            if (hw_f16(v) != ref_f16(v)) ++disagree;
        }
        std::printf("%-26s 200000 samples: %s\n", "reference check",
                    disagree ? "HOST SPELLINGS DISAGREE" : "hardware == reference");
        if (disagree) { std::printf("pack_to_f16_vk_parity FAIL\n"); return 1; }
    }

    int bad = 0;
    // Random finite values across the normal range.
    {
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> u(-8.0f, 8.0f);
        std::vector<float> x(65536);
        for (auto& v : x) v = u(rng);
        bad += run_case("to_f16 (random)", x);
    }
    // The grid-stride boundary: more elements than 4096 blocks * 256 threads, so some threads run
    // twice.  A port that dropped the stride would leave the tail unwritten.
    {
        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> u(-3.0f, 3.0f);
        std::vector<float> x(4096 * 256 * 3 + 7);
        for (auto& v : x) v = u(rng);
        bad += run_case("to_f16 (grid-stride)", x);
    }
    // The f16 range boundary: CUDA's hf() overflows to infinity rather than saturating.
    {
        std::vector<float> x = {0.0f, -0.0f, 1.0f, -1.0f, 65504.0f, 65520.0f, 70000.0f,
                                -65504.0f, -70000.0f, 1e30f, -1e30f,
                                std::numeric_limits<float>::denorm_min(), 6.1e-5f, 5.96e-8f};
        bad += run_case("to_f16 (boundaries)", x);
    }
    // Subnormals: the shift-and-round path in the encoder.
    {
        std::vector<float> x;
        for (int i = 1; i < 64; ++i) x.push_back((float) i * 5.96e-8f);
        bad += run_case("to_f16 (subnormal)", x);
    }
    // NaN must survive as a NaN, NOT collapse to infinity.  exp all ones covers both an overflow and a
    // NaN; they differ only in the mantissa, and an encoder that returns 0x7C00 for either turns a NaN
    // into an infinity.  Measured against CUDA's __float2half_rn (the hardware column), qNaN gives
    // 0x7E00.  This case exists because sums_to_f16 caught exactly that defect in a shared encoder.
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> x = {nan, -nan, nan * 0.0f, 1.0f, nan};
        bad += run_case("to_f16 (NaN kept)", x);
    }

    std::printf("pack_to_f16_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}