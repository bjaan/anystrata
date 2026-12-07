// vulkan/src/tests/pack_f16_to_f32_wide_vk_parity.cpp — strata::prefill::f16_to_f32_wide on Vulkan,
// BIT-EXACT.
//
// The contract is src/prefill/kernels.cu:2678's f16_to_f32_wide_kernel: one thread widens EIGHT f16
// values to eight f32, reading a uint4 and writing two float4s.  Widening f16 -> f32 is exact for
// every finite value (f16 is a subset of f32), so this compares words against an independent host
// spelling rather than a relative band.
//
// Two properties beyond agreement:
//   * The GROUP layout.  Element order within a group must be low-half-then-high-half per uint, four
//     uints to a group.  A port that swapped halves or reordered would still widen correctly but place
//     values wrong — invisible to a single-element test, so the case uses a distinguishable ramp.
//   * The truncated tail.  The launcher passes n/8 GROUPS, so a trailing partial group of fewer than
//     eight f16 values is not processed.  CUDA truncates the same way; this pins that the port does
//     NOT round up and write past what CUDA would.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata;

namespace {

// The reference widening, written independently of the .comp: f16 bits -> f32.
float ref_widen(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 31, man = h & 1023;
    if (exp == 0) {
        if (man == 0) { float z = 0.0f; std::memcpy(&z, &sign, 4); return z; }
        uint32_t m = man << 22;
        int e = 1 - 15;
        while ((m & 0x40000000u) == 0u) { m <<= 1; --e; }   // host side: unbounded is fine here
        m &= 0x7FFFFFu;
        const uint32_t bits = sign | ((uint32_t) (e + 127) << 23) | m;
        float r;
        std::memcpy(&r, &bits, 4);
        return r;
    }
    if (exp == 31) { const uint32_t b = sign | 0x7F800000u | (man << 13); float r; std::memcpy(&r, &b, 4); return r; }
    const uint32_t bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    float r;
    std::memcpy(&r, &bits, 4);
    return r;
}

// Encode an f32 as f16 bits so the test can feed known values through a lossless round trip.
uint16_t enc_f16(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    const uint32_t sign = (b >> 16u) & 0x8000u;
    int exp = int((b >> 23u) & 0xFFu) - 127 + 15;
    uint32_t man = b & 0x7FFFFFu;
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
    return (uint16_t) (sign | ((uint32_t) exp << 10u) | hman);
}

// Run one case over `n` f16 values held in `src16`; the kernel widens the first n/8*8 of them.
int run_case(const char* name, const std::vector<uint16_t>& src16) {
    const int64_t n = (int64_t) src16.size();
    vk::Arena& a = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t ss = (uint64_t) n * 2, sd = (uint64_t) n * 4;
    const uint64_t ds = a.alloc(ss + 64), dd = a.alloc(sd + 64);
    vk::copy_h2d((void*)(uintptr_t) ds, src16.data(), ss, nullptr);
    vk::fill_d((void*)(uintptr_t) dd, 0xFE, sd, nullptr);

    prefill::f16_to_f32_wide((float*) strata_vk_compat::wrap((vk::DevicePtr) dd),
                             (const uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) ds), n, nullptr);

    std::vector<float> got((size_t) n, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dd, sd, nullptr);

    const int64_t whole = (n / 8) * 8;   // what CUDA processes: full groups only
    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    for (int64_t i = 0; i < whole; ++i) {
        const float want = ref_widen(src16[(size_t) i]);
        uint32_t gb, wb;
        std::memcpy(&gb, &got[(size_t) i], 4);
        std::memcpy(&wb, &want, 4);
        if (gb != wb) { if (!seen) { first_at = (size_t) i; seen = true; } ++bad; }
    }
    // The tail past the last full group must be untouched (CUDA truncates n/8).  Compare against the
    // FILL PATTERN, not zero: fill_d(0xFE) writes 0xFEFEFEFE, which is -1.69e+38 as a float, so an
    // untouched tail would fail a `!= 0.0f` check and report a bug that is not there.
    uint32_t filler;
    { const uint8_t b[4] = {0xFE, 0xFE, 0xFE, 0xFE}; std::memcpy(&filler, b, 4); }
    bool tail_dirty = false;
    for (int64_t i = whole; i < n; ++i) {
        uint32_t g;
        std::memcpy(&g, &got[(size_t) i], 4);
        if (g != filler) tail_dirty = true;
    }

    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool pass = bad == 0 && !tail_dirty;
    std::printf("%-28s n %7lld (whole %lld): %s%s%s %s\n", name, (long long) n, (long long) whole,
                pass ? "exact" : "MISMATCH", tail_dirty ? " TAIL-WRITTEN" : "", note.c_str(),
                pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_f16_to_f32_wide_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_f16_to_f32_wide_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // A distinguishable ramp: catches a swapped half or reordered group that a uniform test would miss.
    {
        std::vector<uint16_t> s(8 * 512);
        for (size_t i = 0; i < s.size(); ++i) s[i] = enc_f16((float) (int) i - (int) s.size() / 2);
        bad += run_case("wide (ramp)", s);
    }
    // Random finite values across the normal range.
    {
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> u(-8.0f, 8.0f);
        std::vector<uint16_t> s(65536);
        for (auto& v : s) v = enc_f16(u(rng));
        bad += run_case("wide (random)", s);
    }
    // Many groups: exercises the grid beyond one block.
    {
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> u(-3.0f, 3.0f);
        std::vector<uint16_t> s(256 * 256 * 4);
        for (auto& v : s) v = enc_f16(u(rng));
        bad += run_case("wide (many groups)", s);
    }
    // A partial trailing group: n not a multiple of eight must leave the tail untouched.
    {
        std::vector<uint16_t> s;
        for (int i = 0; i < 100; ++i) s.push_back(enc_f16((float) i * 0.25f));   // 12 full groups + 4 left
        bad += run_case("wide (partial tail)", s);
    }
    // The f16 range boundaries, including subnormals and overflow-to-infinity.
    {
        std::vector<float> vals = {0.0f, -0.0f, 1.0f, -1.0f, 65504.0f, 70000.0f, -70000.0f,
                                   1e-30f, std::numeric_limits<float>::denorm_min(), 6.1e-5f, 5.96e-8f};
        std::vector<uint16_t> s;
        for (auto f : vals) s.push_back(enc_f16(f));
        while (s.size() % 8 != 0) s.push_back(0);   // pad to whole groups
        bad += run_case("wide (boundaries)", s);
    }

    std::printf("pack_f16_to_f32_wide_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}