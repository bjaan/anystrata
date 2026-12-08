// vulkan/src/tests/pack_s2_gemv_q8_vk_parity.cpp — strata::kernels::s2_gemv_q8 and quantize_q8_0 on Vulkan.
//
// The contract is src/kernels/cuda/s2_gemv_q8.cu:17's kernel with its launcher at :77, and
// quantize_act.cu:47's with its launcher at :259. ple_block calls them in sequence when the PLE key is quantized —
// Qwen4-35B-A3B's case, since its GGUF ships IQ quants.
//
//     quantize_q8_0: per 32-element block, amax = max|x|; d32 = amax/127 stored as fp16;
//                    q = rint((double)x / (double)d32) clamped to [-128, 127]
//     s2_gemv_q8:    per output row, over quads of four weight elements:
//                    w = ((byte >> 2k) & 3) - 1, times the S2 group scale
//                    a += w * (int8 activation * its block's fp16 scale)
//                    four accumulators folded as (a0+a1)+(a2+a3), then a shared-memory halving tree
//
// FOUR things this test pins, each a way a plausible port goes wrong while looking right:
//   1. THE TWO-BIT WEIGHTS ARE SIGNED: the field minus 1, giving -1..2. Reading them unsigned would shift every
//      product by one scale — a systematic bias, not noise.
//   2. THE DIVISION IS IN DOUBLE and rounds to nearest with ties away. A float division differs on values near a
//      rounding boundary, which is exactly where quantization errors concentrate.
//   3. FOUR SEPARATE ACCUMULATORS folded as (a0+a1)+(a2+a3). A single accumulator folds in a different order.
//   4. AN ALL-ZERO BLOCK IS WRITTEN EXPLICITLY — fp16 zero and 32 zeros — not skipped. ggml leaves it zeroed and
//      the byte layout must stay deterministic.
#include "strata/kernels/s2_gemv_q8.hpp"
#include "strata/kernels/quantize_act.hpp"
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

constexpr int QK_S2 = 64, QK8_0 = 32;

uint16_t ref_f16(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    const uint32_t sign = (b >> 16u) & 0x8000u;
    int exp = int((b >> 23u) & 0xFFu) - 127 + 15;
    uint32_t man = b & 0x7FFFFFu;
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
    return (uint16_t) (sign | ((uint32_t) exp << 10u) | hman);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 31, man = h & 1023;
    if (exp == 0) {
        if (man == 0) { float z = 0.0f; std::memcpy(&z, &sign, 4); return z; }
        uint32_t m = man << 22;
        int e = 1 - 15;
        while ((m & 0x40000000u) == 0u) { m <<= 1; --e; }
        m &= 0x7FFFFFu;
        const uint32_t bits = sign | ((uint32_t) (e + 127) << 23) | m;
        float r; std::memcpy(&r, &bits, 4); return r;
    }
    if (exp == 31) { const uint32_t b = sign | 0x7F800000u | (man << 13); float r; std::memcpy(&r, &b, 4); return r; }
    const uint32_t bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    float r; std::memcpy(&r, &bits, 4); return r;
}

// The reference quantizer: per 32-element block, amax/127 as fp16, then rint in DOUBLE.
void ref_quantize(const std::vector<float>& x, std::vector<uint8_t>& blocks) {
    const size_t nb = x.size() / QK8_0;
    blocks.assign(nb * 34, 0xFF);
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < QK8_0; ++i) amax = std::max(amax, std::fabs(x[b * QK8_0 + i]));
        uint8_t* out = blocks.data() + b * 34;
        if (amax == 0.0f) {
            // Written EXPLICITLY rather than skipped: ggml leaves the block zeroed and the layout must stay
            // deterministic for a byte comparison.
            const uint16_t zb = ref_f16(0.0f);
            out[0] = uint8_t(zb & 0xFF);
            out[1] = uint8_t(zb >> 8);
            for (int i = 0; i < QK8_0; ++i) out[2 + i] = 0;
            continue;
        }
        const float d32 = amax / 127.0f;
        const uint16_t d16 = ref_f16(d32);
        out[0] = uint8_t(d16 & 0xFF);
        out[1] = uint8_t(d16 >> 8);
        for (int i = 0; i < QK8_0; ++i) {
            // THE DIVISION IS IN DOUBLE, rounded to nearest with ties away from zero.
            const double rq = double(x[b * QK8_0 + i]) / double(d32);
            double q = (rq >= 0.0) ? std::floor(rq + 0.5) : std::ceil(rq - 0.5);
            if (q > 127.0) q = 127.0;
            if (q < -128.0) q = -128.0;
            out[2 + i] = uint8_t((int8_t) q);
        }
    }
}

int run_quantize(const char* name, int64_t n, bool all_zero, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);

    std::vector<float> x((size_t) n);
    for (auto& v : x) v = all_zero ? 0.0f : u(rng);

    vk::Arena& arena = vk::Arena::instance();
    const uint64_t s_x = (uint64_t) n * 4, s_b = (uint64_t) (n / QK8_0) * 34;
    const uint64_t dx = arena.alloc(s_x), db = arena.alloc(s_b);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), s_x, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) db, 0xFE, s_b, (void*) nullptr);

    kernels::quantize_q8_0((const float*) strata_vk_compat::wrap((vk::DevicePtr) dx),
                           (uint8_t*) strata_vk_compat::wrap((vk::DevicePtr) db), n, (void*) nullptr);

    std::vector<uint8_t> got((size_t) (n / QK8_0) * 34, 0);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) db, s_b, (void*) nullptr);

    std::vector<uint8_t> want;
    ref_quantize(x, want);

    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    for (size_t i = 0; i < want.size(); ++i)
        if (got[i] != want[i]) { if (!seen) { first_at = i; seen = true; } ++bad; }

    if (seen) std::printf("    [quant] byte %zu: got 0x%02X want 0x%02X\n", first_at, got[first_at], want[first_at]);
    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool pass = bad == 0;
    std::printf("%-34s n %lld: %s%s %s\n", name, (long long) n, pass ? "byte-exact" : "MISMATCH", note.c_str(),
                pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// The GEMV: build Q8_0 activation blocks and S2 weight codes by hand, then compare against the reference.
int run_gemv(const char* name, int64_t n_in, int64_t n_out, int tpr, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::uniform_int_distribution<int> byte_d(0, 255);

    // The activation: n_in floats quantized to Q8_0 blocks.
    std::vector<float> x((size_t) n_in);
    for (auto& v : x) v = u(rng);
    std::vector<uint8_t> act;
    ref_quantize(x, act);

    // The weights: S2 codes, one byte per quad of four elements, plus a scale per 64-element group.
    const size_t n_quads = (size_t) n_in / 4;
    std::vector<uint8_t> codes(n_out * n_quads);
    for (auto& v : codes) v = uint8_t(byte_d(rng));
    std::vector<float> scales((size_t) n_out * ((size_t) n_in / QK_S2));
    for (auto& v : scales) v = 0.01f + 0.001f * float(v == 0.0f);

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t s_act = (uint64_t) (n_in / QK8_0) * 34, s_codes = n_out * n_quads;
    const uint64_t s_scales = (uint64_t) n_out * ((size_t) n_in / QK_S2) * 4, s_y = (uint64_t) n_out * 4;
    const uint64_t da = arena.alloc(s_act), dc = arena.alloc(s_codes), ds = arena.alloc(s_scales);
    const uint64_t dy = arena.alloc(s_y);
    vk::copy_h2d((void*)(uintptr_t) da, act.data(), s_act, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dc, codes.data(), s_codes, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) ds, scales.data(), s_scales, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dy, 0xFE, s_y, (void*) nullptr);

    kernels::s2_gemv_q8((const uint8_t*) strata_vk_compat::wrap((vk::DevicePtr) da),
                        (const uint8_t*) strata_vk_compat::wrap((vk::DevicePtr) dc),
                        (const float*) strata_vk_compat::wrap((vk::DevicePtr) ds),
                        (float*) strata_vk_compat::wrap((vk::DevicePtr) dy), n_in, n_out, tpr, (void*) nullptr);

    std::vector<float> got((size_t) n_out, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dy, s_y, (void*) nullptr);

    // The reference: per row, four accumulators over the quads, folded as (a0+a1)+(a2+a3).
    long long bad = 0;
    double worst = 0.0;
    size_t at = 0;
    for (int64_t o = 0; o < n_out; ++o) {
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (size_t q = 0; q < n_quads; ++q) {
            const uint8_t byte = codes[(size_t) o * n_quads + q];
            const float d = scales[(size_t) o * ((size_t) n_in / QK_S2) + (q >> 4)];
            const size_t ablk = (q * 4) / QK8_0;
            const uint16_t dbits = uint16_t(act[ablk * 34] | (act[ablk * 34 + 1] << 8));
            const float dxs = f16_to_f32(dbits);
            const int off = int((q * 4) % QK8_0);
            for (int k = 0; k < 4; ++k) {
                // TWO-BIT SIGNED weights: the field minus 1, giving -1..2.
                const float w = float(((byte >> (2 * k)) & 3) - 1) * d;
                const int8_t xq = (int8_t) act[ablk * 34 + 2 + off + k];
                a[k] += w * (float(xq) * dxs);
            }
        }
        const float want = (a[0] + a[1]) + (a[2] + a[3]);   // the fold order matters
        const double e = std::fabs((double) got[(size_t) o] - (double) want);
        if (e > worst) { worst = e; at = (size_t) o; }
        if (e > 1e-4) ++bad;
    }

    const bool pass = bad == 0;
    std::printf("%-34s n_in %lld n_out %lld: %lld beyond 1e-4, worst %.3e at %zu %s\n", name, (long long) n_in,
                (long long) n_out, bad, worst, at, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_s2_gemv_q8_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_s2_gemv_q8_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // unbuffered: a crash loses buffered output
    // quantize_q8_0: byte-exact, including the all-zero block written explicitly.
    bad += run_quantize("quantize_q8_0", 128, false, 11);
    bad += run_quantize("quantize_q8_0 (all zero)", 128, true, 23);
    // The GEMV at ple_block's threads_per_row of 8, and at a wider one.
    bad += run_gemv("s2_gemv_q8 (tpr=8)", 256, 16, 8, 37);
    bad += run_gemv("s2_gemv_q8 (tpr=64)", 256, 16, 64, 41);

    std::printf("pack_s2_gemv_q8_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}