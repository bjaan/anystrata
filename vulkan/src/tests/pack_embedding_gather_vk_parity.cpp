// vulkan/src/tests/pack_embedding_gather_vk_parity.cpp — strata::kernels::embedding_gather_dev on Vulkan, exact.
//
// The contract is src/kernels/cuda/verify_kernels.cu:556's kernel with its launcher at :1498. Qwen4-35B-A3B's
// token_embd.weight is IQ4_NL (measured from its GGUF header), so prefill.cpp:2555 takes the quantized branch and
// calls this for every token.
//
//     per_byte = 8 / code_bits;  mask = (1 << code_bits) - 1
//     code = (c[i/per_byte] >> ((i%per_byte)*code_bits)) & mask
//     group = i / group_elems
//     out[t*n + i] = (code + code_bias) * scales[group]  (+ offsets[group] when present)
//
// THREE things this test pins, each a way a plausible port goes wrong while looking right:
//   1. THE BIAS IS ADDED TO THE CODE BEFORE the scale multiply. Adding it afterwards would scale the bias too — a
//      systematic offset on every element, which is exactly what a dequantizer must not have.
//   2. THE BIT PACKING. IQ4_NL is 4 bits, so TWO elements share a byte; an off-by-one in the shift or the mask
//      reads the neighbouring element's code. The test uses codes that differ between adjacent nibbles.
//   3. THE OPTIONAL OFFSETS. A null offsets pointer adds zero rather than reading garbage — and the launcher binds
//      the scales in its place, so a port that ignored has_offsets would add the SCALES as offsets.
#include "strata/kernels/verify_kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace strata;

namespace {

// The reference: the same dequantization, element by element.
void ref_gather(const std::vector<uint8_t>& codes, const std::vector<float>& scales,
                const std::vector<float>* offsets, const std::vector<int32_t>& tokens, int n_tok, int64_t n,
                int code_bits, int code_bias, int group_elems, uint64_t row_codes, uint64_t row_groups,
                std::vector<float>& out) {
    const uint32_t per_byte = 8u / (uint32_t) code_bits;
    const uint32_t mask = (1u << code_bits) - 1u;
    for (int t = 0; t < n_tok; ++t) {
        const uint64_t token = (uint64_t)(uint32_t) tokens[(size_t) t];
        for (int64_t i = 0; i < n; ++i) {
            const uint64_t byte_i = token * row_codes + (uint64_t) (i / per_byte);
            const int code = int((codes[(size_t) byte_i] >> ((i % (int64_t) per_byte) * code_bits)) & mask);
            const uint64_t group = token * row_groups + (uint64_t) ((uint64_t) i / (uint64_t) group_elems);
            float product = float(code + code_bias) * scales[(size_t) group];
            if (offsets != nullptr) product += (*offsets)[(size_t) group];
            out[(size_t) t * (size_t) n + (size_t) i] = product;
        }
    }
}

int run_case(const char* name, bool with_offsets, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> u(-0.05f, 0.05f);

    // IQ4_NL: 4 bits per code, two to a byte. group_elems 32 is the usual grouping.
    const int64_t n = 256;
    const int code_bits = 4, code_bias = -8, group_elems = 32;
    const int n_tok = 4;
    const uint64_t row_codes = (uint64_t) n / 2;          // one byte per two elements
    const uint64_t row_groups = (uint64_t) n / group_elems;

    std::vector<uint8_t> codes((size_t) 16 * row_codes);   // enough rows for any token id
    for (auto& v : codes) v = uint8_t(byte_d(rng));
    std::vector<float> scales((size_t) 16 * row_groups);
    for (auto& v : scales) v = u(rng);
    std::vector<float> offsets;
    if (with_offsets) {
        offsets.assign((size_t) 16 * row_groups, 0.0f);
        for (auto& v : offsets) v = u(rng) * 10.0f;
    }
    std::vector<int32_t> tokens((size_t) n_tok);
    // Token ids stay below n_tok: the launcher declares the codes span as n_tok*row_codes, so an id outside that
    // range reads past the declared buffer. The real caller's ids are always valid rows.
    for (auto& v : tokens) v = int32_t(rng() % (uint32_t) n_tok);

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t s_codes = (row_codes * 16 + 3) & ~(uint64_t) 3;
    const uint64_t s_scales = (uint64_t) 16 * row_groups * 4, s_tok = (uint64_t) n_tok * 4;
    const uint64_t s_out = (uint64_t) n_tok * n * 4;
    const uint64_t dc = arena.alloc(s_codes), ds = arena.alloc(s_scales);
    const uint64_t do_ = with_offsets ? arena.alloc(s_scales) : ds;
    const uint64_t dt = arena.alloc(s_tok), dout = arena.alloc(s_out);
    vk::copy_h2d((void*)(uintptr_t) dc, codes.data(), s_codes, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) ds, scales.data(), s_scales, (void*) nullptr);
    if (with_offsets) vk::copy_h2d((void*)(uintptr_t) do_, offsets.data(), s_scales, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dt, tokens.data(), s_tok, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dout, 0xFE, s_out, (void*) nullptr);

    kernels::embedding_gather_dev((const uint8_t*) strata_vk_compat::wrap((vk::DevicePtr) dc),
                                  (const float*) strata_vk_compat::wrap((vk::DevicePtr) ds),
                                  with_offsets ? (const float*) strata_vk_compat::wrap((vk::DevicePtr) do_) : nullptr,
                                  (const int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dt), n_tok, n, code_bits,
                                  code_bias, group_elems, row_codes, row_groups,
                                  (float*) strata_vk_compat::wrap((vk::DevicePtr) dout), (void*) nullptr);

    std::vector<float> got((size_t) n_tok * (size_t) n, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dout, s_out, (void*) nullptr);

    std::vector<float> want((size_t) n_tok * (size_t) n, 0.0f);
    ref_gather(codes, scales, with_offsets ? &offsets : nullptr, tokens, n_tok, n, code_bits, code_bias, group_elems,
               row_codes, row_groups, want);

    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    for (size_t i = 0; i < want.size(); ++i) {
        uint32_t a, b;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &want[i], 4);
        // ±0 compares equal: 0 * scale takes the sign of scale, so CUDA and this can disagree on the zero's sign
        // without either being wrong. Anything beyond that is a real difference.
        if (std::fabs((double) got[i] - (double) want[i]) > 0.0 && !(got[i] == 0.0f && want[i] == 0.0f)) {
            if (!seen) { first_at = i; seen = true; }
            ++bad;
        }
    }

    if (seen) {
        uint32_t a, b;
        std::memcpy(&a, &got[first_at], 4);
        std::memcpy(&b, &want[first_at], 4);
        std::printf("    [gather] i=%zu got 0x%08X (%.6g) want 0x%08X (%.6g)\n", first_at, a, got[first_at], b,
                    want[first_at]);
        // The inputs at that element, so a wrong code can be told from a wrong scale.
        const uint32_t per_byte = 8u / (uint32_t) code_bits;
        const int t = int(first_at / (size_t) n);
        const int64_t i = int64_t(first_at) % n;
        const uint64_t token = (uint64_t)(uint32_t) tokens[(size_t) t];
        const uint64_t byte_i = token * row_codes + (uint64_t) (i / per_byte);
        std::printf("    [gather]   t=%d i=%lld token=%llu byte 0x%02X scale %.6g group %llu\n", t,
                    (long long) i, (unsigned long long) token, codes[(size_t) byte_i],
                    scales[(size_t) (token * row_groups + (uint64_t) ((uint64_t) i / (uint64_t) group_elems))],
                    (unsigned long long) (token * row_groups + (uint64_t) ((uint64_t) i / (uint64_t) group_elems)));
    }
    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool pass = bad == 0;
    std::printf("%-34s n_tok %d: %s%s %s\n", name, n_tok, pass ? "bit-exact" : "MISMATCH", note.c_str(),
                pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_embedding_gather_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_embedding_gather_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // unbuffered: a crash loses buffered output
    // Without offsets: the common case, and the one where a port ignoring has_offsets would add the scales.
    bad += run_case("embedding_gather_dev (no offsets)", false, 11);
    // With offsets: the per-group offset must be ADDED, not multiplied or ignored.
    bad += run_case("embedding_gather_dev (offsets)", true, 23);

    std::printf("pack_embedding_gather_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}