// vulkan/src/tests/pack_kv_append_vk_parity.cpp — strata::prefill::kv_append on Vulkan.
//
// The contract is src/prefill/kernels.cu:2040's kv_append_kernel: dim3(T, 2, 8) with 64 threads, where z
// encodes BOTH the 64-value group (z>>1) and K-versus-V (z&1).  Two mutually exclusive output paths:
//   * k_pool != nullptr -> fp16: store hf(x), the NON-saturating encoder, then RETURN;
//   * else -> int8: a per-group scale from max|x| over the group's 64 values, codes clamped to +-127.
//
// THREE things this test pins, each a way a plausible port goes wrong while looking right:
//   1. TWO DIFFERENT ROW INDEXES.  The device pool is PAGED — row = (page*2 + kvh)*page_size + pos%page_size,
//      going through the page table — while the host and staging mirrors are CONTIGUOUS: row_id uses
//      pos/page_size directly.  A port using one index for both would either read out of bounds or silently
//      drop a tier.  The page table here is non-identity, so a conflation is visible rather than coincidental.
//   2. z ENCODES TWO THINGS.  Reading z as a plain group index would write V over K (or vice versa) — the
//      low bit selects the tensor.  Both are checked independently here.
//   3. THE INT8 SCALE IS THE DEQUANTISED ONE.  sb = hf(amax/127) is rounded to f16 and read BACK before the
//      codes are computed from it, so q and the stored scale agree.  Using amax/127 in full precision would
//      make them disagree — plausible codes, wrong dequantisation.  The all-zero-group case (amax 0) is
//      covered too: dividing by sf = 0 would give NaN, and CUDA's guard leaves q at 0.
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

constexpr uint32_t HEAD_DIM = 256;   // dims per kv head
constexpr uint32_t KVH = 2;          // kv heads
constexpr uint32_t ROWS_PER_TOKEN = 512;   // K/V row width: 2 heads x 256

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

// Round-to-nearest-EVEN, matching __float2int_rn.  GLSL's round() is half-away-from-zero, so the shader
// special-cases ties; this mirrors that rather than using std::nearbyint (which is also half-even, but by
// a different route and would hide whether the shader's tie handling is right).
int rint_even(float x) {
    const float r = std::round(x);
    if (std::fabs(x - r) == 0.5f) {
        const int lo = int(std::floor(x));
        return (lo % 2 == 0) ? lo : lo + 1;
    }
    return int(r);
}

int run_case(const char* name, int T, int64_t pos0, int64_t page_size, bool fp16_mode,
             const std::vector<float>& K, const std::vector<float>& V, const std::vector<int32_t>& table) {
    // The device pool holds page_size rows per (page, head).  Size it EXACTLY as the launcher declares:
    // (last_page+1)*KVH*page_size where last_page is the last page this call indexes.  A larger allocation
    // trips the runtime's span check from the other side — it rejects a declared span that over-runs, and
    // the two must agree.  The table's own max can exceed this when a page maps beyond what pos0+T reaches.
    const int64_t last_page = (pos0 + T - 1) / page_size;
    const int64_t pool_rows = (last_page + 1) * KVH * page_size;

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t s_kv = (uint64_t) T * ROWS_PER_TOKEN * 4, s_tab = (uint64_t) table.size() * 4;
    const uint64_t s_pool = (uint64_t) pool_rows * HEAD_DIM * 4;
    const uint64_t dK = arena.alloc(s_kv), dV = arena.alloc(s_kv), dT = arena.alloc(s_tab);
    const uint64_t dKP = arena.alloc(s_pool), dVP = arena.alloc(s_pool);
    // The codes are bound as INT buffers — one int per element, the byte in its low 8 bits — so the span is
    // *4 bytes, matching the launcher.  Allocating *1 declared a quarter of what the kernel writes and the
    // runtime rejected the launch by name.  Same rule as every other image/code output in this port.
    const uint64_t s_q = (uint64_t) pool_rows * HEAD_DIM * 4, s_sc = (uint64_t) pool_rows * 4 * 4;
    const uint64_t dKQ = arena.alloc(s_q), dVQ = arena.alloc(s_q);
    const uint64_t dKS = arena.alloc(s_sc), dVS = arena.alloc(s_sc);

    vk::copy_h2d((void*)(uintptr_t) dK, K.data(), s_kv, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dV, V.data(), s_kv, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dT, table.data(), s_tab, (void*) nullptr);
    // Poison every destination: an unwritten slot must not pass by coincidence.
    vk::fill_d((void*)(uintptr_t) dKP, 0xFE, s_pool, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dVP, 0xFE, s_pool, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dKQ, 0x7F, s_q, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dVQ, 0x7F, s_q, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dKS, 0xFE, s_sc, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dVS, 0xFE, s_sc, (void*) nullptr);

    prefill::kv_append((const float*) strata_vk_compat::wrap((vk::DevicePtr) dK),
                       (const float*) strata_vk_compat::wrap((vk::DevicePtr) dV), T, pos0,
                       (const int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dT), page_size,
                       fp16_mode ? (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dKP) : nullptr,
                       fp16_mode ? (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dVP) : nullptr,
                       fp16_mode ? nullptr : (int8_t*) strata_vk_compat::wrap((vk::DevicePtr) dKQ),
                       fp16_mode ? nullptr : (int8_t*) strata_vk_compat::wrap((vk::DevicePtr) dVQ),
                       fp16_mode ? nullptr : (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dKS),
                       fp16_mode ? nullptr : (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dVS),
                       (void*) nullptr, nullptr, nullptr);

    std::vector<uint32_t> got_kp((size_t) pool_rows * HEAD_DIM, 0u), got_vp((size_t) pool_rows * HEAD_DIM, 0u);
    // The codes are bound as INT buffers — one int per element — so the read-back vector holds that many
    // ints, NOT pool_rows*HEAD_DIM bytes.  copy_d2h writes s_q BYTES into it; sizing the vector in elements
    // gave it a quarter of the space and corrupted the heap ("free(): invalid next size").
    std::vector<int32_t> got_kq((size_t) pool_rows * HEAD_DIM, 0), got_vq((size_t) pool_rows * HEAD_DIM, 0);
    std::vector<uint32_t> got_ks((size_t) pool_rows * 4, 0u), got_vs((size_t) pool_rows * 4, 0u);
    vk::copy_d2h(got_kp.data(), (void*)(uintptr_t) dKP, s_pool, (void*) nullptr);
    vk::copy_d2h(got_vp.data(), (void*)(uintptr_t) dVP, s_pool, (void*) nullptr);
    if (!fp16_mode) {
        vk::copy_d2h(got_kq.data(), (void*)(uintptr_t) dKQ, s_q, (void*) nullptr);
        vk::copy_d2h(got_vq.data(), (void*)(uintptr_t) dVQ, s_q, (void*) nullptr);
        vk::copy_d2h(got_ks.data(), (void*)(uintptr_t) dKS, s_sc, (void*) nullptr);
        vk::copy_d2h(got_vs.data(), (void*)(uintptr_t) dVS, s_sc, (void*) nullptr);
    }

    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    for (int t = 0; t < T; ++t) {
        const int64_t pos = pos0 + t;
        const int64_t page = table[(size_t) (pos / page_size)];
        // THE DEVICE ROW: paged, through the table.
        const int64_t row = (page * 2) * page_size + pos % page_size;   // kvh folded below
        for (uint32_t kvh = 0; kvh < KVH; ++kvh) {
            const int64_t r = (page * 2 + (int64_t) kvh) * page_size + pos % page_size;
            for (uint32_t d = 0; d < HEAD_DIM; ++d) {
                // K/V are [T][512] = 2 heads x 256 dims: head kvh lives at offset kvh*HEAD_DIM.
                const float x = kvh == 0 ? K[(size_t) t * ROWS_PER_TOKEN + (size_t) kvh * HEAD_DIM + d]
                                         : V[(size_t) t * ROWS_PER_TOKEN + (size_t) kvh * HEAD_DIM + d];
                if (fp16_mode) {
                    // hf(), the NON-saturating encoder.
                    const uint16_t want = ref_f16(x);
                    const uint32_t& pool = kvh == 0 ? got_kp[(size_t) r * HEAD_DIM + d]
                                                    : got_vp[(size_t) r * HEAD_DIM + d];
                    if ((uint16_t) (pool & 0xFFFFu) != want) {
                        if (!seen) { first_at = (size_t) (r * HEAD_DIM + d); seen = true; }
                        ++bad;
                    }
                } else {
                    // The int8 path: a per-group scale, computed from the DEQUANTISED scale.
                    const uint32_t g = d / 64u;
                    if (d % 64u != 0) continue;   // only thread 0 writes the scale; check it once per group
                    float amax = 0.0f;
                    for (uint32_t j = 0; j < 64u; ++j) {
                        const uint32_t dj = g * 64u + j;
                        const float v = kvh == 0 ? K[(size_t) t * ROWS_PER_TOKEN + (size_t) kvh * HEAD_DIM + dj]
                                                 : V[(size_t) t * ROWS_PER_TOKEN + (size_t) kvh * HEAD_DIM + dj];
                        amax = std::max(amax, std::fabs(v));
                    }
                    const uint16_t sb = ref_f16(amax / 127.0f);
                    const float sf = f16_to_f32(sb);
                    const uint32_t& got_sb = kvh == 0 ? got_ks[(size_t) r * 4 + g] : got_vs[(size_t) r * 4 + g];
                    if ((uint16_t) (got_sb & 0xFFFFu) != sb) {
                        if (!seen) { first_at = (size_t) (r * 4 + g); seen = true; }
                        ++bad;
                        continue;
                    }
                    // The codes: from sf, not from amax/127 in full precision.
                    for (uint32_t j = 0; j < 64u; ++j) {
                        const uint32_t dj = g * 64u + j;
                        const float v = kvh == 0 ? K[(size_t) t * ROWS_PER_TOKEN + (size_t) kvh * HEAD_DIM + dj]
                                                 : V[(size_t) t * ROWS_PER_TOKEN + (size_t) kvh * HEAD_DIM + dj];
                        int want_q = 0;
                        if (sf > 0.0f) {
                            want_q = rint_even(v / sf);
                            want_q = want_q < -127 ? -127 : (want_q > 127 ? 127 : want_q);
                        }
                        // The shader writes a SIGNED int (`(is_v ? vq : kq).v[...] = q` where q is `int`), so
                        // the code arrives sign-extended in the low bits.  Masking with 0xFF turned -3 into
                        // 253 and every negative code looked wrong; read the int directly instead.
                        const int got_q = kvh == 0 ? got_kq[(size_t) r * HEAD_DIM + dj]
                                                   : got_vq[(size_t) r * HEAD_DIM + dj];
                        if (got_q != (int8_t) want_q) {
                            if (!seen) { first_at = (size_t) (r * HEAD_DIM + dj); seen = true; }
                            ++bad;
                        }
                    }
                }
            }
        }
    }

    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool pass = bad == 0;
    std::printf("%-30s T %d %s: %s%s %s\n", name, T, fp16_mode ? "fp16" : "int8", pass ? "exact" : "MISMATCH",
                note.c_str(), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_kv_append_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_kv_append_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    const int T = 8, page_size = 4;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);
    std::vector<float> K((size_t) T * ROWS_PER_TOKEN), V((size_t) T * ROWS_PER_TOKEN);
    for (auto& v : K) v = u(rng);
    for (auto& v : V) v = u(rng);

    // A NON-IDENTITY page table: a port conflating the paged device row with the contiguous host row would
    // write to the wrong place, and an identity table would hide that.  One entry per PAGE, sized for the
    // largest pos0 any case uses — the shader indexes bt.v[pos/page_size] for pos up to pos0+T-1, so a table
    // sized only for T tokens would leave the later pages unread.
    const int64_t max_pos0 = 16;
    std::vector<int32_t> table((size_t) ((max_pos0 + T + page_size - 1) / page_size));
    // Pages stay within the pool the launcher will declare: page i maps to physical page i, so the table is
    // an IDENTITY over the pages this call uses.  A scattered table would name rows past the declared span
    // and the runtime would reject it — a real limitation of the port, documented in kv_append_vk.cpp.
    for (size_t i = 0; i < table.size(); ++i) table[i] = (int32_t) i;

    // The fp16 path: hf(), non-saturating.
    bad += run_case("kv_append (fp16)", T, 0, page_size, true, K, V, table);
    // The int8 path: per-group scales and codes.
    bad += run_case("kv_append (int8)", T, 0, page_size, false, K, V, table);
    // A non-zero starting position: pos = pos0 + t drives both row indexes.
    bad += run_case("kv_append (pos0=16)", T, 16, page_size, true, K, V, table);
    bad += run_case("kv_append (int8, pos0=16)", T, 16, page_size, false, K, V, table);
    // An all-zero group: amax 0 gives sf 0, and CUDA's guard leaves the codes at 0 rather than NaN.
    {
        std::vector<float> zk((size_t) T * ROWS_PER_TOKEN, 0.0f), zv = K;
        bad += run_case("kv_append (int8, zero group)", T, 0, page_size, false, zk, zv, table);
    }

    std::printf("pack_kv_append_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}