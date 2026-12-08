// vulkan/src/tests/pack_iq_dequant_vk_parity.cpp — strata::kernels::iq_dequant_f16 on Vulkan, Q4_K (type 12).
//
// The contract is src/kernels/cuda/iq_kernels.cu:3529's iq_dequant_f16 -> dequant_flat_kernel (:2490) ->
// dq_q4_k (:2309): one super-block of 256 weights per block of 32 threads.
//
//     il = tid/8, ir = tid%8, is = 2*il
//     dall = low half of dm, dmin = high half
//     get_scale_min_k4(is+0/is+1) -> (d1,m1), (d2,m2)
//     y[l]    = cvt(d1 * (q[l] & 0xF) - m1)
//     y[l+32] = cvt(d2 * (q[l] >> 4) - m2)
//
// THREE things this test pins, each a way a plausible port goes wrong while looking right:
//   1. THE 6-BIT-SCALE / 4-BIT-MIN PACKING.  scales[12] holds eight 6-bit scales and eight 4-bit mins
//      interleaved, and indices 4..7 STRADDLE TWO BYTES: d=(q[j+4]&0xF)|((q[j-4]>>6)<<4).  A port that read
//      each scale from one byte would decode the second half of every super-block wrongly — plausible values,
//      wrong weights.  The reference here spells CUDA's own get_scale_min_k4 (:2300) line for line.
//   2. THE TWO NIBBLES HAVE SEPARATE (scale, min).  y[l] uses d1/m1 and y[l+32] uses d2/m2; a port that used
//      one pair for both would be wrong on half the block.
//   3. cvt<__half> IS __float2half — round-to-nearest, NOT the saturating hf_sat other kernels in this port
//      use.  A value past f16's range becomes an infinity here, not 65504.
//
// The block layout is block_q4_K: 144 bytes = dm(4) + scales(12) + qs(128), 4-aligned.
#include "strata/kernels/iq_kernels.hpp"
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

constexpr int64_t QK_K = 256;   // weights per super-block
constexpr int64_t BLOCK_BYTES = 144;

// CUDA's get_scale_min_k4 (iq_kernels.cu:2300), spelled line for line.
void ref_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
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

constexpr int64_t Q5_BLOCK_BYTES = 176;   // dm@0(4) + scales@4(12) + qh@16(32) + qs@48(128)
constexpr int64_t IQ4XS_BLOCK_BYTES = 136; // d@0(2) + scales_h@2(2) + scales_l@4(4) + qs@8(128)
constexpr int64_t Q6K_BLOCK_BYTES = 210;   // ql@0(128) + qh@128(64) + scales@192(16) + d@208(2)

// kvalues_iq4nl (ggml-common.h:1120).
static const int kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

int run_case(const char* name, int64_t n_blocks, uint32_t seed, int type = 12) {
    const int64_t n = n_blocks * QK_K;
    const int64_t bbytes = type == 13 ? Q5_BLOCK_BYTES
                         : type == 23 ? IQ4XS_BLOCK_BYTES
                         : type == 14 ? Q6K_BLOCK_BYTES : BLOCK_BYTES;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_d(0, 255);

    // Build the blocks: dm as two halves packed into 4 bytes, scales[12], qs[128].
    std::vector<uint8_t> blob((size_t) n_blocks * (size_t) bbytes, 0);
    for (int64_t ib = 0; ib < n_blocks; ++ib) {
        uint8_t* b = blob.data() + (size_t) ib * (size_t) bbytes;
        // dm: half d, half dmin.  Use representable halves so the reference and the shader agree exactly.
        const float d = 0.25f + 0.01f * float(ib % 8);
        const float dmin = 0.05f * float(ib % 4);
        uint16_t hd = ref_f16(d), hdm = ref_f16(dmin);
        b[0] = uint8_t(hd & 0xFF); b[1] = uint8_t(hd >> 8);
        b[2] = uint8_t(hdm & 0xFF); b[3] = uint8_t(hdm >> 8);
        for (int i = 0; i < 12; ++i) b[4 + i] = uint8_t(byte_d(rng));
        // The layouts DIFFER: Q4_K is dm(4)+scales(12)+qs(128) = 144 B, so qs starts at byte 16.  Q5_K inserts
        // a 32-byte qh plane, so qs starts at byte 48 and qh at 16.  Writing both at 16 would leave Q5_K's qh
        // zeroed and its qs overlapping — the reference and the shader would then agree on garbage.
        if (type == 13) {
            for (int i = 0; i < 32; ++i) b[16 + i] = uint8_t(byte_d(rng));    // qh
            for (int i = 0; i < 128; ++i) b[48 + i] = uint8_t(byte_d(rng));   // qs
        } else if (type == 23) {
            // d@0(2) scales_h@2(2) scales_l@4(4) qs@8(128).  Use a representable half for d.
            const uint16_t hd = ref_f16(0.05f + 0.01f * float(ib % 4));
            b[0] = uint8_t(hd & 0xFF); b[1] = uint8_t(hd >> 8);
            const uint16_t sh = uint16_t(byte_d(rng) | (byte_d(rng) << 8));
            b[2] = uint8_t(sh & 0xFF); b[3] = uint8_t(sh >> 8);
            for (int i = 0; i < 4; ++i) b[4 + i] = uint8_t(byte_d(rng));      // scales_l
            for (int i = 0; i < 128; ++i) b[8 + i] = uint8_t(byte_d(rng));    // qs
        } else if (type == 14) {
            // ql@0(128), qh@128(64), scales@192(16, int8), d@208(2).
            for (int i = 0; i < 128; ++i) b[0 + i] = uint8_t(byte_d(rng));    // ql
            for (int i = 0; i < 64; ++i) b[128 + i] = uint8_t(byte_d(rng));   // qh
            for (int i = 0; i < 16; ++i) b[192 + i] = uint8_t(byte_d(rng));   // scales (int8)
            const uint16_t hd = ref_f16(0.05f + 0.01f * float(ib % 4));
            b[208] = uint8_t(hd & 0xFF); b[209] = uint8_t(hd >> 8);           // d
        } else {
            for (int i = 0; i < 128; ++i) b[16 + i] = uint8_t(byte_d(rng));   // qs
        }
    }

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t s_src = (uint64_t) n_blocks * (uint64_t) bbytes, s_dst = (uint64_t) n * 4;
    const uint64_t dsrc = arena.alloc(s_src), ddst = arena.alloc(s_dst);
    vk::copy_h2d((void*)(uintptr_t) dsrc, blob.data(), s_src, (void*) nullptr);
    // Poison the output: an unwritten weight must not pass by coincidence.
    vk::fill_d((void*)(uintptr_t) ddst, 0xFE, s_dst, (void*) nullptr);

    kernels::iq_dequant_f16(type, (const void*) strata_vk_compat::wrap((vk::DevicePtr) dsrc), n,
                            (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) ddst), (void*) nullptr, nullptr);

    std::vector<uint32_t> got((size_t) n, 0u);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) ddst, s_dst, (void*) nullptr);

    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    for (int64_t ib = 0; ib < n_blocks; ++ib) {
        // bbytes, not BLOCK_BYTES: Q5_K's block is 176 bytes, so reading at 144 would stride into the middle
        // of the next block and read its dm from arbitrary bytes.
        const uint8_t* b = blob.data() + (size_t) ib * (size_t) bbytes;
        const float dall = f16_to_f32(uint16_t(b[0] | (b[1] << 8)));
        const float dmin = f16_to_f32(uint16_t(b[2] | (b[3] << 8)));
        if (type == 14) {
            // Q6_K: ql@0, qh@128, scales@192 (int8), d@208.  Each of the 64 thread roles runs at tid and
            // tid+32; is = 8*ip + il/16 selects the scale and the six-bit code is biased by -32.
            auto sb = [&](uint B) -> int { const uint v = b[B]; return v >= 128u ? int(v) - 256 : int(v); };
            const float d = f16_to_f32(uint16_t(b[208] | (b[209] << 8)));
            // All 64 thread roles, directly: the reference covers every weight regardless of which thread
            // the shader would have assigned it to.
            for (int tt = 0; tt < 64; ++tt) {
                const int ip = tt / 32, il = tt - 32 * ip;
                const int is = 8 * ip + il / 16;
                const uint ql0 = b[64 * ip + il], ql32 = b[64 * ip + il + 32];
                const uint qh = b[128 + 32 * ip + il];
                const int c0 = int((ql0 & 0xF) | (((qh >> 0) & 3) << 4)) - 32;
                const int c32 = int((ql32 & 0xF) | (((qh >> 2) & 3) << 4)) - 32;
                const int c64 = int(((ql0 >> 4) | (((qh >> 4) & 3) << 4))) - 32;
                const int c96 = int(((ql32 >> 4) | (((qh >> 6) & 3) << 4))) - 32;
                const uint ob = (uint) (128 * ip + il);
                const int idx[4] = {0, 32, 64, 96};
                const int sc[4] = {sb(192 + is), sb(192 + is + 2), sb(192 + is + 4), sb(192 + is + 6)};
                const int code[4] = {c0, c32, c64, c96};
                for (int k = 0; k < 4; ++k) {
                    const uint16_t want = ref_f16(d * float(sc[k]) * float(code[k]));
                    const uint16_t gotv = (uint16_t) (got[(size_t) ib * QK_K + ob + (uint) idx[k]] & 0xFFFFu);
                    if (gotv != want) {
                        if (!seen) { first_at = (size_t) (ib * QK_K + ob + (uint) idx[k]); seen = true; }
                        ++bad;
                    }
                }
            }
            continue;
        }
        if (type == 23) {
            // IQ4_XS: d@0, scales_h@2, scales_l@4, qs@8.  The scale is six bits split across two fields and
            // biased by -32; the codes index kvalues_iq4nl rather than being used directly.
            const float dh = f16_to_f32(uint16_t(b[0] | (b[1] << 8)));
            const uint16_t sh = uint16_t(b[2] | (b[3] << 8));
            for (int tid = 0; tid < 32; ++tid) {
                // `grp`, NOT `ib`: the outer loop's `ib` is the BLOCK index, and shadowing it here made every
                // block compare against block 0's output — block 0 passed and every later block failed.
                const int il = tid / 8, grp = tid % 8;
                const int lo_nib = b[4 + grp / 2] & 0xF;   // CUDA reads scales_l[ib/2], then the low nibble
                const int hi_bits = (sh >> (2 * grp)) & 3;
                const float d = dh * float((lo_nib | (hi_bits << 4)) - 32);
                for (int j = 0; j < 4; ++j) {
                    const uint8_t q = b[8 + 16 * grp + 4 * il + j];
                    const int oi_lo = 32 * grp + 4 * il + j;
                    const int oi_hi = oi_lo + 16;
                    const uint16_t wlo = ref_f16(d * float(kIQ4NL[q & 0xF]));
                    const uint16_t whi = ref_f16(d * float(kIQ4NL[q >> 4]));
                    const uint16_t glo = (uint16_t) (got[(size_t) ib * QK_K + oi_lo] & 0xFFFFu);
                    const uint16_t ghi = (uint16_t) (got[(size_t) ib * QK_K + oi_hi] & 0xFFFFu);
                    if (glo != wlo || ghi != whi) {
                        if (!seen) { first_at = (size_t) (ib * QK_K + oi_lo); seen = true; }
                        ++bad;
                    }
                }
            }
            continue;
        }
        if (type == 13) {
            // Q5_K: the loop strides twice per thread and the FIFTH bit comes from the qh plane at byte 16.
            const uint8_t* qh = b + 16;
            const uint8_t* qs = b + 48;
            for (int t2 = 0; t2 < 64; ++t2) {
                const int il = t2 / 16, ir = t2 % 16, is = 2 * il;
                uint8_t sc1, m1, sc2, m2;
                ref_get_scale_min_k4(is + 0, b + 4, sc1, m1);
                ref_get_scale_min_k4(is + 1, b + 4, sc2, m2);
                const float d1 = dall * float(sc1), m1f = dmin * float(m1);
                const float d2 = dall * float(sc2), m2f = dmin * float(m2);
                const int hm = 1 << (2 * il);
                for (int l = 0; l < 2; ++l) {
                    const uint8_t ql0 = qs[32 * il + 2 * ir + l];
                    const uint8_t qh0 = qh[2 * ir];
                    const int lo5 = (ql0 & 0xF) + ((qh0 & hm) ? 16 : 0);
                    const int hi5 = ((ql0 >> 4) & 0xF) + ((qh0 & (hm << 1)) ? 16 : 0);
                    const int oi = 64 * il + 2 * ir + l;
                    const uint16_t wlo = ref_f16(d1 * float(lo5) - m1f);
                    const uint16_t whi = ref_f16(d2 * float(hi5) - m2f);
                    const uint16_t glo = (uint16_t) (got[(size_t) ib * QK_K + oi] & 0xFFFFu);
                    const uint16_t ghi = (uint16_t) (got[(size_t) ib * QK_K + oi + 32] & 0xFFFFu);
                    if (glo != wlo || ghi != whi) {
                        if (!seen) { first_at = (size_t) (ib * QK_K + oi); seen = true; }
                        ++bad;
                    }
                }
            }
            continue;
        }
        for (int tid = 0; tid < 32; ++tid) {
            const int il = tid / 8, ir = tid % 8, is = 2 * il;
            uint8_t sc1, m1, sc2, m2;
            ref_get_scale_min_k4(is + 0, b + 4, sc1, m1);
            ref_get_scale_min_k4(is + 1, b + 4, sc2, m2);
            const float d1 = dall * float(sc1), m1f = dmin * float(m1);
            const float d2 = dall * float(sc2), m2f = dmin * float(m2);
            const uint8_t* q = b + 16 + 32 * il + 4 * ir;
            for (int l = 0; l < 4; ++l) {
                const int lo_i = 64 * il + 4 * ir + l;
                const int hi_i = lo_i + 32;
                const float want_lo = d1 * float(q[l] & 0xF) - m1f;
                const float want_hi = d2 * float(q[l] >> 4) - m2f;
                const uint16_t wlo = ref_f16(want_lo), whi = ref_f16(want_hi);
                const uint16_t glo = (uint16_t) (got[(size_t) ib * QK_K + lo_i] & 0xFFFFu);
                const uint16_t ghi = (uint16_t) (got[(size_t) ib * QK_K + hi_i] & 0xFFFFu);
                if (glo != wlo || ghi != whi) {
                    if (!seen) { first_at = (size_t) (ib * QK_K + lo_i); seen = true; }
                    ++bad;
                }
            }
        }
    }

    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool pass = bad == 0;
    std::printf("%-30s blocks %lld: %s%s %s\n", name, (long long) n_blocks, pass ? "exact" : "MISMATCH",
                note.c_str(), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// A deterministic probe: d=1.0, dmin=0, scales all zero, qs all zero.  Every weight must decode to 0.
// If the shader writes anything else it is reading bytes it should not — which localises a decode bug without
// needing the random cases to be interpreted.
int run_probe() {
    const int64_t n = QK_K;
    std::vector<uint8_t> blob((size_t) BLOCK_BYTES, 0);
    const uint16_t hd = ref_f16(1.0f), hdm = ref_f16(0.0f);
    blob[0] = uint8_t(hd & 0xFF); blob[1] = uint8_t(hd >> 8);
    blob[2] = uint8_t(hdm & 0xFF); blob[3] = uint8_t(hdm >> 8);

    vk::Arena& arena = vk::Arena::instance();
    const uint64_t s_src = (uint64_t) BLOCK_BYTES, s_dst = (uint64_t) n * 4;
    const uint64_t dsrc = arena.alloc(s_src), ddst = arena.alloc(s_dst);
    vk::copy_h2d((void*)(uintptr_t) dsrc, blob.data(), s_src, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) ddst, 0xFE, s_dst, (void*) nullptr);

    kernels::iq_dequant_f16(12, (const void*) strata_vk_compat::wrap((vk::DevicePtr) dsrc), n,
                            (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) ddst), (void*) nullptr, nullptr);

    std::vector<uint32_t> got((size_t) n, 0u);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) ddst, s_dst, (void*) nullptr);
    long long nonzero = 0;
    for (int64_t i = 0; i < n; ++i) if ((got[(size_t) i] & 0xFFFFu) != 0u) ++nonzero;
    std::printf("%-32s: %lld of %lld nonzero %s\n", "iq_dequant probe (all zero)", nonzero, (long long) n,
                nonzero == 0 ? "PASS" : "FAIL");
    if (nonzero != 0) return 1;

    // Second probe: d=1.0, dmin=0, scales all 1 (so d1=d2=1), and qs byte 0 = 3 (both nibbles 3).
    // Every weight whose code is 3 must decode to 3.0; the rest to 0.  That pins the scale AND the nibble read.
    {
        std::vector<uint8_t> b2((size_t) BLOCK_BYTES, 0);
        const uint16_t h1 = ref_f16(1.0f), h0 = ref_f16(0.0f);
        b2[0] = uint8_t(h1 & 0xFF); b2[1] = uint8_t(h1 >> 8);
        b2[2] = uint8_t(h0 & 0xFF); b2[3] = uint8_t(h0 >> 8);
        for (int i = 0; i < 12; ++i) b2[4 + i] = 1;      // scales: every 6-bit scale = 1, min = 1
        b2[16] = 0x33;                                    // qs byte 0: low nibble 3, high nibble 3
        const uint64_t s2 = (uint64_t) BLOCK_BYTES;
        const uint64_t ds2 = arena.alloc(s2), dd2 = arena.alloc(s_dst);
        vk::copy_h2d((void*)(uintptr_t) ds2, b2.data(), s2, (void*) nullptr);
        vk::fill_d((void*)(uintptr_t) dd2, 0xFE, s_dst, (void*) nullptr);
        kernels::iq_dequant_f16(12, (const void*) strata_vk_compat::wrap((vk::DevicePtr) ds2), n,
                                (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dd2), (void*) nullptr, nullptr);
        std::vector<uint32_t> g2((size_t) n, 0u);
        vk::copy_d2h(g2.data(), (void*)(uintptr_t) dd2, s_dst, (void*) nullptr);
        // tid=0 -> il=0, ir=0: q = qs + 0, so byte 0 is read by l=0.  lo at index 0, hi at index 32.
        const uint16_t lo_got = (uint16_t) (g2[0] & 0xFFFFu), hi_got = (uint16_t) (g2[32] & 0xFFFFu);
        const uint16_t lo_want = ref_f16(3.0f), hi_want = ref_f16(3.0f);
        const bool ok = lo_got == lo_want && hi_got == hi_want;
        std::printf("%-32s: lo got=0x%04X want=0x%04X | hi got=0x%04X want=0x%04X %s\n", "iq_dequant probe (scale 1)",
                    lo_got, lo_want, hi_got, hi_want, ok ? "PASS" : "FAIL");
        if (!ok) return 1;
    }
    return 0;
}

// iq_dequant_gu_f16: the gate/up half.  The decode is identical to iq_dequant_f16's; only the destination
// differs — r = i/per_row, c = i%per_row, dst = ((2r+parity)*per_row + c)*QK_K, so gate and up INTERLEAVE.
int run_gu_case(const char* name, int64_t n_ff, int64_t n_embd, uint32_t seed, int type) {
    const int64_t per_row = n_embd / 256;
    const int64_t total = n_ff * per_row;
    const int64_t bbytes = type == 13 ? Q5_BLOCK_BYTES : type == 23 ? IQ4XS_BLOCK_BYTES
                          : type == 14 ? Q6K_BLOCK_BYTES : BLOCK_BYTES;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_d(0, 255);

    auto fill = [&](std::vector<uint8_t>& blob) {
        for (int64_t ib = 0; ib < total; ++ib) {
            uint8_t* b = blob.data() + (size_t) ib * (size_t) bbytes;
            for (int i = 0; i < (int) bbytes; ++i) b[i] = uint8_t(byte_d(rng));
        }
    };
    std::vector<uint8_t> gate((size_t) total * (size_t) bbytes), up((size_t) total * (size_t) bbytes);
    fill(gate);
    fill(up);

    vk::Arena& arena = vk::Arena::instance();
    const uint64_t s_src = (uint64_t) total * (uint64_t) bbytes;
    // Gate AND up interleave: 2*n_ff rows of n_embd each.
    const uint64_t s_dst = (uint64_t) n_ff * 2 * (uint64_t) n_embd * 4;
    const uint64_t dg = arena.alloc(s_src), du = arena.alloc(s_src), dd = arena.alloc(s_dst);
    vk::copy_h2d((void*)(uintptr_t) dg, gate.data(), s_src, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) du, up.data(), s_src, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dd, 0xFE, s_dst, (void*) nullptr);

    kernels::iq_dequant_gu_f16(type, (const void*) strata_vk_compat::wrap((vk::DevicePtr) dg),
                               (const void*) strata_vk_compat::wrap((vk::DevicePtr) du), n_ff, n_embd,
                               (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dd), (void*) nullptr, nullptr);

    std::vector<uint32_t> got((size_t) n_ff * 2 * (size_t) n_embd, 0u);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dd, s_dst, (void*) nullptr);

    // The reference: for each parity and each i, the INTERLEAVED destination.  Only Q4_K is decoded here —
    // the point of this test is the LAYOUT, not the decode (which run_case already covers per type).
    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    if (type == 12) {
        for (int parity = 0; parity < 2; ++parity) {
            const std::vector<uint8_t>& src = parity ? up : gate;
            for (int64_t i = 0; i < total; ++i) {
                const uint8_t* b = src.data() + (size_t) i * (size_t) bbytes;
                const float dall = f16_to_f32(uint16_t(b[0] | (b[1] << 8)));
                const float dmin = f16_to_f32(uint16_t(b[2] | (b[3] << 8)));
                const int64_t r = i / per_row, c = i % per_row;
                const int64_t dst_base = ((2 * r + parity) * per_row + c) * QK_K;
                for (int tid = 0; tid < 32; ++tid) {
                    const int il = tid / 8, ir = tid % 8, is = 2 * il;
                    uint8_t sc1, m1, sc2, m2;
                    ref_get_scale_min_k4(is + 0, b + 4, sc1, m1);
                    ref_get_scale_min_k4(is + 1, b + 4, sc2, m2);
                    const float d1 = dall * float(sc1), m1f = dmin * float(m1);
                    const float d2 = dall * float(sc2), m2f = dmin * float(m2);
                    const uint8_t* q = b + 16 + 32 * il + 4 * ir;
                    for (int l = 0; l < 4; ++l) {
                        const int oi = 64 * il + 4 * ir + l;
                        const uint16_t wlo = ref_f16(d1 * float(q[l] & 0xF) - m1f);
                        const uint16_t whi = ref_f16(d2 * float(q[l] >> 4) - m2f);
                        const uint16_t glo = (uint16_t) (got[(size_t) dst_base + oi] & 0xFFFFu);
                        const uint16_t ghi = (uint16_t) (got[(size_t) dst_base + oi + 32] & 0xFFFFu);
                        if (glo != wlo || ghi != whi) {
                            if (!seen) { first_at = (size_t) (dst_base + oi); seen = true; }
                            ++bad;
                        }
                    }
                }
            }
        }
    }
    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool pass = bad == 0;
    std::printf("%-32s: %s%s %s\n", name, pass ? "exact" : "MISMATCH", note.c_str(), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_iq_dequant_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_iq_dequant_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = run_probe();
    // A single super-block: the smallest case.
    bad += run_case("iq_dequant_f16 Q4_K (1 block)", 1, 11);
    // Several blocks: exercises the per-block indexing.
    bad += run_case("iq_dequant_f16 Q4_K (8 blocks)", 8, 23);
    // Many blocks: the grid runs well past one wave.
    bad += run_case("iq_dequant_f16 Q4_K (256 blocks)", 256, 37);
    // Q5_K (type 13): the second type Qwen4-35B-A3B's UD-Q4_K_M uses.  Its FIFTH bit lives in a separate qh
    // plane and the loop strides twice per thread, so both are exercised here.
    bad += run_case("iq_dequant_f16 Q5_K (1 block)", 1, 53, 13);
    bad += run_case("iq_dequant_f16 Q5_K (8 blocks)", 8, 67, 13);
    bad += run_case("iq_dequant_f16 Q5_K (256 blocks)", 256, 79, 13);
    // IQ4_XS (type 23): the third type Qwen4-35B-A3B's UD-Q4_K_M uses.  Its scale is six bits split across
    // scales_l and scales_h and biased by -32; its codes index kvalues_iq4nl.
    bad += run_case("iq_dequant_f16 IQ4_XS (1 block)", 1, 97, 23);
    bad += run_case("iq_dequant_f16 IQ4_XS (8 blocks)", 8, 101, 23);
    bad += run_case("iq_dequant_f16 IQ4_XS (256 blocks)", 256, 113, 23);
    // Q6_K (type 14): the fourth type.  Its block is 210 bytes and NOT word-aligned, so the shader reads it
    // through byte-level helpers; its scales are int8 and its six-bit codes are biased by -32.
    bad += run_case("iq_dequant_f16 Q6_K (1 block)", 1, 127, 14);
    bad += run_case("iq_dequant_f16 Q6_K (8 blocks)", 8, 131, 14);
    bad += run_case("iq_dequant_f16 Q6_K (256 blocks)", 256, 137, 14);

    // The gate/up variant: the INTERLEAVED destination is what this checks.
    bad += run_gu_case("iq_dequant_gu_f16 Q4_K (gu)", 4, 256, 149, 12);
    bad += run_gu_case("iq_dequant_gu_f16 Q4_K (gu, wider)", 8, 512, 151, 12);

    std::printf("pack_iq_dequant_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}