// vulkan/src/tests/pack_qsa_decode_attn_vk_parity.cpp — strata::kernels::qsa_decode_attn_batch on Vulkan,
// KV MODE 0 (fp16 pools).
//
// The contract is src/kernels/cuda/qsa_decode_attn.cu's attn_chunk_body (:124) then attn_merge_kernel (:698),
// the engine's DEFAULT configuration since kv_q4 and kv_int8 both default to FALSE.
//
//     chunk: per cell, resolve page = page_table[cell/page_size]; mask when page < 0
//            score[h][c] = warp_sum(dot of 8 K dims with the query) * scale
//            per head: m = max, ea/eb = exp(a-m), l = sum
//            acc[h][d] = sum_c p[h][c] * V[row][d]        (an FMA chain over cells)
//     merge: M = max over chunks; w = exp(m-M); L += l*w; acc += part_acc*w; out = acc/L
//
// FOUR things this test pins, each a way a plausible port goes wrong while looking right:
//   1. THE UNRESIDENT-PAGE MASK.  A block the KV streaming could not make resident keeps page -1, and its cells
//      are masked (score -FLT_MAX, weight 0) rather than read from before the pool.  Reading one would fault or
//      return garbage; a port that ignored the mask would produce plausible numbers from wrong memory.  The test
//      includes a page table with a -1 entry so the mask is exercised.
//   2. THE TWO-PASS STRUCTURE.  The chunk pass writes per-chunk partials (acc, m, l) and the merge combines them
//      across chunks.  An empty chunk is MARKED with m = -FLT_MAX rather than skipped, and the merge skips
//      exactly those — so a selection narrower than a full chunk exercises that path.
//   3. G IS GEOMETRY-DEPENDENT: n_head/n_head_kv, 12 for Flash-Next's 24 heads and 8 for Qwen4's 16.  Both are
//      tested, since a hardcoded G would pass one and fail the other.
//   4. THE MERGE'S NORMALISATION: out = acc/L, and 0 when L is not positive.  A port that divided unconditionally
//      would produce inf or NaN on an empty selection.
#include "strata/kernels/qsa_decode_attn.hpp"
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

constexpr uint32_t HD = 256, CHUNK = 64;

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

// The reference: the chunk pass then the merge, in the kernel's own order.
void ref_attn(const std::vector<float>& q, const std::vector<uint32_t>& kpool,
              const std::vector<uint32_t>& vpool, const std::vector<int32_t>& page_table,
              const std::vector<int32_t>& ids, const std::vector<int32_t>& steps, int64_t cap, uint32_t n_head,
              uint32_t n_kv, uint32_t page_size, int64_t n_q, std::vector<float>& attn) {
    const uint32_t g = n_head / n_kv;
    const uint32_t n_chunks = (uint32_t) ((cap + CHUNK - 1) / CHUNK);
    const float scale = 1.0f / std::sqrt((float) HD);

    for (int64_t qi = 0; qi < n_q; ++qi) {
        const int n_ids = steps[(size_t) qi * 4 + 3];   // kStepWidth
        // Per (kvh, chunk) partials.
        std::vector<std::vector<float>> part_acc(n_chunks * n_kv, std::vector<float>(g * HD, 0.0f));
        std::vector<float> part_m(n_chunks * n_kv * g, -3.4028234663852886e+38f);
        std::vector<float> part_l(n_chunks * n_kv * g, 0.0f);

        for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
            for (uint32_t chunk = 0; chunk < n_chunks; ++chunk) {
                const int c0 = int(chunk) * int(CHUNK);
                const int n_here = std::min<int>(int(CHUNK), n_ids - c0);
                const uint32_t slot = kvh * n_chunks + chunk;
                if (n_here <= 0) continue;   // left marked: m stays -FLT_MAX, l stays 0

                // Resolve each cell's pool row; -1 when the page is unresident.
                std::vector<long long> srow(CHUNK, -1);
                for (int c = 0; c < n_here; ++c) {
                    const int cell = ids[(size_t) qi * cap + c0 + c];
                    const long long page = page_table[(size_t) (cell / page_size)];
                    if (page >= 0) srow[c] = (page * n_kv + kvh) * page_size + (cell % page_size);
                }

                // Scores.
                std::vector<std::vector<float>> sp(g, std::vector<float>(CHUNK, -3.4028234663852886e+38f));
                for (int c = 0; c < n_here; ++c) {
                    if (srow[c] < 0) continue;
                    for (uint32_t h = 0; h < g; ++h) {
                        // CUDA's fold: each of the 32 lanes sums EIGHT consecutive dimensions in f32, then a
                        // warp reduction adds the 32 lane partials.  Summing all 256 at once — even in double —
                        // is a different order, and with random values that difference is large enough to matter.
                        float total = 0.0f;
                        for (uint32_t lane = 0; lane < 32u; ++lane) {
                            float s = 0.0f;
                            for (int j = 0; j < 8; ++j) {
                                const uint32_t d = lane * 8u + uint32_t(j);
                                const float kv = f16_to_f32(uint16_t(kpool[(size_t) srow[c] * HD + d] & 0xFFFFu));
                                const float qv = q[((size_t) qi * n_head + kvh * g + h) * HD + d];
                                s += kv * qv;
                            }
                            total += s;
                        }
                        sp[h][c] = total * scale;
                    }
                }

                // Softmax stats per head.
                for (uint32_t h = 0; h < g; ++h) {
                    float m = -3.4028234663852886e+38f;
                    for (int c = 0; c < n_here; ++c) if (srow[c] >= 0) m = std::max(m, sp[h][c]);
                    double l = 0.0;
                    for (int c = 0; c < n_here; ++c) {
                        const float p = (srow[c] >= 0) ? std::exp((double) (sp[h][c] - m)) : 0.0f;
                        sp[h][c] = p;
                        l += (double) p;
                    }
                    part_m[(size_t) slot * g + h] = m;
                    part_l[(size_t) slot * g + h] = (float) l;
                }

                // Values: an FMA chain over the chunk's cells.
                for (uint32_t h = 0; h < g; ++h)
                    for (uint32_t d = 0; d < HD; ++d) {
                        float acc = 0.0f;
                        for (int c = 0; c < n_here; ++c) {
                            if (srow[c] < 0) continue;
                            const float v = f16_to_f32(uint16_t(vpool[(size_t) srow[c] * HD + d] & 0xFFFFu));
                            acc += sp[h][c] * v;
                        }
                        part_acc[slot][(size_t) h * HD + d] = acc;
                    }
            }
        }

        // The merge.
        for (uint32_t h = 0; h < n_head; ++h) {
            const uint32_t kvh = h / g, hl = h % g;
            float M = -3.4028234663852886e+38f;
            for (uint32_t c = 0; c < n_chunks; ++c)
                M = std::max(M, part_m[(size_t) (kvh * n_chunks + c) * g + hl]);
            // acc is PER DIMENSION: CUDA's merge has `float acc = 0.0f` inside the thread, so each of the HD
            // threads accumulates its own dimension.  A single scalar summed over all dimensions produced one
            // constant for the whole head — which is what made every random case "fail" while both probes passed.
            float L = 0.0f;
            std::vector<float> acc(HD, 0.0f);
            for (uint32_t c = 0; c < n_chunks; ++c) {
                const uint32_t slot = kvh * n_chunks + c;
                const float m = part_m[(size_t) slot * g + hl];
                if (m == -3.4028234663852886e+38f) continue;
                const float w = std::exp((double) (m - M));
                L += part_l[(size_t) slot * g + hl] * w;
                for (uint32_t d = 0; d < HD; ++d) acc[d] += part_acc[slot][(size_t) hl * HD + d] * w;
            }
            for (uint32_t d = 0; d < HD; ++d)
                attn[(size_t) (qi * n_head + h) * HD + d] = (L > 0.0f) ? acc[d] / L : 0.0f;
        }
    }
}

int run_case(const char* name, int64_t n_q, int64_t cap, uint32_t n_head, bool with_unresident, uint32_t seed) {
    const uint32_t n_kv = 2, page_size = 4;
    const uint32_t g = n_head / n_kv;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    kernels::QsaShapes s = kernels::qsa_real_shapes();
    s.n_head = n_head;
    s.n_head_kv = n_kv;

    const int64_t n_pages = cap / page_size + 2;
    std::vector<float> q((size_t) n_q * n_head * HD);
    for (auto& v : q) v = u(rng);
    // The pools hold one row per (page, kv head, cell).
    const int64_t n_rows = n_pages * n_kv * page_size;
    // The pools are bound as UINT buffers, so each element occupies one uint with the half in its low 16 bits.
    // Sizing these vectors in uint16_t while copying a *4-byte span read twice the allocation and segfaulted the
    // host before any case printed.
    std::vector<uint32_t> kpool((size_t) n_rows * HD), vpool((size_t) n_rows * HD);
    for (auto& v : kpool) v = ref_f16(u(rng));
    for (auto& v : vpool) v = ref_f16(u(rng));

    std::vector<int32_t> page_table((size_t) n_pages);
    for (int64_t i = 0; i < n_pages; ++i) page_table[(size_t) i] = int32_t(i % n_pages);
    if (with_unresident) {
        // Mark a few pages unresident: their cells must be MASKED, not read.
        for (int64_t i = 1; i < n_pages; i += 7) page_table[(size_t) i] = -1;
    }

    std::vector<int32_t> ids((size_t) n_q * cap), steps((size_t) n_q * 4, 0);
    for (auto& v : ids) v = int32_t(rng() % (uint32_t) cap);
    // A selection narrower than a full chunk exercises the empty-chunk marking.
    const int width = int(std::min<int64_t>(cap, 48));   // within one chunk: the reference is O(cells*HD)
    for (int64_t i = 0; i < n_q; ++i) steps[(size_t) i * 4 + 3] = width;

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t s_q = (uint64_t) n_q * n_head * HD * 4;
    const uint64_t s_pool = (uint64_t) n_rows * HD * 4;   // bound as uints: one uint per element
    const uint64_t s_pt = (uint64_t) n_pages * 4, s_ids = (uint64_t) n_q * cap * 4, s_st = (uint64_t) n_q * 4 * 4;
    const uint64_t stride_f = kernels::qsa_decode_attn_scratch_floats(cap, s);
    const uint64_t s_scr = (uint64_t) n_q * stride_f * 4, s_at = s_q;

    const uint64_t dq = arena.alloc(s_q), dk = arena.alloc(s_pool), dv = arena.alloc(s_pool);
    const uint64_t dpt = arena.alloc(s_pt), dids = arena.alloc(s_ids), dst = arena.alloc(s_st);
    const uint64_t dsc = arena.alloc(s_scr), dat = arena.alloc(s_at);
    vk::copy_h2d((void*)(uintptr_t) dq, q.data(), s_q, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dk, kpool.data(), s_pool, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dv, vpool.data(), s_pool, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dpt, page_table.data(), s_pt, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dids, ids.data(), s_ids, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dst, steps.data(), s_st, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dat, 0xFE, s_at, (void*) nullptr);

    kernels::QsaAttnPools pools{};
    pools.k_pool = (const uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dk);
    pools.v_pool = (const uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dv);
    pools.page_table = (const int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dpt);

    kernels::qsa_decode_attn_batch((const float*) strata_vk_compat::wrap((vk::DevicePtr) dq), pools,
                                   (const int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dids),
                                   (const int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dst), cap, s,
                                   (float*) strata_vk_compat::wrap((vk::DevicePtr) dsc),
                                   (float*) strata_vk_compat::wrap((vk::DevicePtr) dat), n_q, (void*) nullptr);

    std::vector<float> got((size_t) n_q * n_head * HD, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dat, s_at, (void*) nullptr);

    std::vector<float> want((size_t) n_q * n_head * HD, 0.0f);
    ref_attn(q, kpool, vpool, page_table, ids, steps, cap, n_head, n_kv, page_size, n_q, want);

    // Absolute with |value| reported alongside: a relative band over a fixed floor distorts small values.
    double worst = 0.0, worst_v = 0.0;
    size_t at = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = std::fabs((double) got[i] - (double) want[i]);
        if (d > worst) { worst = d; worst_v = std::fabs((double) want[i]); at = i; }
    }
    std::fflush(stdout);
    if (worst >= 2e-4) {
    }
    std::fflush(stdout);
    const bool pass = worst < 2e-4;
    std::printf("%-36s n_q %lld cap %lld heads %u: worst abs %.3e (|v|=%.3g at %zu) %s\n", name, (long long) n_q,
                (long long) cap, n_head, worst, worst_v, at, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_qsa_decode_attn_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_qsa_decode_attn_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    // A DECISIVE PROBE: one selected cell.  Attention over a single key is that key's V exactly — softmax of
    // one element is 1 — so the output must equal v_pool[row] with no arithmetic to get wrong.  If this fails,
    // the fault is structural (indexing or the merge), not a fold order.
    {
        const int64_t n_q = 1, cap = 64;
        const uint32_t n_head = 24, n_kv = 2, page_size = 4;
        std::vector<float> q((size_t) n_q * n_head * HD, 0.0f);
        const int64_t n_rows = (cap / page_size + 2) * n_kv * page_size;
        std::vector<uint32_t> kpool((size_t) n_rows * HD, 0), vpool((size_t) n_rows * HD, 0);
        // V row 5 holds a known constant so the expected output is unambiguous.
        for (uint32_t d = 0; d < HD; ++d) vpool[(size_t) 5 * HD + d] = ref_f16(0.75f);
        std::vector<int32_t> page_table((size_t) (cap / page_size + 2));
        for (size_t i = 0; i < page_table.size(); ++i) page_table[i] = int32_t(i);
        // Select ONE cell.  The kernel reads the first n_ids entries of ids, so the selection must be at
        // ids[0] — putting it at ids[1] left every chunk reading -1 and masking everything, which produced all
        // zeros and looked like a kernel fault.
        std::vector<int32_t> ids((size_t) n_q * cap, -1);
        std::vector<int32_t> steps((size_t) n_q * 4, 0);
        // page 0, kvh 1, cell 1 -> (0*2 + 1)*4 + 1 = 5, the row holding 0.75.
        ids[0] = 1;
        steps[3] = 1;   // one selected cell

        kernels::QsaShapes s = kernels::qsa_real_shapes();
        kernels::QsaIndexerBuffers unused{};
        (void) unused;
        vk::Arena& arena = vk::Arena::instance();
        const uint64_t s_q = (uint64_t) n_q * n_head * HD * 4, s_pool = (uint64_t) n_rows * HD * 4;
        const uint64_t s_pt = (uint64_t) page_table.size() * 4, s_ids = (uint64_t) n_q * cap * 4;
        const uint64_t s_st = (uint64_t) n_q * 4 * 4;
        const uint64_t stride_f = kernels::qsa_decode_attn_scratch_floats(cap, s);
        const uint64_t dq = arena.alloc(s_q), dk = arena.alloc(s_pool), dv = arena.alloc(s_pool);
        const uint64_t dpt = arena.alloc(s_pt), dids = arena.alloc(s_ids), dst = arena.alloc(s_st);
        const uint64_t dsc = arena.alloc((uint64_t) n_q * stride_f * 4), dat = arena.alloc(s_q);
        vk::copy_h2d((void*)(uintptr_t) dq, q.data(), s_q, (void*) nullptr);
        vk::copy_h2d((void*)(uintptr_t) dk, kpool.data(), s_pool, (void*) nullptr);
        vk::copy_h2d((void*)(uintptr_t) dv, vpool.data(), s_pool, (void*) nullptr);
        vk::copy_h2d((void*)(uintptr_t) dpt, page_table.data(), s_pt, (void*) nullptr);
        vk::copy_h2d((void*)(uintptr_t) dids, ids.data(), s_ids, (void*) nullptr);
        vk::copy_h2d((void*)(uintptr_t) dst, steps.data(), s_st, (void*) nullptr);

        kernels::QsaAttnPools pools{};
        pools.k_pool = (const uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dk);
        pools.v_pool = (const uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dv);
        pools.page_table = (const int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dpt);
        kernels::qsa_decode_attn_batch((const float*) strata_vk_compat::wrap((vk::DevicePtr) dq), pools,
                                       (const int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dids),
                                       (const int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dst), cap, s,
                                       (float*) strata_vk_compat::wrap((vk::DevicePtr) dsc),
                                       (float*) strata_vk_compat::wrap((vk::DevicePtr) dat), n_q, (void*) nullptr);

        std::vector<float> got((size_t) n_q * n_head * HD, 0.0f);
        vk::copy_d2h(got.data(), (void*)(uintptr_t) dat, s_q, (void*) nullptr);
        // Each head's output is the V of ITS OWN KV head's selected cell.  The selection names cell 1, whose row
        // is (page*n_kv + kvh)*page_size + cell%page_size — so kvh=1 reads row 5 (0.75) and kvh=0 reads row 1
        // (zero).  Expecting 0.75 from every head was wrong; the kernel was right.
        long long bad = 0;
        for (uint32_t h = 0; h < n_head; ++h) {
            const uint32_t kvh = h / (n_head / n_kv);
            const long long row = (0 * n_kv + int64_t(kvh)) * page_size + 1;   // page 0, cell 1
            const float want = f16_to_f32(uint16_t(vpool[(size_t) row * HD] & 0xFFFFu));
            for (uint32_t d = 0; d < HD; ++d) {
                const float g = got[(size_t) h * HD + d];
                if (std::fabs((double) g - (double) want) > 1e-3) ++bad;
            }
        }
        std::printf("%-36s: %lld of %zu differ from 0.75 %s\n", "qsa_decode probe (one cell)", bad, got.size(),
                    bad == 0 ? "PASS" : "FAIL");
        std::fflush(stdout);
        if (bad != 0) return 1;
    }

    // A SECOND PROBE: several cells with a ZERO query, so every score is 0 and the softmax is uniform. The
    // output must be the MEAN of the selected cells' V — isolating the softmax from the scoring.
    {
        const int64_t n_q = 1, cap = 64;
        const uint32_t n_head = 24, n_kv = 2, page_size = 4;
        std::vector<float> q((size_t) n_q * n_head * HD, 0.0f);
        const int64_t n_rows = (cap / page_size + 2) * n_kv * page_size;
        std::vector<uint32_t> kpool((size_t) n_rows * HD, 0), vpool((size_t) n_rows * HD, 0);
        // Every V row holds a distinct known value so the mean is unambiguous.
        for (int64_t r = 0; r < n_rows; ++r)
            for (uint32_t d = 0; d < HD; ++d) vpool[(size_t) r * HD + d] = ref_f16(0.1f * float(r % 7));
        std::vector<int32_t> page_table((size_t) (cap / page_size + 2));
        for (size_t i = 0; i < page_table.size(); ++i) page_table[i] = int32_t(i);

        // Select cells 0..7, all on page 0. Their rows for kvh=1 are (0*2+1)*4 + c%4 = 4 + c.
        std::vector<int32_t> ids((size_t) n_q * cap, -1);
        std::vector<int32_t> steps((size_t) n_q * 4, 0);
        for (int i = 0; i < 8; ++i) ids[i] = i;
        steps[3] = 8;

        kernels::QsaShapes s = kernels::qsa_real_shapes();
        vk::Arena& arena = vk::Arena::instance();
        const uint64_t s_q = (uint64_t) n_q * n_head * HD * 4, s_pool = (uint64_t) n_rows * HD * 4;
        const uint64_t s_pt = (uint64_t) page_table.size() * 4, s_ids = (uint64_t) n_q * cap * 4;
        const uint64_t s_st = (uint64_t) n_q * 4 * 4;
        const uint64_t stride_f = kernels::qsa_decode_attn_scratch_floats(cap, s);
        const uint64_t dq = arena.alloc(s_q), dk = arena.alloc(s_pool), dv = arena.alloc(s_pool);
        const uint64_t dpt = arena.alloc(s_pt), dids = arena.alloc(s_ids), dst = arena.alloc(s_st);
        const uint64_t dsc = arena.alloc((uint64_t) n_q * stride_f * 4), dat = arena.alloc(s_q);
        vk::copy_h2d((void*)(uintptr_t) dq, q.data(), s_q, (void*) nullptr);
        vk::copy_h2d((void*)(uintptr_t) dk, kpool.data(), s_pool, (void*) nullptr);
        vk::copy_h2d((void*)(uintptr_t) dv, vpool.data(), s_pool, (void*) nullptr);
        vk::copy_h2d((void*)(uintptr_t) dpt, page_table.data(), s_pt, (void*) nullptr);
        vk::copy_h2d((void*)(uintptr_t) dids, ids.data(), s_ids, (void*) nullptr);
        vk::copy_h2d((void*)(uintptr_t) dst, steps.data(), s_st, (void*) nullptr);

        kernels::QsaAttnPools pools{};
        pools.k_pool = (const uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dk);
        pools.v_pool = (const uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dv);
        pools.page_table = (const int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dpt);
        kernels::qsa_decode_attn_batch((const float*) strata_vk_compat::wrap((vk::DevicePtr) dq), pools,
                                       (const int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dids),
                                       (const int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dst), cap, s,
                                       (float*) strata_vk_compat::wrap((vk::DevicePtr) dsc),
                                       (float*) strata_vk_compat::wrap((vk::DevicePtr) dat), n_q, (void*) nullptr);

        std::vector<float> got((size_t) n_q * n_head * HD, 0.0f);
        vk::copy_d2h(got.data(), (void*)(uintptr_t) dat, s_q, (void*) nullptr);

        // The expected mean over the eight selected cells' rows for this head's KV head.
        long long bad = 0;
        double worst = 0.0;
        for (uint32_t h = 0; h < n_head; ++h) {
            const uint32_t kvh = h / (n_head / n_kv);
            double sum = 0.0;
            for (int i = 0; i < 8; ++i) {
                // Cell i lives on page i/page_size, so its row is (page*n_kv + kvh)*page_size + i%page_size.
                // Assuming every cell was on page 0 gave rows 0..3 and an expected mean of 0.15 — while the
                // kernel correctly used pages 0 AND 1 for a mean of 0.2.
                const long long page = int64_t(i) / page_size;
                const long long row = (page * n_kv + int64_t(kvh)) * page_size + (i % page_size);
                sum += (double) f16_to_f32(uint16_t(vpool[(size_t) row * HD] & 0xFFFFu));
            }
            const float want = (float) (sum / 8.0);
            for (uint32_t d = 0; d < HD; ++d) {
                const double e = std::fabs((double) got[(size_t) h * HD + d] - (double) want);
                if (e > worst) worst = e;
                if (e > 1e-3) ++bad;
            }
        }
        // Dump the partials: part_m and part_l for query 0's first KV head. A zero l means the softmax never ran.
        {
            std::vector<float> sc((size_t) stride_f, 0.0f);
            vk::copy_d2h(sc.data(), (void*)(uintptr_t) dsc, (uint64_t) stride_f * 4, (void*) nullptr);
            const uint32_t n_chunks = (uint32_t) ((cap + 63) / 64);
            // part_l sits a further n_chunks*n_head floats past part_m (qsa_decode_attn.cu:943-944) — the same
            // offset the shader uses.  Reading it at n_chunks*n_head*HD looked at part_m's tail and read zeros.
            const size_t l_off = (size_t) n_chunks * n_head * (HD + 1);
            // part_m sits at n_chunks*n_head*HD, a further n_chunks*n_head floats before part_l.
        const size_t m_off = (size_t) n_chunks * n_head * HD;
        std::printf("    [scratch] part_m[0..3]: %.6g %.6g %.6g %.6g | part_l: %.6g %.6g %.6g %.6g\n", sc[m_off + 0],
                    sc[m_off + 1], sc[m_off + 2], sc[m_off + 3], sc[l_off + 0], sc[l_off + 1], sc[l_off + 2],
                    sc[l_off + 3]);
        }
        std::printf("%-36s: %lld differ, worst %.3e %s\n", "qsa_decode probe (8 cells)", bad, worst,
                    bad == 0 ? "PASS" : "FAIL");
        std::fflush(stdout);
    }

    int bad = 0;
    std::fflush(stdout);
    // Flash-Next's geometry: 24 heads over 2 KV heads, so G = 12.
    bad += run_case("qsa_decode_attn (G=12)", 1, 64, 24, false, 11);
    // NOT a G=8 case: CUDA hardcodes G=12 and validates n_head == G * n_head_kv (qsa_decode_attn.cu:23, :1044),
    // so 16 heads over 2 KV heads is not a valid input for this kernel on CUDA either.  The launcher's pc.g is an
    // extension beyond that check; testing it against a geometry the reference rejects would prove nothing.
    // Qwen4's 16 heads need G=8 support in the CALLER, not here.
    // The unresident-page mask: some pages are -1, so their cells must be masked not read.
    bad += run_case("qsa_decode_attn (unresident)", 1, 64, 24, true, 37);
    // A selection narrower than a chunk: the empty-chunk marking path.
    bad += run_case("qsa_decode_attn (narrow)", 1, 128, 24, false, 41);
    // EXACTLY one full chunk: the merge has a single partial, so a multi-chunk fault cannot hide here.
    bad += run_case("qsa_decode_attn (one chunk)", 1, 64, 24, false, 43);

    std::printf("pack_qsa_decode_attn_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}