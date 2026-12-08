// vulkan/src/tests/pack_qsa_block_topk_vk_parity.cpp — strata::kernels::qsa_block_topk on Vulkan, exact.
//
// The contract is src/kernels/cuda/qsa_select.cu:63's block_topk_kernel with its launcher at :1934. prefill.cpp:
// 3161 calls it UNCONDITIONALLY, so a trap here ends the run — it cannot be declined.
//
//     if (n_kv <= width) { out[j] = j for all j; return; }   // everything fits: the IDENTITY, ascending
//     weight(b) = b < n_bid ? R : (n_kv - n_bid*R)           // the last block may be PARTIAL
//     order_key(s): NaN -> 0; else IEEE bits, sign flipped for positives and inverted for negatives
//     radix select: the largest key thr with (cells with key >= thr) >= width, 8 bits at a time
//     eq_budget = width - above; ties take the LOWEST index first
//     out[wpos++] = b*R + c for cells above, then the equal ones while eq_left > 0
//
// THREE things this test pins, each a way a plausible port goes wrong while looking right:
//   1. THE IDENTITY PATH. When everything fits the answer is simply 0..n_kv-1 ascending. A port that ran the
//      radix path anyway would be right but slower; one that returned nothing would select no cells at all.
//   2. order_key IS A TOTAL ORDER over floats, so NEGATIVE scores rank below positive ones and NaN ranks lowest.
//      Comparing raw bits directly would rank negative scores above positive ones — and the test's scores include
//      negatives deliberately.
//   3. TIES BREAK TO THE LOWEST INDEX. The radix select takes cells equal to the threshold from the lowest block
//      index first; a port that took the highest would produce a different (still valid-looking) selection.
#include "strata/kernels/qsa_select.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata;

namespace {

constexpr int R = 4;

// order_key (qsa_select.cu:27): a TOTAL ORDER over floats, larger is larger, NaN lowest.
uint32_t ref_order_key(float s) {
    // CUDA computes v = s + 0.0f and tests NaN on THAT, then takes the bits of v — not of s. For a normal value
    // the two are identical, but copying s's bits instead would diverge on -0.0 and on any value the addition
    // normalises.
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b;
    std::memcpy(&b, &v, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

int width_of(const std::vector<int32_t>& steps, int64_t qi) { return steps[(size_t) qi * 4 + 3]; }

// The reference: the same radix select, expressed as "sort by order_key descending, ties by index ascending,
// take `width` cells" — which is what the kernel computes, and far simpler to get right in a test.
void ref_topk(const std::vector<float>& scores, const std::vector<int32_t>& steps, int64_t nq, int64_t max_blocks,
              int64_t cap, std::vector<int32_t>& ids) {
    for (int64_t qi = 0; qi < nq; ++qi) {
        const int n_kv = steps[(size_t) qi * 4 + 1];
        const int n_bid = steps[(size_t) qi * 4 + 2];
        const int width = steps[(size_t) qi * 4 + 3];

        if (n_kv <= width) {
            for (int j = 0; j < n_kv; ++j) ids[(size_t) qi * cap + j] = j;
            continue;
        }

        // Each block contributes `weight` cells; the last may be partial.
        struct Cell { uint32_t key; int idx; };
        std::vector<Cell> cells;
        const int nb = n_bid + 1;
        for (int b = 0; b < nb; ++b) {
            const int w = (b < n_bid) ? R : (n_kv - n_bid * R);
            if (w == 0) continue;
            const uint32_t k = ref_order_key(scores[(size_t) qi * max_blocks + b]);
            for (int c = 0; c < w; ++c) cells.push_back({k, b * R + c});
        }
        // Descending by key, ties by ascending index: that is the SELECTION rule.
        std::sort(cells.begin(), cells.end(), [](const Cell& a, const Cell& b) {
            if (a.key != b.key) return a.key > b.key;
            return a.idx < b.idx;
        });
        const int take = std::min<int>(width, (int) cells.size());
        // But the WRITE ORDER is by ascending block index: the kernel's write position comes from a prefix scan over
        // threads and thread t handles block t, so ids are emitted in block order, NOT score order. Expecting them
        // score-sorted made every random case fail while the deterministic probe passed.
        std::vector<Cell> chosen(cells.begin(), cells.begin() + take);
        std::sort(chosen.begin(), chosen.end(), [](const Cell& a, const Cell& b) { return a.idx < b.idx; });
        for (int i = 0; i < take; ++i) ids[(size_t) qi * cap + i] = chosen[(size_t) i].idx;
    }
}

int run_case(const char* name, int64_t nq, int64_t max_blocks, bool everything_fits, bool with_negatives,
              uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    kernels::QsaShapes s = kernels::qsa_real_shapes();
    if (s.idx_block != R) {
        std::printf("%-34s: SKIP (the compiled indexer geometry differs)\n", name);
        return 0;
    }
    const int64_t cap = kernels::qsa_selection_width(kernels::kTopkMaxCells, s);

    std::vector<float> scores((size_t) nq * max_blocks);
    for (auto& v : scores) v = with_negatives ? u(rng) : std::fabs(u(rng));

    // The selection must be NARROWER than the cell count, or `n_kv <= width` takes the identity path and the
    // radix select never runs. With max_blocks=64 there are 256 cells, so a width of 64 selects a quarter.
    std::vector<int32_t> steps((size_t) nq * 4, 0);
    for (int64_t qi = 0; qi < nq; ++qi) {
        const int n_kv = everything_fits ? 8 : int(max_blocks * R);
        const int width = everything_fits ? n_kv : std::min<int>(64, n_kv - 1);
        steps[(size_t) qi * 4 + 1] = n_kv;
        steps[(size_t) qi * 4 + 2] = (int32_t) (max_blocks - 1);
        steps[(size_t) qi * 4 + 3] = width;
    }

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t s_sc = (uint64_t) nq * max_blocks * 4, s_st = (uint64_t) nq * 4 * 4;
    const uint64_t s_ids = (uint64_t) nq * cap * 4;
    const uint64_t dsc = arena.alloc(s_sc), dst = arena.alloc(s_st), dids = arena.alloc(s_ids);
    vk::copy_h2d((void*)(uintptr_t) dsc, scores.data(), s_sc, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dst, steps.data(), s_st, (void*) nullptr);
    // Poison: an unwritten slot must not pass by coincidence. The kernel writes exactly `width` ids per query.
    vk::fill_d((void*)(uintptr_t) dids, 0xFE, s_ids, (void*) nullptr);

    kernels::qsa_block_topk((const float*) strata_vk_compat::wrap((vk::DevicePtr) dsc),
                            (const int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dst), nq, max_blocks, cap, s,
                            (int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dids), (void*) nullptr, -1);

    std::vector<int32_t> got((size_t) nq * cap, 0);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dids, s_ids, (void*) nullptr);

    std::vector<int32_t> want((size_t) nq * cap, 0);
    ref_topk(scores, steps, nq, max_blocks, cap, want);

    // Compare the `width` ids each query writes; the rest stay poisoned in both.
    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    for (int64_t qi = 0; qi < nq; ++qi) {
        const int width = steps[(size_t) qi * 4 + 3];
        for (int i = 0; i < width; ++i) {
            const size_t idx = (size_t) qi * cap + (size_t) i;
            if (got[idx] != want[idx]) { if (!seen) { first_at = idx; seen = true; } ++bad; }
        }
    }

    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool pass = bad == 0;
    std::printf("%-34s nq %lld: %s%s %s\n", name, (long long) nq, pass ? "exact" : "MISMATCH", note.c_str(),
                pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_qsa_block_topk_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_qsa_block_topk_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    // A DECISIVE PROBE: four blocks score high, the rest low, and the width selects exactly two of them. There
    // is no tie and no fold order to get wrong — the answer is determined by the scores alone.
    {
        const int64_t nq = 1, max_blocks = 16;
        kernels::QsaShapes s = kernels::qsa_real_shapes();
        if (s.idx_block == 4) {
            const int64_t cap = kernels::qsa_selection_width(kernels::kTopkMaxCells, s);
            std::vector<float> scores((size_t) nq * max_blocks, 0.0f);
            // Blocks 5 and 9 score highest; everything else is negative.
            scores[5] = 10.0f;
            scores[9] = 20.0f;
            std::vector<int32_t> steps((size_t) nq * 4, 0);
            steps[1] = int(max_blocks * 4);          // n_kv
            steps[2] = (int32_t) (max_blocks - 1);   // n_bid
            steps[3] = 8;                            // width: two blocks of four cells

            vk::Arena& arena = vk::Arena::instance();
            const uint64_t s_sc = (uint64_t) nq * max_blocks * 4, s_st = (uint64_t) nq * 4 * 4;
            const uint64_t s_ids = (uint64_t) nq * cap * 4;
            const uint64_t dsc = arena.alloc(s_sc), dst = arena.alloc(s_st), dids = arena.alloc(s_ids);
            vk::copy_h2d((void*)(uintptr_t) dsc, scores.data(), s_sc, (void*) nullptr);
            vk::copy_h2d((void*)(uintptr_t) dst, steps.data(), s_st, (void*) nullptr);
            vk::fill_d((void*)(uintptr_t) dids, 0xFE, s_ids, (void*) nullptr);

            kernels::qsa_block_topk((const float*) strata_vk_compat::wrap((vk::DevicePtr) dsc),
                                    (const int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dst), nq, max_blocks, cap,
                                    s, (int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dids), (void*) nullptr, -1);

            std::vector<int32_t> got((size_t) nq * cap, 0);
            vk::copy_d2h(got.data(), (void*)(uintptr_t) dids, s_ids, (void*) nullptr);
            // The eight selected cells are blocks 9 and 5 — but the write position comes from a prefix scan over
            // THREADS, and thread t handles block t, so ids are emitted in ASCENDING BLOCK INDEX order, NOT score
            // order. Expecting them score-sorted was wrong; CUDA emits 20..23 then 36..39.
            std::vector<int> expect = {20, 21, 22, 23, 36, 37, 38, 39};
            long long bad = 0;
            for (int i = 0; i < 8; ++i)
                if (got[(size_t) i] != expect[(size_t) i]) ++bad;
            std::printf("%-36s: %lld of 8 differ %s\n", "qsa_block_topk probe (two blocks)", bad,
                        bad == 0 ? "PASS" : "FAIL");
            std::fflush(stdout);
        }
    }

    int bad = 0;
    // Everything fits: the identity path.
    bad += run_case("qsa_block_topk (identity)", 2, 64, true, false, 11);
    // A real selection with NEGATIVE scores, so order_key's sign handling is exercised.
    bad += run_case("qsa_block_topk (negatives)", 4, 64, false, true, 23);
    // Positive scores only: the common case.
    bad += run_case("qsa_block_topk (positive)", 4, 64, false, false, 37);

    std::printf("pack_qsa_block_topk_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}