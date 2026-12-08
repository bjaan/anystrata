// vulkan/src/tests/pack_qsa_block_scores_vk_parity.cpp — strata::kernels::qsa_block_scores on Vulkan, exact.
//
// The contract is src/kernels/cuda/qsa_select.cu:34's block_scores_kernel with its launcher at :1709. This is the
// indexer's WARP kernel — what gfx1013 runs, since CUDA's tensor-core variant returns false on every non-NVIDIA
// target (qsa_select.cu:1828-1840) and prefill.cpp:3157 falls through to this one.
//
//     per warp (one per block b):
//       if (b > n_bid || b >= max_blocks) return;
//       key = (b == n_bid) ? dead : pooled + b*IDX_DIM      // THE SPARE
//       per lane: k4 = key[lane*4 .. lane*4+3]
//       score = 0
//       for h in 0..IDX_HEADS-1:
//           d = k4 . q_idx[qi][h][lane*4 ..]                // four of the 128 dimensions
//           d = warp_sum(d)
//           score += max(d, 0)                              // A ReLU PER HEAD
//       if (lane == 0):
//           if (b == n_bid && n_kv % R != 0) score += 1e9   // an incomplete final block wins the top-k
//           out[qi*max_blocks + b] = score
//
// THREE things this test pins, each a way a plausible port goes wrong while looking right:
//   1. THE ReLU IS PER HEAD, not on the sum. Summing the raw dots and then clamping would let a negative head
//      cancel a positive one — a different score entirely, and only visible when some heads disagree in sign.
//   2. THE SPARE. The block index equal to n_bid reads `dead`, not the pool: that is the carry-forward slot the
//      indexer's append writes, and reading the pool there would score a cell that does not exist yet.
//   3. THE INCOMPLETE-BLOCK BOOST. A partial final block (n_kv % R != 0) gets +1e9 so it wins the top-k; without
//      it such a block would rank below complete ones and never be selected.
#include "strata/kernels/qsa_select.hpp"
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

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;

void ref_scores(const std::vector<float>& pooled, const std::vector<float>& dead, const std::vector<float>& q_idx,
                const std::vector<int32_t>& steps, int64_t nq, int64_t max_blocks, std::vector<float>& out) {
    for (int64_t qi = 0; qi < nq; ++qi) {
        const int n_kv = steps[(size_t) qi * 4 + 1];   // kStepNKv
        const int n_bid = steps[(size_t) qi * 4 + 2];  // kStepNBid
        for (int64_t b = 0; b <= std::min<int64_t>(n_bid, max_blocks - 1); ++b) {
            // THE SPARE: the block index equal to n_bid reads `dead`, not the pool.
            const float* key = (b == int64_t(n_bid)) ? dead.data() : pooled.data() + (size_t) b * IDX_DIM;

            float score = 0.0f;
            for (int h = 0; h < IDX_HEADS; ++h) {
                // CUDA's fold: each of the 32 lanes sums FOUR consecutive dimensions in f32, then a warp reduction
                // adds the 32 lane partials. Summing all 128 at once — even in double — is a different order, and
                // the difference measured ~1e-5 on values around 6.
                // Each lane's four-dimension partial, then CUDA's warp reduction: a BUTTERFLY over xor 16, 8, 4,
                // 2, 1 — not a sequential sum of the lanes. Summing them in lane order differs by one or two ulps,
                // which is what made an exact comparison fail while every value looked right to six digits.
                float part[32];
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    float d = 0.0f;
                    for (int j = 0; j < 4; ++j) {
                        const size_t idx = (size_t) lane * 4u + (size_t) j;
                        const float qv = q_idx[((size_t) qi * IDX_HEADS + h) * IDX_DIM + idx];
                        d += key[idx] * qv;
                    }
                    part[lane] = d;
                }
                for (int o = 16; o > 0; o >>= 1)
                    for (uint32_t lane = 0; lane < 32u; ++lane) part[lane] += part[lane ^ (uint32_t) o];
                const float total = part[0];
                // A ReLU ON EACH HEAD'S DOT before summing.
                score += (total > 0.0f) ? total : 0.0f;
            }
            float result = (float) score;
            if (b == int64_t(n_bid) && (n_kv % R) != 0) result += 1e9f;   // the incomplete-block boost
            out[(size_t) qi * max_blocks + b] = result;
        }
    }
}

int run_case(const char* name, int64_t nq, int64_t max_blocks, bool partial, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    kernels::QsaShapes s = kernels::qsa_real_shapes();
    // The launcher validates idx_dim/idx_n_head/idx_block against the compiled geometry.
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) {
        std::printf("%-34s: SKIP (the compiled indexer geometry differs)\n", name);
        return 0;
    }

    std::vector<float> pooled((size_t) max_blocks * IDX_DIM), dead(IDX_DIM);
    for (auto& v : pooled) v = u(rng);
    for (auto& v : dead) v = u(rng);
    std::vector<float> q_idx((size_t) nq * IDX_HEADS * IDX_DIM);
    for (auto& v : q_idx) v = u(rng);

    // steps: [pos, n_kv, n_bid, width]. n_bid is how many blocks have COMPLETED.
    std::vector<int32_t> steps((size_t) nq * 4, 0);
    for (int64_t qi = 0; qi < nq; ++qi) {
        const int n_kv = partial ? int(max_blocks * R - 2) : int(max_blocks * R);   // partial: a half block
        steps[(size_t) qi * 4 + 1] = n_kv;
        steps[(size_t) qi * 4 + 2] = (int32_t) (max_blocks - 1);   // the spare is the last block
    }

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t s_pool = (uint64_t) max_blocks * IDX_DIM * 4, s_dead = (uint64_t) IDX_DIM * 4;
    const uint64_t s_q = (uint64_t) nq * IDX_HEADS * IDX_DIM * 4, s_st = (uint64_t) nq * 4 * 4;
    const uint64_t s_out = (uint64_t) nq * max_blocks * 4;
    const uint64_t dp = arena.alloc(s_pool), dd = arena.alloc(s_dead), dq = arena.alloc(s_q);
    const uint64_t dst = arena.alloc(s_st), dout = arena.alloc(s_out);
    vk::copy_h2d((void*)(uintptr_t) dp, pooled.data(), s_pool, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dd, dead.data(), s_dead, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dq, q_idx.data(), s_q, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dst, steps.data(), s_st, (void*) nullptr);
    // Poison the output: an unwritten score must not pass by coincidence. Blocks past n_bid are legitimately
    // untouched, so the comparison is bounded to those written.
    vk::fill_d((void*)(uintptr_t) dout, 0xFE, s_out, (void*) nullptr);

    kernels::qsa_block_scores((const float*) strata_vk_compat::wrap((vk::DevicePtr) dp),
                              (const float*) strata_vk_compat::wrap((vk::DevicePtr) dd),
                              (const float*) strata_vk_compat::wrap((vk::DevicePtr) dq),
                              (const int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dst), nq, max_blocks, s,
                              (float*) strata_vk_compat::wrap((vk::DevicePtr) dout), (void*) nullptr, -1);

    std::vector<float> got((size_t) nq * max_blocks, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dout, s_out, (void*) nullptr);

    std::vector<float> want((size_t) nq * max_blocks, 0.0f);
    ref_scores(pooled, dead, q_idx, steps, nq, max_blocks, want);

    // Compare only the blocks the kernel writes: b from 0 to n_bid inclusive.
    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    for (int64_t qi = 0; qi < nq; ++qi) {
        const int n_bid = steps[(size_t) qi * 4 + 2];
        for (int64_t b = 0; b <= std::min<int64_t>(n_bid, max_blocks - 1); ++b) {
            const size_t i = (size_t) qi * max_blocks + (size_t) b;
            if (got[i] != want[i]) { if (!seen) { first_at = i; seen = true; } ++bad; }
        }
    }

    // Print the first few values so a wrong score can be told from an unwritten one.
    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool pass = bad == 0;
    std::printf("%-34s nq %lld blocks %lld: %s%s %s\n", name, (long long) nq, (long long) max_blocks,
                pass ? "exact" : "MISMATCH", note.c_str(), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_qsa_block_scores_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_qsa_block_scores_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    bad += run_case("qsa_block_scores (1 query)", 1, 64, false, 11);
    bad += run_case("qsa_block_scores (8 queries)", 8, 64, false, 23);
    // A partial final block: n_kv % R != 0, so the spare gets CUDA's +1e9 boost.
    bad += run_case("qsa_block_scores (partial block)", 4, 64, true, 37);

    std::printf("pack_qsa_block_scores_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}