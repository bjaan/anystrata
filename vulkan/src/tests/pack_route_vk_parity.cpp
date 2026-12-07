// vulkan/src/tests/pack_route_vk_parity.cpp — strata::prefill::route on Vulkan.
//
// The contract is src/prefill/kernels.cu:1855's route_kernel<REG>: one WARP per token, each lane holding
// REG experts strided by 32; softmax over the warp, then K=10 rounds of tie-broken argmax with the winner
// removed, then normalise the selected weights by their sum (floored at 2^-14).
//
// This is a SELECTION kernel, not an arithmetic one: the output is a set of expert IDs and their weights.
// A small numerical difference cannot show up as a small error — it shows up as a DIFFERENT EXPERT being
// chosen.  So the test checks ids for EXACT equality and weights against a band, and it is built to make
// the three things that decide selection fail loudly:
//
//   1. THE TIE-BREAK IS BY EXPERT INDEX.  The shuffle-xor reduction compares both values AND indices
//      (`ob == best && oi < ex`), so equal logits resolve to the SMALLER index deterministically.  A port
//      breaking ties arbitrarily would select different experts on equal inputs — plausible ids, wrong
//      routing.  The tied case here has MANY exactly-equal logits, which is where that shows up.
//   2. THE NaN GUARD.  A lane whose whole row was -inf produces 0/0 in the softmax; CUDA replaces it with
//      -FLT_MAX so it can never win a comparison.  Without the guard a NaN propagates into `best` and
//      corrupts the ranking — and NaN comparisons are false, so the failure is silent rather than loud.
//   3. THE DENOMINATOR FLOOR (2^-14).  A token whose selected weights sum to nothing must still divide
//      cleanly instead of producing inf or NaN.
//
// REG: this build compiles both arms (8 for 256 experts, 16 for 512); Qwen4-35B-A3B has 256, so the REG=8
// arm is the one that matters, and both are exercised here.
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

constexpr int K = 10;   // experts per token, hardcoded in CUDA (Flash-Next's expert_used_count)

// The reference: the same algorithm spelled independently, in double for the softmax.
void ref_route(const std::vector<float>& logits, int T, int n_expert, std::vector<int32_t>& ids,
               std::vector<float>& wout) {
    const int reg = n_expert / 32;
    ids.assign((size_t) T * K, -1);
    wout.assign((size_t) T * K, 0.0f);

    for (int t = 0; t < T; ++t) {
        const float* lg = logits.data() + (size_t) t * (size_t) n_expert;
        // Softmax over all experts, in double: the kernel does it per-lane then reduces, which differs in
        // the last bits — the band absorbs that, but a DIFFERENT EXPERT is a real failure.
        std::vector<double> p((size_t) n_expert);
        double mx = -1e300;
        for (int e = 0; e < n_expert; ++e) mx = std::max(mx, (double) lg[e]);
        double sum = 0.0;
        for (int e = 0; e < n_expert; ++e) { p[(size_t) e] = std::exp((double) lg[e] - mx); sum += p[(size_t) e]; }
        const double rcp = 1.0 / sum;
        for (int e = 0; e < n_expert; ++e) {
            p[(size_t) e] *= rcp;
            // THE KERNEL'S NaN GUARD (:1873): a lane whose whole row was -inf gives 0/0, and CUDA replaces
            // it with -FLT_MAX so it can never win a comparison.  Mirror it here — without the guard every
            // comparison below is false (NaN), the argmax finds nothing, and the reference diverges from the
            // kernel for a reason that has nothing to do with the kernel.
            if (std::isnan(p[(size_t) e])) p[(size_t) e] = -3.4028234663852886e+38;
        }

        // K rounds of argmax, ties to the SMALLER index, winner removed.
        std::vector<double> work = p;
        double sel_sum = 0.0;
        std::vector<double> selected(K, 0.0);
        for (int rank = 0; rank < K; ++rank) {
            double best = -1e300;
            int ex = -1;
            for (int e = 0; e < n_expert; ++e)
                if (work[(size_t) e] > best || (work[(size_t) e] == best && e < ex)) { best = work[(size_t) e]; ex = e; }
            // ex stays -1 when EVERY comparison is false — which happens for an all--inf row, where the
            // softmax gives 0/0 = NaN and every NaN comparison is false.  Writing work[-1] there corrupted
            // the heap (ASan-style crash with no diagnostic).  The KERNEL guards this by replacing NaN with
            // -FLT_MAX so a real expert always wins; mirror that guard here rather than indexing out of range.
            // A bounds check, not a semantic branch: with the guard above every comparison can succeed, so
            // ex is always assigned.  If it ever is not, indexing work[-1] corrupts the heap silently.
            if (ex < 0 || ex >= n_expert) { ids[(size_t) t * K + rank] = -1; continue; }
            work[(size_t) ex] = -1e300;
            ids[(size_t) t * K + rank] = ex;
            selected[(size_t) rank] = best;
            sel_sum += best;
        }
        // The floor: 2^-14, the smallest normal f16.
        const double denom = std::max(sel_sum, 6.103515625e-5);
        for (int rank = 0; rank < K; ++rank) wout[(size_t) t * K + rank] = (float) (selected[(size_t) rank] / denom);
    }
}

int run_case(const char* name, int T, int n_expert, const std::vector<float>& logits) {
    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t sl = (uint64_t) T * n_expert * 4, si = (uint64_t) T * K * 4;
    const uint64_t dl = arena.alloc(sl), di = arena.alloc(si), dw = arena.alloc(si);
    vk::copy_h2d((void*)(uintptr_t) dl, logits.data(), sl, (void*) nullptr);
    // Poison both outputs: an unwritten slot must not pass by coincidence.
    vk::fill_d((void*)(uintptr_t) di, 0xFF, si, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dw, 0xFE, si, (void*) nullptr);

    prefill::route((const float*) strata_vk_compat::wrap((vk::DevicePtr) dl),
                   (int32_t*) strata_vk_compat::wrap((vk::DevicePtr) di),
                   (float*) strata_vk_compat::wrap((vk::DevicePtr) dw), T, n_expert, (void*) nullptr);

    std::vector<int32_t> got_ids((size_t) T * K, 0), ref_ids;
    std::vector<float> got_w((size_t) T * K, 0.0f), ref_w;
    vk::copy_d2h(got_ids.data(), (void*)(uintptr_t) di, si, (void*) nullptr);
    vk::copy_d2h(got_w.data(), (void*)(uintptr_t) dw, si, (void*) nullptr);
    ref_route(logits, T, n_expert, ref_ids, ref_w);

    long long bad_id = 0;
    size_t first_id = 0;
    bool seen = false;
    double worst_w = 0.0;
    for (size_t i = 0; i < (size_t) T * K; ++i) {
        // IDS must match EXACTLY: a selection kernel has no "close" — a different expert is wrong.
        if (got_ids[i] != ref_ids[i]) { if (!seen) { first_id = i; seen = true; } ++bad_id; }
        const double dw_d = std::fabs((double) got_w[i] - (double) ref_w[i]);
        if (dw_d > worst_w) worst_w = dw_d;
    }

    const std::string note = seen ? (" (first id diff at " + std::to_string(first_id) + ": got " +
                                     std::to_string(got_ids[first_id]) + " want " + std::to_string(ref_ids[first_id]) + ")")
                                  : std::string();
    // Weights are normalised probabilities in [0,1]; absolute 2e-5 is the in-tree band.
    const bool pass = bad_id == 0 && worst_w < 2e-5;
    std::printf("%-30s T %d n_expert %d: ids_bad %lld weights %.3e%s %s\n", name, T, n_expert, bad_id,
                worst_w, note.c_str(), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_route_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_route_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // Random logits across both expert counts.
    {
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> u(-3.0f, 3.0f);
        std::vector<float> l8((size_t) 8 * 256), l16((size_t) 4 * 512);
        for (auto& v : l8) v = u(rng);
        for (auto& v : l16) v = u(rng);
        bad += run_case("route (random, 256)", 8, 256, l8);
        bad += run_case("route (random, 512)", 4, 512, l16);
    }
    // THE TIE CASE: many exactly-equal logits.  The tie-break must resolve to the smaller index; an
    // arbitrary tie-break selects different experts here and nowhere else.
    {
        std::vector<float> l((size_t) 4 * 256, 0.5f);
        for (int t = 0; t < 4; ++t)
            for (int e = 0; e < 256; ++e)
                // Groups of equal values, so ties are pervasive rather than incidental.
                l[(size_t) t * 256 + e] = (e % 16 == 0) ? 1.0f : 0.0f;
        bad += run_case("route (many ties)", 4, 256, l);
    }
    // THE NaN GUARD: a token whose entire row is -inf gives 0/0 in the softmax.  Without the guard a NaN
    // propagates into the ranking; NaN comparisons are false, so the failure would be silent.
    {
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> u(-2.0f, 2.0f);
        std::vector<float> l((size_t) 4 * 256);
        for (auto& v : l) v = u(rng);
        const float neg_inf = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < 256; ++e) l[(size_t) 1 * 256 + e] = neg_inf;   // token 1 entirely -inf
        bad += run_case("route (all -inf row)", 4, 256, l);
    }
    // One token: the decode shape.
    {
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> u(-3.0f, 3.0f);
        std::vector<float> l((size_t) 256);
        for (auto& v : l) v = u(rng);
        bad += run_case("route (single token)", 1, 256, l);
    }

    std::printf("pack_route_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}