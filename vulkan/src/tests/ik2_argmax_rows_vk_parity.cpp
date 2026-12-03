// vulkan/src/tests/ik2_argmax_rows_vk_parity.cpp — ik2::k::argmax_rows (the sampler's row
// argmaxes). argmax is exact integer logic on floats: the reference is the host's own scan
// with CUDA's tie rule (greater value; equal value the LOWER index) — BIT-exact by
// construction, no tolerance. Shapes: the B==1 single-block arm (small n_cols / big
// n_rows: max_b = 1024/rows forces B=1), the multi-partial arm (n_cols past 1024), the
// ld > n_cols stride, and the model's logit row (n_cols = 200058).
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata;

namespace {

int run_rows(int n_rows, int n_cols, int ld, bool ties) {
    std::mt19937 rng(3000 + n_rows * 131 + n_cols * 7 + (ties ? 3 : 0));
    std::uniform_real_distribution<float> u(-5.0f, 5.0f);
    std::vector<float> x((size_t) ld * n_rows);
    for (auto& v : x) v = u(rng);
    if (ties) {   // a plateau at the maximum in every row: the tie rule must take the LOW index
        for (int r = 0; r < n_rows; ++r) {
            float mx = x[(size_t) r * ld];
            for (int c = 0; c < n_cols; ++c) mx = std::max(mx, x[(size_t) r * ld + c]);
            for (int c = n_cols / 3; c < 2 * n_cols / 3; ++c) x[(size_t) r * ld + c] = mx;
        }
    }
    vk::Arena& ar = vk::Arena::instance();
    const uint64_t dx = ar.alloc((uint64_t) x.size() * 4), dout = ar.alloc((uint64_t) n_rows * 4);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), (uint64_t) x.size() * 4, nullptr);
    vk::fill_d((void*)(uintptr_t) dout, 0xFE, (uint64_t) n_rows * 4, nullptr);
    ik2::k::argmax_rows((const float*) strata_vk_compat::wrap((vk::DevicePtr) dx), ld, n_rows, n_cols,
                        (int*) strata_vk_compat::wrap((vk::DevicePtr) dout), nullptr);
    std::vector<int> got(n_rows);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dout, (uint64_t) n_rows * 4, nullptr);
    long long diffs = 0;
    for (int r = 0; r < n_rows; ++r) {
        float best = -1e30f; int idx = 0;
        for (int c = 0; c < n_cols; ++c) {
            const float v = x[(size_t) r * ld + c];
            if (v > best) { best = v; idx = c; }   // strict > keeps the lowest index on ties
        }
        if (got[r] != idx) ++diffs;
    }
    std::printf("argmax_rows rows=%d cols=%d ld=%d ties=%d: %s (%lld diffs)\n",
                n_rows, n_cols, ld, (int) ties, diffs ? "FAIL" : "PASS", diffs);
    return diffs != 0;
}

}  // namespace

int main() {
    int bad = 0;
    bad += run_rows(8, 200058, 200064, false);        // the sampler's vocab rows (B>1)
    bad += run_rows(8, 200058, 200064, true);         // tie rule across partial blocks
    bad += run_rows(1, 512, 512, false);              // single block (B==1)
    bad += run_rows(1, 512, 512, true);
    bad += run_rows(1024, 300, 300, true);            // max_b = 1: single-block per row
    bad += run_rows(100, 4096, 4100, false);          // ld > n_cols stride
    std::printf("ik2_argmax_rows_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
