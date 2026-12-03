// vulkan/src/tests/ik2_cand_topk_vk_parity.cpp — ik2::k::cand_topk at the CUDA test's own
// laws (tests/ik2_kernels_test.cu:1317-1360): n=200058, K=1000, cap=4096 over [lo,hi] =
// [-30,30], three input kinds — spread (normal 3.0), ties (1.5 every 97th + normal 0.5),
// flat (all 1.25: the buffer holds fewer than the count — cnt == n reported). The pins:
// K <= cnt <= cap; every reported id in range, unique, val == x[id]; nothing left out is
// larger than the K-th largest (the host's nth_element). The SLOT ORDER is a race in CUDA
// too — never pinned.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata;

namespace {

int run_kind(int kind) {
    const int n = 200058, K = 1000, cap = 4096;
    std::mt19937 rng(4000 + kind);
    std::vector<float> x(n);
    if (kind == 2) {
        for (auto& v : x) v = 1.25f;
    } else {
        std::normal_distribution<float> nd(0.0f, kind == 0 ? 3.0f : 0.5f);
        for (auto& v : x) v = std::max(-29.9f, std::min(29.9f, nd(rng)));
        if (kind == 1) for (int i = 0; i < n; i += 97) x[i] = 1.5f;
    }
    vk::Arena& ar = vk::Arena::instance();
    const size_t nsc = ik2::k::cand_scratch(n);
    const uint64_t dx = ar.alloc((uint64_t) n * 4), dsc = ar.alloc(nsc * 4), dout = ar.alloc((2 + 2 * cap) * 4);
    vk::copy_h2d((void*)(uintptr_t) dx, x.data(), (uint64_t) n * 4, nullptr);
    ik2::k::cand_topk((const float*) strata_vk_compat::wrap((vk::DevicePtr) dx), n, -30.0f, 30.0f, K, cap,
                      (int*) strata_vk_compat::wrap((vk::DevicePtr) dsc),
                      (int*) strata_vk_compat::wrap((vk::DevicePtr) dout), nullptr);
    std::vector<int> out(2 + 2 * cap);
    vk::copy_d2h(out.data(), (void*)(uintptr_t) dout, (2 + 2 * cap) * 4, nullptr);
    const int cnt = out[0];
    if (kind == 2) {
        const bool ok = cnt == n;
        std::printf("cand_topk flat: cnt=%d %s\n", cnt, ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    bool ok = cnt >= K && cnt <= cap;
    std::vector<char> got(n, 0);
    for (int i = 0; i < std::min(cnt, cap) && ok; ++i) {
        const int id = out[2 + i];
        float v; std::memcpy(&v, &out[2 + cap + i], 4);
        ok = id >= 0 && id < n && !got[id] && v == x[id];
        if (ok) got[id] = 1;
    }
    if (ok) {
        std::vector<float> sorted = x;
        std::nth_element(sorted.begin(), sorted.begin() + (K - 1), sorted.end(), std::greater<float>());
        const float kth = sorted[K - 1];
        for (int i = 0; i < n && ok; ++i) ok = got[i] || x[i] < kth;
    }
    std::printf("cand_topk %s: cnt=%d %s\n", kind ? "ties" : "spread", cnt, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main() {
    int bad = 0;
    bad += run_kind(0);
    bad += run_kind(1);
    bad += run_kind(2);
    std::printf("ik2_cand_topk_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
