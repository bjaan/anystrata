// vulkan/src/tests/pack_rms_rows_vk_parity.cpp — strata::prefill::rms_rows on Vulkan.
//
// The contract is src/prefill/kernels.cu:1991's rms_rows_kernel, read against a double reference:
// each row is normalised over `cols` while walking a stride of `ld`, then scaled by w.  Two shapes
// matter beyond the obvious one:
//   * ld > cols — a PADDED row.  CUDA normalises over cols but strides by ld, so the tail between
//     them must be left untouched.  A port that conflated the two would pass a square test and fail
//     here, which is why this case exists rather than being folded into the first.
//   * cols not a multiple of 256 — the strided loop's last partial iteration, where the CUDA block's
//     256 threads do not divide the row evenly.
//
// Tolerance: the CUDA kernel uses rsqrtf (a hardware approximate reciprocal square root); GLSL has no
// rsqrt, so the .comp writes 1.0/sqrt and the difference is real, not a transcription slip.  The band
// is the in-tree one for f32 reductions (rel 2e-5), never loosened to make a case pass.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata;

namespace {

int run_case(const char* name, int rows, int cols, int ld, float eps, double tol) {
    std::mt19937 rng(1234 + rows * 31 + cols * 7 + ld);
    std::uniform_real_distribution<float> u(-3.0f, 3.0f);

    // The arena holds rows*ld floats; only the first `cols` of each row are written by the kernel.
    std::vector<float> x((size_t) rows * (size_t) ld, 0.0f);
    std::vector<float> src((size_t) rows * (size_t) ld, 0.0f);
    std::vector<float> w((size_t) cols);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            const float v = u(rng);
            src[(size_t) r * (size_t) ld + (size_t) c] = v;
            x[(size_t) r * (size_t) ld + (size_t) c] = v;
        }
    for (auto& v : w) v = u(rng) * 0.5f;

    vk::Arena& a = vk::Arena::instance();
    const uint64_t sx = (uint64_t) x.size() * 4, sw = (uint64_t) w.size() * 4;
    const uint64_t dx = a.alloc(sx), dw = a.alloc(sw);
    vk::copy_h2d((void*)(uintptr_t) dx, src.data(), sx, nullptr);
    vk::copy_h2d((void*)(uintptr_t) dw, w.data(), sw, nullptr);

    prefill::rms_rows((float*) strata_vk_compat::wrap((vk::DevicePtr) dx),
                      (const float*) strata_vk_compat::wrap((vk::DevicePtr) dw),
                      rows, cols, ld, eps, nullptr);

    std::vector<float> got(x.size(), 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dx, sx, nullptr);

    double worst = 0;
    size_t at = 0;
    bool tail_dirty = false;
    for (int r = 0; r < rows; ++r) {
        // The double reference: sum over cols only, then scale.
        double ss = 0;
        for (int c = 0; c < cols; ++c) {
            const double v = src[(size_t) r * (size_t) ld + (size_t) c];
            ss += v * v;
        }
        const double s = 1.0 / std::sqrt(ss / (double) cols + (double) eps);
        for (int c = 0; c < cols; ++c) {
            const size_t i = (size_t) r * (size_t) ld + (size_t) c;
            const double want = (double) src[i] * s * (double) w[c];
            const double rel = std::fabs((double) got[i] - want) / std::max(1e-3, std::fabs(want));
            if (rel > worst) { worst = rel; at = i; }
        }
        // The pad between cols and ld must be untouched — the kernel never writes it.
        for (int c = cols; c < ld; ++c)
            if (got[(size_t) r * (size_t) ld + (size_t) c] != 0.0f) tail_dirty = true;
    }

    const bool pass = worst < tol && !tail_dirty;
    std::printf("%-30s rows %d cols %d ld %d: worst rel %.3e%s %s\n", name, rows, cols, ld, worst,
                tail_dirty ? " (PAD WRITTEN)" : "", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_rms_rows_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_rms_rows_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }
    int bad = 0;
    // The square case: ld == cols.
    bad += run_case("rms_rows (square)", 5, 2048, 2048, 1e-6f, 2e-5);
    // A padded row: the tail between cols and ld must survive untouched.
    bad += run_case("rms_rows (padded)", 5, 2048, 2304, 1e-6f, 2e-5);
    // cols not a multiple of the 256-thread block: the partial last iteration.
    bad += run_case("rms_rows (ragged)", 7, 1000, 1024, 1e-5f, 2e-5);
    // One row, the decode shape.
    bad += run_case("rms_rows (single)", 1, 2048, 2048, 1e-6f, 2e-5);
    std::printf("pack_rms_rows_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}