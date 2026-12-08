// vulkan/src/tests/pack_ple_history_vk_parity.cpp — strata::kernels::ple_history_advance on Vulkan, exact.
//
// The contract is src/kernels/cuda/ple.cu:46's history_advance_kernel:
//     column = history + channel * NG_HIST          // COLUMN-MAJOR
//     for row in 0..NG_HIST-2: column[row] = column[row + 1]
//     column[NG_HIST - 1] = normalized[channel]
//
// A pure shift with NO arithmetic, so the result is bit-identical and this compares words exactly.
//
// TWO things this test pins:
//   1. THE LAYOUT IS COLUMN-MAJOR.  The channel is the OUTER index and its NG_HIST rows are contiguous within
//      a channel.  A port that indexed it row-major would shift the wrong elements — plausible values, wrong
//      history, and no error anywhere.  The test's input makes every channel's column distinct so a transposed
//      read cannot accidentally match.
//   2. THE NEW VALUE LANDS IN THE LAST SLOT — the column is newest-at-the-end.  A port that wrote the first
//      slot instead would reverse the history's direction, which only shows up on the second call.
#include "strata/kernels/ple.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata;

namespace {

using kernels::NG_HC_DIM;
using kernels::NG_HIST;

constexpr int NCH = NG_HC_DIM;   // 10240 for the compiled geometry
constexpr int NHIST = NG_HIST;   // 9

int run_case(const char* name, bool second_call) {
    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t s_hist = (uint64_t) NCH * NHIST * 4, s_norm = (uint64_t) NCH * 4;
    const uint64_t dhist = arena.alloc(s_hist), dnorm = arena.alloc(s_norm);

    // Every channel's column is DISTINCT and increasing, so a transposed or reversed read cannot match.
    std::vector<float> hist((size_t) NCH * NHIST), norm((size_t) NCH);
    for (int c = 0; c < NCH; ++c)
        for (int r = 0; r < NHIST; ++r) hist[(size_t) c * NHIST + r] = float(c) * 100.0f + float(r);
    for (int c = 0; c < NCH; ++c) norm[(size_t) c] = float(c) + 0.5f;

    vk::copy_h2d((void*)(uintptr_t) dhist, hist.data(), s_hist, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dnorm, norm.data(), s_norm, (void*) nullptr);

    // The reference: the same shift.
    std::vector<float> want = hist;
    for (int c = 0; c < NCH; ++c) {
        float* col = want.data() + (size_t) c * NHIST;
        for (int r = 0; r + 1 < NHIST; ++r) col[r] = col[r + 1];
        col[NHIST - 1] = norm[(size_t) c];
    }

    kernels::ple_history_advance((float*) strata_vk_compat::wrap((vk::DevicePtr) dhist),
                                 (const float*) strata_vk_compat::wrap((vk::DevicePtr) dnorm), (void*) nullptr);

    // A second call exercises the direction: the newest value must again land last, not first.
    if (second_call) {
        std::vector<float> norm2((size_t) NCH);
        for (int c = 0; c < NCH; ++c) norm2[(size_t) c] = float(c) * -1.0f;
        vk::copy_h2d((void*)(uintptr_t) dnorm, norm2.data(), s_norm, (void*) nullptr);
        kernels::ple_history_advance((float*) strata_vk_compat::wrap((vk::DevicePtr) dhist),
                                     (const float*) strata_vk_compat::wrap((vk::DevicePtr) dnorm),
                                     (void*) nullptr);
        for (int c = 0; c < NCH; ++c) {
            float* col = want.data() + (size_t) c * NHIST;
            for (int r = 0; r + 1 < NHIST; ++r) col[r] = col[r + 1];
            col[NHIST - 1] = norm2[(size_t) c];
        }
    }

    std::vector<float> got((size_t) NCH * NHIST, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dhist, s_hist, (void*) nullptr);

    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t a, b;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &want[i], 4);
        if (a != b) { if (!seen) { first_at = i; seen = true; } ++bad; }
    }

    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool pass = bad == 0;
    std::printf("%-34s: %s%s %s\n", name, pass ? "exact" : "MISMATCH", note.c_str(), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_ple_history_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_ple_history_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    bad += run_case("ple_history_advance (one call)", false);
    // The second call is what proves the DIRECTION: a port writing the first slot instead of the last would
    // pass the single-call case and fail here.
    bad += run_case("ple_history_advance (two calls)", true);

    std::printf("pack_ple_history_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}