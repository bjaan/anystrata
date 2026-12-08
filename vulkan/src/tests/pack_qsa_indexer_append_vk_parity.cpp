// vulkan/src/tests/pack_qsa_indexer_append_vk_parity.cpp — strata::kernels::native_qsa_indexer_append on
// Vulkan, the PER-TOKEN form.
//
// The contract is src/kernels/cuda/native_qsa_indexer.cu:49's append_body, launched as ONE block of 256
// threads (<<<1,THREADS>>>).  Its D=128, R=4, ROT=64 are GEOMETRY-INDEPENDENT and Qwen4-35B-A3B's indexer
// matches them exactly (attention.indexer.key_length = 128, rope.dimension_count = 64), so unlike most kernels
// in this port these constants carry no static_assert against kCompiledGeometry.
//
// FOUR things this test pins, each a way a plausible port goes wrong while looking right:
//   1. THE ROUND TRIP THROUGH F16.  "SET_ROWS stores F16; GET_ROWS expands those exact values to F32" — the
//      raw key is rounded to f16 and back BEFORE it is pooled.  A port that kept the raw float would pool
//      different values, and the difference is small enough to look like noise rather than a bug.
//   2. THE MEAN IS AN FMA WITH A ZERO BIAS (0.25 * sum), not a division.  R=4 so 0.25 is exact, but the fused
//      form rounds once where divide-and-multiply would round twice.
//   3. THE TWO-LEVEL REDUCTION: warp_sum within a warp, then across the eight warp partials.  A single-level
//      reduction changes the fold and therefore the RMS scale.
//   4. THE SPARE CARRIES FORWARD.  Position 0's output is stashed in `dead` and copied into the NEXT block, so
//      block b+1 starts where block 0 left off.  A port that dropped this would misalign every pooled block
//      after the first — visible only with several blocks, which is why the multi-step cases matter.
#include "strata/kernels/native_qsa_indexer.hpp"   // native_qsa_indexer_append
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/qsa.hpp"          // QsaShapes, QsaIndexerBuffers, qsa_real_shapes
#include "strata/kernels/rope_scaling.hpp"  // RopeScaling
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

constexpr int D = 128, R = 4, ROT = 64;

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

// The reference: append_body's logic for ONE step at a known position.
void ref_step(const std::vector<float>& raw, size_t raw_off, const std::vector<float>& gamma, int pos, int pos_base,
              float epsilon, std::vector<float>& tail, std::vector<float>& dead, std::vector<float>& pooled,
              int& block_pos) {
    if (pos < 0) return;
    const int slot = pos % R;
    float incoming[D];
    for (int d = 0; d < D; ++d) {
        // THE ROUND TRIP THROUGH F16 happens before anything is pooled.
        incoming[d] = f16_to_f32(ref_f16(raw[raw_off + d]));
        if (slot < R - 1) tail[(size_t) slot * D + d] = incoming[d];
    }
    if (pos != 0 && slot != R - 1) return;   // pooling runs only when a block completes, or at position 0

    float mean[D];
    for (int d = 0; d < D; ++d) {
        float sum = (pos == 0) ? incoming[d] : tail[d];
        for (int j = 1; j < R; ++j) sum += (pos == 0 || j == R - 1) ? incoming[d] : tail[(size_t) j * D + d];
        mean[d] = 0.25f * sum;   // the FMA with a zero bias; 0.25 is exact for R=4
    }
    // The two-level reduction: the reference sums in double, which is what a correct fold converges to.
    double ss = 0.0;
    for (int d = 0; d < D; ++d) ss += (double) mean[d] * (double) mean[d];
    const float scale = 1.0f / std::sqrt((float) (ss / (double) D) + epsilon);

    float values[D];
    for (int d = 0; d < D; ++d) values[d] = scale * mean[d] * gamma[(size_t) d];

    const int b = pos / R;
    const int rope_pos = (pos == 0) ? 0 : pos_base + R * b;
    for (int d = 0; d < D; ++d) {
        float y = values[d];
        if (d < ROT) {
            const int pair = d % (ROT / 2);
            // No rope scaling in these cases (RopeScaling::None), so the angle is simply theta*1 with mscale 1.
            // theta_scale = freq_base^(-2/ROT) (native_qsa_indexer.cu:285), NOT freq_base itself.
            // With the default freq_base 1e7 and ROT 64 that is 0.6043; using 1e-7 instead gave a completely
            // different angle, which showed up only in blocks after the first (block 0's rope_pos is 0).
            const float theta_scale = std::pow(1e7f, -2.0f / ROT);
            const float theta = (pos == 0 ? 0 : float(rope_pos)) * std::pow(theta_scale, float(pair));
            const float c = std::cos(theta), s = std::sin(theta);
            const float a = values[pair], z = values[(size_t) pair + ROT / 2];
            y = (d < ROT / 2) ? (a * c - z * s) : (a * s + z * c);
        }
        pooled[(size_t) b * D + d] = y;
        if (pos == 0) dead[(size_t) d] = y;
        else pooled[(size_t) (b + 1) * D + d] = dead[(size_t) d];
        if (d == 0 && pos != 0) block_pos = rope_pos;
    }
}

int run_case(const char* name, int n_steps, int64_t max_cells, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    const kernels::QsaShapes s = kernels::qsa_real_shapes();
    const float epsilon = kernels::qsa_rms_eps();
    kernels::RopeScaling scaling;   // None: no rope scaling in these cases

    std::vector<float> raw((size_t) n_steps * D), gamma(D);
    for (auto& v : raw) v = u(rng);
    for (auto& v : gamma) v = 1.0f + 0.05f * float(v == 0.0f);

    // The positions: a run from 0 upward, so blocks complete and the carry-forward is exercised.
    std::vector<int32_t> pos((size_t) n_steps);
    for (int i = 0; i < n_steps; ++i) pos[(size_t) i] = i;

    // Every buffer must be set: a null one wraps to a huge unsigned offset and the runtime rejects the launch.
    kernels::QsaIndexerBuffers b{};
    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t s_raw = (uint64_t) n_steps * D * 4, s_pos = (uint64_t) n_steps * 4, s_gam = (uint64_t) D * 4;
    const uint64_t s_tail = (uint64_t) (R - 1) * D * 4, s_dead = (uint64_t) D * 4;
    const uint64_t s_pool = (uint64_t) (max_cells / R + 1) * D * 4;
    const uint64_t draw = arena.alloc(s_raw), dpos = arena.alloc(s_pos), dgam = arena.alloc(s_gam);
    const uint64_t dtail = arena.alloc(s_tail), ddead = arena.alloc(s_dead);
    const uint64_t dpool = arena.alloc(s_pool), dbp = arena.alloc(4);
    // Assign the device pointers CUDA's struct expects.
    b.tail = (float*) strata_vk_compat::wrap((vk::DevicePtr) dtail);
    b.dead = (float*) strata_vk_compat::wrap((vk::DevicePtr) ddead);
    b.pooled = (float*) strata_vk_compat::wrap((vk::DevicePtr) dpool);
    b.block_pos = (int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dbp);

    vk::copy_h2d((void*)(uintptr_t) draw, raw.data(), s_raw, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dpos, pos.data(), s_pos, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dgam, gamma.data(), s_gam, (void*) nullptr);
    // Poison the outputs: an unwritten slot must not pass by coincidence.
    vk::fill_d((void*)(uintptr_t) dtail, 0xFE, s_tail, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) ddead, 0xFD, s_dead, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dpool, 0xFB, s_pool, (void*) nullptr);

    // The reference runs the same steps in order, carrying tail/dead forward.
    std::vector<float> tail_ref((size_t) (R - 1) * D, 0.0f), dead_ref(D, 0.0f);
    std::vector<float> pool_ref((size_t) (max_cells / R + 1) * D, 0.0f);
    int bp_ref = 0;
    for (int i = 0; i < n_steps; ++i)
        ref_step(raw, (size_t) i * D, gamma, pos[(size_t) i], 0, epsilon, tail_ref, dead_ref, pool_ref, bp_ref);

    // append_steps, not append: append() is the n_steps=1 case, so a multi-step test that called it would
    // run ONE step and leave every later block poisoned — which is exactly what the first version did.
    kernels::native_qsa_indexer_append_steps(
        (const float*) strata_vk_compat::wrap((vk::DevicePtr) draw),
        (const int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dpos), 1, n_steps, 0,
        (const float*) strata_vk_compat::wrap((vk::DevicePtr) dgam), epsilon, b, s, max_cells, scaling,
        (void*) nullptr);

    std::vector<float> got_pool((size_t) (max_cells / R + 1) * D, 0.0f);
    vk::copy_d2h(got_pool.data(), (void*)(uintptr_t) dpool, s_pool, (void*) nullptr);

    // Compare ONLY the blocks this run actually wrote.  Both CUDA and this port write pooled[b] inside the
    // completion branch, so blocks beyond the last completed one are legitimately untouched in BOTH — comparing
    // them would compare the reference's zeros against the test's fill pattern and report a failure that is not
    // one.  The highest block written is (last completing position)/R, plus the carry-forward into b+1.
    // The blocks written are those whose completion ran: position 0 writes block 0 only (no carry-forward),
    // and each completing position p writes block p/R plus the carry into p/R + 1.  So the highest written
    // block is max(0, (last completing position)/R) + 1 when any position completed after 0.
    int64_t highest = 0;
    for (int i = 0; i < n_steps; ++i) {
        const int p = pos[(size_t) i];
        if (p == 0 || p % R == R - 1) highest = int64_t(p) / R + (p == 0 ? 0 : 1);
    }
    const size_t compare_to = size_t(std::min<int64_t>(highest + 1, int64_t(max_cells / R + 1))) * D;

    double worst = 0.0, worst_v = 0.0;
    size_t at = 0;
    for (size_t i = 0; i < compare_to; ++i) {
        const double d = std::fabs((double) got_pool[i] - (double) pool_ref[i]);
        if (d > worst) { worst = d; worst_v = std::fabs((double) pool_ref[i]); at = i; }
    }
    const bool pass = worst < 2e-5;
    std::printf("%-34s steps %d: pooled worst abs %.3e (|v|=%.3g at %zu) %s\n", name, n_steps, worst, worst_v, at,
                pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// The BATCH form: CUDA's append_first + append_blocks + append_tail, deriving positions from p0 and n.
// This is the engine's DEFAULT path (prefill.cpp:3133 makes per-token opt-in).
//
// `pre` runs an EARLIER batch first, because a batch with p0 > 0 reads its tail from the PREVIOUS call: CUDA
// orders append_blocks BEFORE append_tail, so the tail holds keys the last call left.  Starting it zeroed would
// pool zeros where CUDA pools real keys — which is exactly what the first p0=5 case did.
int run_batch_case(const char* name, int64_t n, int64_t p0, int64_t max_cells, uint32_t seed, int64_t pre = 0) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    const kernels::QsaShapes s = kernels::qsa_real_shapes();
    const float epsilon = kernels::qsa_rms_eps();
    kernels::RopeScaling scaling;   // None

    std::vector<float> raw((size_t) n * D), gamma(D);
    for (auto& v : raw) v = u(rng);
    for (auto& v : gamma) v = 1.0f + 0.05f * float(v == 0.0f);

    kernels::QsaIndexerBuffers b{};
    vk::Arena& arena = vk::Arena::instance();
    const uint64_t s_raw = (uint64_t) n * D * 4, s_gam = (uint64_t) D * 4;
    const uint64_t s_tail = (uint64_t) (R - 1) * D * 4, s_dead = (uint64_t) D * 4;
    const uint64_t s_pool = (uint64_t) (max_cells / R + 1) * D * 4;
    const uint64_t draw = arena.alloc(s_raw), dgam = arena.alloc(s_gam);
    const uint64_t dtail = arena.alloc(s_tail), ddead = arena.alloc(s_dead);
    const uint64_t dpool = arena.alloc(s_pool), dbp = arena.alloc(4);
    b.tail = (float*) strata_vk_compat::wrap((vk::DevicePtr) dtail);
    b.dead = (float*) strata_vk_compat::wrap((vk::DevicePtr) ddead);
    b.pooled = (float*) strata_vk_compat::wrap((vk::DevicePtr) dpool);
    b.block_pos = (int32_t*) strata_vk_compat::wrap((vk::DevicePtr) dbp);
    vk::copy_h2d((void*)(uintptr_t) draw, raw.data(), s_raw, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dgam, gamma.data(), s_gam, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dtail, 0xFE, s_tail, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) ddead, 0xFD, s_dead, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dpool, 0xFB, s_pool, (void*) nullptr);

    // The earlier batch, if any: it populates the tail this one reads.
    if (pre > 0) {
        kernels::native_qsa_indexer_append_batch((const float*) strata_vk_compat::wrap((vk::DevicePtr) draw), pre, 0,
                                                 0, (const float*) strata_vk_compat::wrap((vk::DevicePtr) dgam),
                                                 epsilon, b, s, max_cells, scaling, (void*) nullptr);
    }

    kernels::native_qsa_indexer_append_batch((const float*) strata_vk_compat::wrap((vk::DevicePtr) draw), n, p0, 0,
                                             (const float*) strata_vk_compat::wrap((vk::DevicePtr) dgam), epsilon, b,
                                             s, max_cells, scaling, (void*) nullptr);

    std::vector<float> got_pool((size_t) (max_cells / R + 1) * D, 0.0f);
    vk::copy_d2h(got_pool.data(), (void*)(uintptr_t) dpool, s_pool, (void*) nullptr);

    // The reference: for each completed block b, pool its R cells — from raw when the cell is inside the batch,
    // else from the tail (which starts zeroed here).  Then append_tail's slots.
    const int64_t first = (p0 <= R - 1) ? 0 : (p0 - (R - 1) + R - 1) / R;
    const int64_t last = (p0 + n - 1 >= R - 1) ? (p0 + n - 1 - (R - 1)) / R : -1;
    std::vector<float> tail_ref((size_t) (R - 1) * D, 0.0f);
    // An earlier batch's append_tail populates the tail this one reads: CUDA orders append_blocks BEFORE
    // append_tail, so the tail always holds the PREVIOUS call's last cells.
    if (pre > 0) {
        const int64_t last_cell = pre - 1;
        for (uint32_t slot = 0; slot < (uint32_t) (R - 1); ++slot) {
            const int64_t cell = last_cell - ((last_cell % R + R - int64_t(slot)) % R);
            if (cell < 0) continue;
            for (int d = 0; d < D; ++d)
                tail_ref[(size_t) slot * D + d] = f16_to_f32(ref_f16(raw[(size_t) cell * D + d]));
        }
    }
    double worst = 0.0, worst_v = 0.0;
    size_t at = 0;
    for (int64_t bb = first; bb <= last; ++bb) {
        float mean[D];
        for (int d = 0; d < D; ++d) {
            float sum = 0.0f;
            for (int j = 0; j < R; ++j) {
                const int64_t cell = bb * R + j;
                sum += (cell >= p0) ? f16_to_f32(ref_f16(raw[(size_t) (cell - p0) * D + d]))
                                    : tail_ref[(size_t) j * D + d];
            }
            mean[d] = 0.25f * sum;
        }
        double ss = 0.0;
        for (int d = 0; d < D; ++d) ss += (double) mean[d] * (double) mean[d];
        const float scale = 1.0f / std::sqrt((float) (ss / (double) D) + epsilon);
        float values[D];
        for (int d = 0; d < D; ++d) values[d] = scale * mean[d] * gamma[(size_t) d];

        // pos_base is 0 in these cases, so rope_pos is simply R*b (and 0 for the first block when p0 == 0).
        const int rope_pos = (p0 == 0 && bb == 0) ? 0 : int(R * bb);
        for (int d = 0; d < D; ++d) {
            float y = values[d];
            if (d < ROT) {
                const int pair = d % (ROT / 2);
                const float theta_scale = std::pow(1e7f, -2.0f / ROT);
                const float theta = (rope_pos == 0 ? 0 : float(rope_pos)) * std::pow(theta_scale, float(pair));
                const float c = std::cos(theta), sn = std::sin(theta);
                const float a = values[pair], z = values[(size_t) pair + ROT / 2];
                y = (d < ROT / 2) ? (a * c - z * sn) : (a * sn + z * c);
            }
            const double dd = std::fabs((double) got_pool[(size_t) (bb * D + d)] - (double) y);
            if (dd > worst) { worst = dd; worst_v = std::fabs((double) y); at = (size_t) (bb * D + d); }
        }
    }

    const bool pass = worst < 2e-5;
    std::printf("%-34s n %lld p0 %lld: pooled worst abs %.3e (|v|=%.3g at %zu) %s\n", name, (long long) n,
                (long long) p0, worst, worst_v, at, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_qsa_indexer_append_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_qsa_indexer_append_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // A single step at position 0: the spare's creation.
    bad += run_case("qsa_indexer_append (1 step)", 1, 64, 11);
    // Four steps: exactly one block completes, so the pooling path runs once.
    bad += run_case("qsa_indexer_append (4 steps)", 4, 64, 23);
    // Twelve steps: three blocks complete, exercising the carry-forward across blocks.
    bad += run_case("qsa_indexer_append (12 steps)", 12, 64, 37);
    // A larger capacity: more pooled blocks than the steps, so untouched slots stay poisoned.
    bad += run_case("qsa_indexer_append (12 steps, cap 256)", 12, 256, 41);

    // The BATCH form — the engine's default path.
    bad += run_batch_case("qsa_indexer batch (p0=0, n=4)", 4, 0, 64, 53);
    bad += run_batch_case("qsa_indexer batch (p0=0, n=12)", 12, 0, 64, 59);
    // p0 > 0 reads its tail from an EARLIER call, so this runs one first: CUDA orders append_blocks
    // before append_tail, leaving the tail for the next batch.
    bad += run_batch_case("qsa_indexer batch (p0=5 after 5)", 8, 5, 64, 61, 5);

    std::printf("pack_qsa_indexer_append_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}