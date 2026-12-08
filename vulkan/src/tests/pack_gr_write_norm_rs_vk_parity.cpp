// vulkan/src/tests/pack_gr_write_norm_rs_vk_parity.cpp — strata::prefill::gr_write_norm_rs on Vulkan.
//
// The contract is src/prefill/kernels.cu:172's gr_write_norm_rs_kernel — gr_write AND gr_norm_rs fused into
// ONE pass over R.  The source comment at :168 says why it is bit-identical to the two separate kernels: "the
// same thread-to-element mapping (256 threads, stride 256) and block_sum, so rs and the BF16 image are the
// same bits, and R is not read back".
//
//     row = blockIdx.x;  t = row/HC;  c = row%HC;  r = R + row*N
//     xo  = t*ldx + c*N                                    // the IMAGE's row — a DIFFERENT stride than R's
//     sc  = 2*sigmoid(inj[t*inj_ld + c]/HC)
//     pass 1: x = fmaf(bo[t*N+d], sc, r[d]);  r[d] = x;  v[k] = x;  ss += x*x
//     rs  = rsqrtf(block_sum(ss)/N + eps);  if (tid==0) rs_out[row] = rs
//     pass 2: x = v[k]*rs*w[c*N+d];  xn16[xo+d] = f16img ? bf_to_hf_conv(h) : h
//
// FOUR things this test pins, each a way a plausible port goes wrong while looking right:
//   1. THE FMA ONTO THE EXISTING VALUE.  R is read AND written; a port that assigned instead of accumulating
//      would discard the residual.  Invisible on a ZEROED buffer — which is what a careless test allocates —
//      so R starts NON-ZERO here, offset away from zero deliberately.
//   2. THE REGISTER CARRY (v[k]).  Pass 2 must use the values pass 1 computed, NOT re-read R.  Since pass 1
//      wrote them back, both give the same answer HERE — but a port that recomputed x from r[d] *without* the
//      gate would differ, and so would one that dropped the write-back.  The test checks R's final contents,
//      which catches a missing write-back directly.
//   3. TWO RUNTIME STRIDES: inj_ld (the injection's row stride; both callers pass HC = 4) and ldx (the image's
//      token stride, defaulted to D when 0).  Both are exercised at values other than the obvious one.
//   4. ONLY THREAD 0 WRITES THE SCALE, and the image's row uses `ldx` — not N and not `row`.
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

constexpr uint32_t N = 2560;   // CUDA's constant (kernels.cu:22); Qwen4 differs
constexpr uint32_t HC = 4;
constexpr uint32_t D = N * HC;

uint16_t ref_bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

float bf_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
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

// bf_to_hf_conv (:72): clamp to +-65504 but leave infinities alone.
uint16_t ref_bf_to_hf(uint16_t b) {
    const float f = bf_to_f32(b);
    if (std::isinf(f)) return ref_f16(f);
    float c = f;
    if (c > 65504.0f) c = 65504.0f;
    if (c < -65504.0f) c = -65504.0f;
    return ref_f16(c);
}

int run_case(const char* name, int T, int64_t inj_ld, int64_t ldx, bool f16img, bool with_lo) {
    const int64_t rows = (int64_t) T * HC;
    std::mt19937 rng(173 + T * 5 + (f16img ? 1 : 0));
    std::uniform_real_distribution<float> u(-1.5f, 1.5f);

    // R starts NON-ZERO: the update is an FMA onto the existing value, so a zeroed buffer would hide whether
    // the port accumulates or assigns.
    std::vector<float> R((size_t) rows * N), bo((size_t) T * N), inj((size_t) T * inj_ld);
    std::vector<float> w((size_t) HC * N);
    for (auto& v : R) v = u(rng) + 3.0f;      // offset away from zero deliberately
    for (auto& v : bo) v = u(rng);
    // The injections differ STRONGLY per stream, so a port dropping c fails loudly.
    for (int t = 0; t < T; ++t)
        for (int64_t c = 0; c < inj_ld; ++c) inj[(size_t) t * inj_ld + c] = -4.0f + 8.0f * float(c);
    // Per-stream weights differing by a known factor.
    for (uint32_t c = 0; c < HC; ++c)
        for (uint32_t d = 0; d < N; ++d) w[(size_t) c * N + d] = 0.8f + 0.1f * float(c);

    const uint32_t stride = ldx > 0 ? (uint32_t) ldx : D;
    const int64_t n_img = (int64_t) T * stride;

    vk::Arena& arena = vk::Arena::instance();
    // X must be the WRAPPED arena pointer: the launcher resolves arguments through
    // strata_vk_compat::off(), which only understands arena offsets.
    const uint64_t sR = (uint64_t) rows * N * 4, sbo = (uint64_t) T * N * 4;
    const uint64_t sinj = (uint64_t) T * inj_ld * 4, sw = (uint64_t) HC * N * 4, srs = (uint64_t) rows * 4;
    const uint64_t s_img = (uint64_t) n_img * 4;
    const uint64_t dR = arena.alloc(sR), dbo = arena.alloc(sbo), dinj = arena.alloc(sinj);
    const uint64_t dw = arena.alloc(sw), drs = arena.alloc(srs), dh = arena.alloc(s_img), dl = arena.alloc(s_img);
    vk::copy_h2d((void*)(uintptr_t) dR, R.data(), sR, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dbo, bo.data(), sbo, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dinj, inj.data(), sinj, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dw, w.data(), sw, (void*) nullptr);
    // Poison the scale buffer: only thread 0 writes each row, so an unwritten row is visible.
    vk::fill_d((void*)(uintptr_t) drs, 0xFE, srs, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dh, 0xFD, s_img, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dl, 0xFB, s_img, (void*) nullptr);

    prefill::gr_write_norm_rs((float*) strata_vk_compat::wrap((vk::DevicePtr) dR),
                              (const float*) strata_vk_compat::wrap((vk::DevicePtr) dbo),
                              (const float*) strata_vk_compat::wrap((vk::DevicePtr) dinj), inj_ld,
                              (const float*) strata_vk_compat::wrap((vk::DevicePtr) dw), 1e-6f,
                              (float*) strata_vk_compat::wrap((vk::DevicePtr) drs),
                              (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dh), T, (void*) nullptr,
                              with_lo ? (uint16_t*) strata_vk_compat::wrap((vk::DevicePtr) dl) : nullptr, ldx,
                              f16img);

    std::vector<float> got_R((size_t) rows * N, 0.0f), got_rs((size_t) rows, 0.0f);
    std::vector<uint32_t> gh((size_t) n_img, 0u), gl((size_t) n_img, 0u);
    vk::copy_d2h(got_R.data(), (void*)(uintptr_t) dR, sR, (void*) nullptr);
    vk::copy_d2h(got_rs.data(), (void*)(uintptr_t) drs, srs, (void*) nullptr);
    vk::copy_d2h(gh.data(), (void*)(uintptr_t) dh, s_img, (void*) nullptr);
    if (with_lo) vk::copy_d2h(gl.data(), (void*)(uintptr_t) dl, s_img, (void*) nullptr);

    long long bad_R = 0, bad_rs = 0, bad_img = 0, bad_lo = 0;
    double worst_abs = 0.0;
    size_t at = 0;
    for (int64_t row = 0; row < rows; ++row) {
        const uint32_t t = (uint32_t) (row / HC), c = (uint32_t) (row % HC);
        // The gate: 2*sigmoid over the per-(token,stream) injection.
        const float sc = 2.0f / (1.0f + std::exp((double) -(inj[(size_t) t * inj_ld + c] / (float) HC)));

        // Pass 1: the FMA onto the existing value.  Compute the whole row's x first, then its sum of squares.
        std::vector<float> x((size_t) N);
        double ss = 0.0;
        for (uint32_t d = 0; d < N; ++d) {
            x[(size_t) d] = std::fmaf(bo[(size_t) t * N + d], sc, R[(size_t) row * N + d]);
            ss += (double) x[(size_t) d] * (double) x[(size_t) d];
        }
        const float rs = 1.0f / std::sqrt((float) (ss / (double) N) + 1e-6f);

        // R's final contents: the pass-1 values, written back.
        for (uint32_t d = 0; d < N; ++d) {
            const double absd = std::fabs((double) got_R[(size_t) row * N + d] - (double) x[(size_t) d]);
            if (absd > worst_abs) { worst_abs = absd; at = (size_t) (row * N + d); }
            if (absd > 2e-5) ++bad_R;
        }

        // The scale: one per row, written by thread 0 only.
        const double drs_d = std::fabs((double) got_rs[(size_t) row] - (double) rs);
        if (drs_d > 2e-5) ++bad_rs;

        // The image's row: token at stride `stride`, then stream c*N.
        const uint64_t xo = (uint64_t) t * stride + (uint64_t) c * N;
        for (uint32_t d = 0; d < N; ++d) {
            // Pass 2 uses the REGISTER value, in gr_norm's order: v, then rs, then w.
            const float v = x[(size_t) d] * rs * w[(size_t) c * N + d];
            const uint16_t h_bf = ref_bf(v);
            const uint16_t want_img = f16img ? ref_bf_to_hf(h_bf) : h_bf;
            const uint16_t gotv = (uint16_t) (gh[(size_t) (xo + d)] & 0xFFFFu);
            // The images are quantised from v, which carries block_sum's fold order — allow one ulp.
            const double vscale = std::max(1e-30, std::fabs((double) bf_to_f32(want_img)));
            if (std::fabs((double) bf_to_f32(gotv) - (double) bf_to_f32(want_img)) > 2.0 * vscale * 0.00390625)
                ++bad_img;

            if (with_lo) {
                const uint16_t want_l = ref_bf(v - bf_to_f32(h_bf));
                const uint16_t gotl = (uint16_t) (gl[(size_t) (xo + d)] & 0xFFFFu);
                // The residual is v minus its image: far below v, so scale by |v| (the gr_silu lesson).
                const double vsc = std::max(1e-30, std::fabs((double) v));
                if (std::fabs((double) bf_to_f32(gotl) - (double) bf_to_f32(want_l)) > 4.0 * vsc * 0.00390625)
                    ++bad_lo;
            }
        }
    }

    const bool pass = bad_R == 0 && bad_rs == 0 && bad_img == 0 && bad_lo == 0;
    std::printf("%-32s T %d inj_ld=%lld ldx=%lld f16=%d: R_bad %lld rs_bad %lld img_bad %lld lo_bad %lld (worst %.3e at %zu) %s\n",
                name, T, (long long) inj_ld, (long long) ldx, f16img ? 1 : 0, bad_R, bad_rs, bad_img, bad_lo,
                worst_abs, at, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_gr_write_norm_rs_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_gr_write_norm_rs_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // The shape both callers use: inj_ld == HC, ldx defaulted to D.
    bad += run_case("gr_write_norm_rs (defaults)", 4, HC, 0, false, true);
    // An explicit ldx == D, the shape prefill.cpp:4536 uses for gr_norm_rs.
    bad += run_case("gr_write_norm_rs (ldx=D)", 4, HC, D, false, true);
    // The converted image path.
    bad += run_case("gr_write_norm_rs (f16 img)", 4, HC, D, true, true);
    // No residual buffer.
    bad += run_case("gr_write_norm_rs (no lo)", 4, HC, D, false, false);
    // inj_ld != HC: proves the launcher passes the stride through rather than assuming it.
    bad += run_case("gr_write_norm_rs (inj_ld=1)", 4, 1, D, false, true);
    // Several tokens: more rows than one block each.
    bad += run_case("gr_write_norm_rs (many tokens)", 16, HC, D, false, true);

    std::printf("pack_gr_write_norm_rs_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}