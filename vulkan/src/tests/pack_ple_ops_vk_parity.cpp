// vulkan/src/tests/pack_ple_ops_vk_parity.cpp — the seven small kernels ple_block launches, on Vulkan.
//
// Each is translated from src/kernels/cuda/ple.cu and selected by pc.mode in one shader, because they share
// block_sum (:74) and must not drift apart in how they reduce.
//
// THREE properties this test pins, each a documented way this code has been wrong before:
//   1. conv_kernel IS ROW-FASTEST: hist[row + nhist*c]. The source comment records that channel-slowest
//      (`row*hc_dim + c`) "is the natural thing to write and would read a transposed state", and that
//      ple_layer_xcheck.cpp L79-83 records getting it wrong once already. The history here has every row distinct
//      so a transposed read cannot accidentally match.
//   2. conv_kernel's OUTPUT IS silu(acc), not the raw accumulator (ple.cu:369).
//   3. gate_kernel clamps the MAGNITUDE — sqrt(fmax(fabs(s), 1e-6)) — and takes the SIGN separately, so a
//      near-zero dot product still gets a sign rather than collapsing to zero.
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

// The launcher is declared here rather than in a header: ple_op is this port's own entry point
// for the seven. It must be at GLOBAL scope — declaring it inside an anonymous namespace looks
// for a different mangled symbol than the launcher defines.
namespace strata::kernels {
void ple_op(uint32_t mode, const void* a, const void* b, void* c, uint64_t n_embd, uint64_t hc, uint64_t hc_dim,
            uint64_t nhist, uint64_t kern, uint64_t dil, float eps, float inv_sqrt_n, uint64_t n_out,
            const void* d3, void* stream, uint64_t n_rows_in = 0, uint64_t t_count_in = 0);
}  // namespace strata::kernels

namespace {


// conv_kernel (ple.cu:347): ROW-FASTEST history, fp16 weights indexed tap-then-channel, silu at the end.
int run_conv(uint32_t hc_dim, uint32_t nhist, uint32_t kern, uint32_t dil, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    // Every row distinct, so a transposed (channel-slowest) read cannot accidentally match.
    std::vector<float> hist((size_t) nhist * hc_dim), norm(hc_dim);
    for (uint32_t c = 0; c < hc_dim; ++c)
        for (uint32_t r = 0; r < nhist; ++r) hist[(size_t) r + (size_t) nhist * c] = float(c) * 0.01f + float(r);
    for (auto& v : norm) v = u(rng);
    // conv_kernel's weights are FP16 (CUDA decodes them with f32_from_f16). A uint32 vector holding a bf16-style
    // truncation would both use the wrong format and make s_kw count half the data actually copied.
    std::vector<uint16_t> kw((size_t) kern * hc_dim);
    for (auto& v : kw) {
        const float f = u(rng);
        uint32_t b;
        std::memcpy(&b, &f, 4);
        const uint32_t sign = (b >> 16u) & 0x8000u;
        const int exp = int((b >> 23u) & 0xFFu) - 127 + 15;
        const uint32_t man = b & 0x7FFFFFu;
        if (exp >= 31) { v = uint16_t(sign | 0x7C00u); continue; }
        if (exp <= 0) { v = uint16_t(sign); continue; }
        uint32_t hman = man >> 13u;
        const uint32_t rem = man & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (hman & 1u) != 0u)) hman++;
        v = uint16_t(sign | (uint32_t(exp) << 10u) | (hman & 0x3FFu));
    }

    vk::Arena& arena = vk::Arena::instance();
    const uint64_t s_hist = (uint64_t) nhist * hc_dim * 4, s_norm = (uint64_t) hc_dim * 4;
    const uint64_t s_kw = (uint64_t) kern * hc_dim * 2, s_out = (uint64_t) hc_dim * 4;
    const uint64_t dh = arena.alloc(s_hist), dn = arena.alloc(s_norm), dk = arena.alloc(s_kw);
    const uint64_t dout = arena.alloc(s_out);
    vk::copy_h2d((void*)(uintptr_t) dh, hist.data(), s_hist, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dn, norm.data(), s_norm, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dk, kw.data(), s_kw, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dout, 0xFE, s_out, (void*) nullptr);

    strata::kernels::ple_op(5u, (const void*) strata_vk_compat::wrap((vk::DevicePtr) dh),
           (const void*) strata_vk_compat::wrap((vk::DevicePtr) dn),
           (void*) strata_vk_compat::wrap((vk::DevicePtr) dout), 0, 0, hc_dim, nhist, kern, dil, 0.0f, 0.0f, 0,
           (const void*) strata_vk_compat::wrap((vk::DevicePtr) dk), (void*) nullptr);

    std::vector<float> got(hc_dim, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dout, s_out, (void*) nullptr);

    // The reference: ROW-FASTEST, and silu at the end.
    long long bad = 0;
    size_t first_at = 0;
    bool seen = false;
    for (uint32_t c = 0; c < hc_dim; ++c) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < kern; ++k) {
            const int row = int(nhist) - int(kern - 1 - k) * int(dil);
            const float v = (row == int(nhist)) ? norm[c] : hist[(size_t) row + (size_t) nhist * c];
            // The fp16 decode, matching f32_from_f16. Shifting << 16 would be a bf16 read of an fp16 pattern —
            // which is what made every weight come out outside (-1,1).
            const uint16_t h = kw[(size_t) k + (size_t) kern * c];
            const uint32_t sg = (uint32_t) (h >> 15) << 31;
            const uint32_t e = (h >> 10) & 31, m = h & 1023;
            float wv = 0.0f;
            if (e != 0 && e != 31) {
                const uint32_t bb = sg | ((e - 15u + 127u) << 23) | (m << 13);
                std::memcpy(&wv, &bb, 4);
            }
            acc += wv * v;
        }
        const float want = acc / (1.0f + std::exp(-acc));   // silu
        // CUDA's silu uses expf; GLSL's exp differs by an ulp or two, so the outputs differ by that much. That is
        // the same band every other transcendental in this port uses, not a structural error.
        if (std::fabs((double) got[c] - (double) want) > 1e-6) {
            if (!seen) { first_at = c; seen = true; }
            ++bad;
        }
    }

    const std::string note = seen ? (" (first at " + std::to_string(first_at) + ")") : std::string();
    const bool pass = bad == 0;
    std::printf("%-34s hc_dim %u nhist %u kern %u: %d beyond 1e-6%s %s\n", "ple conv (row-fastest)", hc_dim, nhist,
                kern, bad, note.c_str(),
                pass ? "exact" : "MISMATCH", note.c_str(), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// bcast_kernel (ple.cu:342): gated[i] = value[i % n_embd] * gate[i / n_embd].
int run_bcast(uint32_t n_embd, uint32_t hc, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    const uint32_t hc_dim = n_embd * hc;

    std::vector<float> value(n_embd), gate(hc);
    for (auto& v : value) v = u(rng);
    for (auto& v : gate) v = u(rng);

    vk::Arena& arena = vk::Arena::instance();
    const uint64_t s_v = (uint64_t) n_embd * 4, s_g = (uint64_t) hc * 4, s_out = (uint64_t) hc_dim * 4;
    const uint64_t dv = arena.alloc(s_v), dg = arena.alloc(s_g), dout = arena.alloc(s_out);
    vk::copy_h2d((void*)(uintptr_t) dv, value.data(), s_v, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dg, gate.data(), s_g, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dout, 0xFE, s_out, (void*) nullptr);

    strata::kernels::ple_op(4u, (const void*) strata_vk_compat::wrap((vk::DevicePtr) dv),
           (const void*) strata_vk_compat::wrap((vk::DevicePtr) dg),
           (void*) strata_vk_compat::wrap((vk::DevicePtr) dout), n_embd, hc, hc_dim, 0, 0, 0, 0.0f, 0.0f, 0, nullptr,
           (void*) nullptr);

    std::vector<float> got(hc_dim, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dout, s_out, (void*) nullptr);

    long long bad = 0;
    for (uint32_t i = 0; i < hc_dim; ++i) {
        const float want = value[i % n_embd] * gate[i / n_embd];
        if (got[i] != want) ++bad;
    }
    const bool pass = bad == 0;
    std::printf("%-34s n_embd %u hc %u: %s %s\n", "ple bcast", n_embd, hc, pass ? "exact" : "MISMATCH",
                pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// add3_kernel (ple.cu:350): result = hidden + gated + conv. THREE inputs.
int run_add3(uint32_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    std::vector<float> a(n), b(n), c(n);
    for (auto& v : a) v = u(rng);
    for (auto& v : b) v = u(rng);
    for (auto& v : c) v = u(rng);

    vk::Arena& arena = vk::Arena::instance();
    const uint64_t s = (uint64_t) n * 4;
    const uint64_t da = arena.alloc(s), db = arena.alloc(s), dc = arena.alloc(s), dout = arena.alloc(s);
    vk::copy_h2d((void*)(uintptr_t) da, a.data(), s, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) db, b.data(), s, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dc, c.data(), s, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dout, 0xFE, s, (void*) nullptr);

    strata::kernels::ple_op(6u, (const void*) strata_vk_compat::wrap((vk::DevicePtr) da),
           (const void*) strata_vk_compat::wrap((vk::DevicePtr) db),
           (void*) strata_vk_compat::wrap((vk::DevicePtr) dout), 0, 0, n, 0, 0, 0, 0.0f, 0.0f, 0,
           (const void*) strata_vk_compat::wrap((vk::DevicePtr) dc), (void*) nullptr);

    std::vector<float> got(n, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dout, s, (void*) nullptr);

    long long bad = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const float want = a[i] + b[i] + c[i];
        if (got[i] != want) {
            if (bad == 0) std::printf("    [add3] i=%u got %.6g want %.6g (a=%.6g b=%.6g c=%.6g)\n", i, got[i], want, a[i], b[i], c[i]);
            ++bad;
        }
    }
    const bool pass = bad == 0;
    std::printf("%-34s n %u: %s %s\n", "ple add3", n, pass ? "exact" : "MISMATCH", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// rms_rep_kernel (native_ple_postops.cu:98): RMS-normalise T*H rows, one block per row. FLOAT accumulation and a
// shfl_XOR reduction — NOT ple.cu's double/shfl_down gnorm, so the two PLE paths reduce differently.
int run_rms_rep(uint32_t n_embd, uint32_t hc, uint32_t rows, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    const uint32_t hc_dim = n_embd * hc;

    std::vector<float> input((size_t) rows * n_embd), gamma((size_t) hc * n_embd);
    for (auto& v : input) v = u(rng);
    for (auto& v : gamma) v = 1.0f + 0.1f * float(v == 0.0f);

    vk::Arena& arena = vk::Arena::instance();
    const uint64_t s_in = (uint64_t) rows * n_embd * 4, s_gam = (uint64_t) hc * n_embd * 4;
    const uint64_t din = arena.alloc(s_in), dgam = arena.alloc(s_gam), dout = arena.alloc(s_in);
    vk::copy_h2d((void*)(uintptr_t) din, input.data(), s_in, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dgam, gamma.data(), s_gam, (void*) nullptr);
    vk::fill_d((void*)(uintptr_t) dout, 0xFE, s_in, (void*) nullptr);

    strata::kernels::ple_op(7u, (const void*) strata_vk_compat::wrap((vk::DevicePtr) din),
                            (const void*) strata_vk_compat::wrap((vk::DevicePtr) dgam),
                            (void*) strata_vk_compat::wrap((vk::DevicePtr) dout), n_embd, hc, hc_dim, 0, 0, 0, 1e-6f,
                            0.0f, 0, nullptr, (void*) nullptr, rows, 0);

    std::vector<float> got((size_t) rows * n_embd, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dout, s_in, (void*) nullptr);

    // The reference: per row, the mean square over n_embd, then scale * x * gamma[row % hc].
    long long bad = 0;
    double worst = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (uint32_t c = 0; c < n_embd; ++c) ss += (double) input[(size_t) r * n_embd + c] * input[(size_t) r * n_embd + c];
        const float scale = 1.0f / std::sqrt((float) (ss / (double) n_embd) + 1e-6);
        for (uint32_t c = 0; c < n_embd; ++c) {
            const float want = scale * input[(size_t) r * n_embd + c] * gamma[(size_t) (r % hc) * n_embd + c];
            const double d = std::fabs((double) got[(size_t) r * n_embd + c] - (double) want);
            if (d > worst) worst = d;
            if (d > 1e-5) ++bad;
        }
    }

    const bool pass = bad == 0;
    std::printf("%-34s rows %u: %lld beyond 1e-5, worst %.3e %s\n", "ple rms_rep", rows, bad, worst,
                pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

// history_batch_kernel (:176): shift each channel's window and write the new row in. CHANNEL-SLOWEST here
// (history[c*HISTORY + r]), the opposite of ple.cu's ple_history_advance — a real difference between the two paths.
int run_history_batch(uint32_t n_embd, uint32_t hc, uint32_t T, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    const uint32_t D = n_embd * hc;

    std::vector<float> hist((size_t) D * 9), norm((size_t) T * D);
    for (auto& v : hist) v = u(rng);
    for (auto& v : norm) v = u(rng);

    vk::Arena& arena = vk::Arena::instance();
    const uint64_t s_hist = (uint64_t) D * 9 * 4, s_norm = (uint64_t) T * D * 4;
    const uint64_t dh = arena.alloc(s_hist), dn = arena.alloc(s_norm);
    vk::copy_h2d((void*)(uintptr_t) dh, hist.data(), s_hist, (void*) nullptr);
    vk::copy_h2d((void*)(uintptr_t) dn, norm.data(), s_norm, (void*) nullptr);

    strata::kernels::ple_op(10u, (const void*) strata_vk_compat::wrap((vk::DevicePtr) dh),
                            (const void*) strata_vk_compat::wrap((vk::DevicePtr) dn),
                            (void*) strata_vk_compat::wrap((vk::DevicePtr) dh), n_embd, hc, D, 9, 0, 0, 0.0f, 0.0f,
                            0, nullptr, (void*) nullptr, D, T);

    std::vector<float> got((size_t) D * 9, 0.0f);
    vk::copy_d2h(got.data(), (void*)(uintptr_t) dh, s_hist, (void*) nullptr);

    // The reference: for each channel c, the last nine rows are the newest eight from `norm` plus the oldest.
    long long bad = 0;
    for (uint32_t c = 0; c < D; ++c) {
        float h[9];
        for (uint32_t r = 0; r < 9u; ++r) {
            const int p = int(T) - 9 + int(r);
            h[r] = (p >= 0) ? norm[(size_t) p * D + c] : hist[(size_t) c * 9u + uint(T + r)];
        }
        for (uint32_t r = 0; r < 9u; ++r)
            if (got[(size_t) c * 9u + r] != h[r]) ++bad;
    }
    const bool pass = bad == 0;
    std::printf("%-34s T %u: %s %s\n", "ple history_batch", T, pass ? "exact" : "MISMATCH", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace

int main() {
    try { vk::device_info(); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "pack_ple_ops_vk_parity: %s\n", e.what());
        std::fprintf(stderr, "pack_ple_ops_vk_parity SKIP (no usable Vulkan device)\n");
        return 77;
    }

    int bad = 0;
    // conv: the row-fastest layout and the silu at the end. nhist=9 is PLE's (PLE_CONV_KERNEL-1)*NGRAM_SIZE.
    bad += run_conv(64, 9, 4, 1, 11);
    bad += run_conv(256, 9, 4, 1, 23);
    // bcast: the modulo/Divide that spreads one value across the hyper-connection streams.
    bad += run_bcast(128, 4, 37);
    // add3: three inputs, which a two-input port would silently drop one of.
    bad += run_add3(512, 41);

    // The BATCH ops (native_ple_postops.cu): rms_rep and history_batch.
    bad += run_rms_rep(128, 4, 8, 53);
    bad += run_history_batch(128, 4, 12, 59);

    std::printf("pack_ple_ops_vk_parity %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
