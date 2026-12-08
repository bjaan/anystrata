// vulkan/src/pack/native_ple_postops_vk.cpp — the Vulkan launcher for strata::kernels::native_ple_postops_batch
// (src/kernels/cuda/native_ple_postops.cu:258).
//
// SEVEN launches, reusing ple_ops.comp's modes 7-10 plus its gate and bcast. They are the BATCH forms — T tokens
// at once — and they differ from ple.cu's per-token kernels in two ways that matter:
//   * rms_rep accumulates in FLOAT with a shfl_XOR reduction; ple.cu's gnorm uses DOUBLE with shfl_DOWN. The two
//     PLE paths reduce differently, so they cannot share an implementation.
//   * conv_residual_batch reads history[c*HISTORY + (9+p)] — CHANNEL-SLOWEST — while ple.cu's conv_kernel reads
//     hist[row + nhist*c], ROW-FASTEST. The two really do use opposite layouts.
//
// prefill.cpp:2913 calls this on the serve path, so a trap here ends the run. Qwen4-35B-A3B carries ple.layers = 5.
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace strata::kernels {
// The seven ops live in ple_ops.comp; its launcher defines ple_op at strata::kernels scope. Declaring it inside an
// anonymous namespace here looked for a DIFFERENT mangled symbol and the link failed — the same mistake the PLE
// parity test made.
void ple_op(uint32_t mode, const void* a, const void* b, void* c, uint64_t n_embd, uint64_t hc, uint64_t hc_dim,
            uint64_t nhist, uint64_t kern, uint64_t dil, float eps, float inv_sqrt_n, uint64_t n_out,
            const void* d3, void* stream, uint64_t n_rows_in = 0, uint64_t t_count_in = 0);

namespace {
// native_ple_postops.cu:36. Qwen4-35B-A3B's n_embd is 2048; CUDA hardcodes Flash-Next's 2560.
constexpr uint64_t N = 2048, H = 4, D = N * H, HISTORY = 9;
}  // namespace

void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream) {
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate)
        throw std::invalid_argument("native PLE postops batch: null input or empty batch");

    const uint64_t rows = (uint64_t) T * H;
    const float inv_sqrt_n = 1.0f / std::sqrt((float) N);

    // The device-pointer wrapper. ple_op takes const void* for its inputs and void* for the stream, so the cast
    // belongs at each argument rather than in a single helper's return type.
    auto W = [](const void* p) { return (const void*) strata_vk_compat::wrap((vk::DevicePtr) p); };

    // 1-2: RMS-normalise the key and the hidden state, in place for the key and into query_norm.
    ple_op(7u, W(key), W(w.norm_key), (void*) strata_vk_compat::wrap((vk::DevicePtr) key), N, H, D, 0, 0, 0, 1e-6f,
           inv_sqrt_n, 0, nullptr, stream, rows, (uint64_t) T);
    ple_op(7u, W(hidden), W(w.norm_query), (void*) strata_vk_compat::wrap((vk::DevicePtr) query_norm), N, H, D, 0,
           0, 0, 1e-6f, inv_sqrt_n, 0, nullptr, stream, rows, (uint64_t) T);

    // 3: the gate. native_ple_postops.cu's gate_kernel takes (key, query, gate, scale) — ple_ops' mode 3 has that
    // shape, with the magnitude clamped and the sign taken separately.
    ple_op(3u, W(key), W(query_norm), (void*) strata_vk_compat::wrap((vk::DevicePtr) gate), N, H, D, 0, 0, 0, 0.0f,
           inv_sqrt_n, 0, nullptr, stream, rows, (uint64_t) T);

    // 4: broadcast the value across the hyper-connection streams, scaled by the gate.
    ple_op(8u, W(value), W(gate), (void*) strata_vk_compat::wrap((vk::DevicePtr) gated), N, H, D, 0, 0, 0, 0.0f,
           inv_sqrt_n, 0, nullptr, stream, rows, (uint64_t) T);

    // 5: RMS-normalise the gated values into query_norm for the conv.
    ple_op(7u, W(gated), W(w.norm_conv), (void*) strata_vk_compat::wrap((vk::DevicePtr) query_norm), N, H, D, 0, 0,
           0, 1e-6f, inv_sqrt_n, 0, nullptr, stream, rows, (uint64_t) T);

    // 6: the conv, added into hidden together with the gated values. Its weights are fp16 at c*4 + k.
    ple_op(9u, W(history), W(query_norm), (void*) strata_vk_compat::wrap((vk::DevicePtr) hidden), N, H, D, HISTORY,
           4, 1, 0.0f, inv_sqrt_n, 0, W(w.conv1d_f16), stream, rows, (uint64_t) T);

    // 7: advance the history window. It writes in place, so the launcher binds history to C as well.
    ple_op(10u, W(history), W(query_norm), (void*) strata_vk_compat::wrap((vk::DevicePtr) history), N, H, D, HISTORY,
           0, 0, 0.0f, inv_sqrt_n, 0, nullptr, stream, rows, (uint64_t) T);
}

}  // namespace strata::kernels
