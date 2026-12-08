// vulkan/src/pack/ple_block_vk.cpp — the Vulkan launcher for strata::kernels::ple_block (src/kernels/cuda/ple.cu:228).
//
// The NON-native PLE branch: prefill.cpp:2926 calls it per token when --native is absent. Its nine launches all use
// ple_ops.comp's modes 0-6, which are already ported and tested — so this is the sequence, not new kernels.
//
//   d_key    = grouped_norm(ple_key @ emb)     via s2_gemv_q8 (the quantized key) or bf16_gemv
//   gnorm(d_key), gnorm(hidden)                modes 0
//   to_bf16(emb), bf16_gemv(emb, value)        modes 1, 2
//   gate(d_key, d_query)                       mode 3
//   bcast(d_value, d_gate)                     mode 4
//   gnorm(d_gated)                             mode 0
//   conv(hist_rows, d_norm)                    mode 5
//   add3(hidden, d_gated, d_conv)              mode 6
//
// The scratch layout follows ple.cu:298-304: d_key, d_query, d_norm, then gated, conv, value, gate.
#include "strata/kernels/ple.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#include "strata/kernels/quantize_act.hpp"   // quantize_q8_0
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace strata::kernels {
// ple_ops.comp's launcher. Declared at strata::kernels scope: inside an anonymous namespace it looks for a different
// mangled symbol and the link fails (the mistake native_ple_postops_vk.cpp made).
void ple_op(uint32_t mode, const void* a, const void* b, void* c, uint64_t n_embd, uint64_t hc, uint64_t hc_dim,
            uint64_t nhist, uint64_t kern, uint64_t dil, float eps, float inv_sqrt_n, uint64_t n_out,
            const void* d3, void* stream, uint64_t n_rows_in = 0, uint64_t t_count_in = 0);

namespace {

// ple.cu:36 and ngram.hpp. Qwen4-35B-A3B's n_embd is 2048; CUDA hardcodes Flash-Next's 2560.
constexpr uint64_t N = 2048, HC = 4, HC_DIM = N * HC, NG_HIST = 9, PLE_CONV_KERNEL = 4;
}  // namespace

void ple_block(const float* emb, const float* hidden, const float* hist_rows, const PleWeights& w, PleOut& out,
               void* scratch, void* stream) {
    if (emb == nullptr || hidden == nullptr || hist_rows == nullptr || out.result == nullptr) return;

    // The caller owns the scratch. ple.cu carves it as: five hc_dim-sized float arrays, then n_embd floats, then
    // hc floats — plus the Q8_0 activation blocks and the bf16 embedding.
    uint8_t* base = (uint8_t*) scratch;
    const size_t float_bytes = (size_t) (5 * HC_DIM + N + HC) * sizeof(float);
    float* d_scratch = (float*) base;
    // The Q8_0 activation blocks: 34 bytes per 32-element block.
    const int64_t q8_blocks = N / 32;
    uint8_t* d_act = base + ((float_bytes + 15) & ~(size_t) 15);
    // The bf16 embedding: one uint16 per element.
    uint16_t* d_emb16 = (uint16_t*) (d_act + ((q8_blocks * 34 + 15) & ~(size_t) 15));

    float* d_key = d_scratch;
    float* d_query = d_key + HC_DIM;
    float* d_norm = d_query + HC_DIM;
    float* d_gated = d_norm + HC_DIM;
    float* d_conv = d_gated + HC_DIM;
    float* d_value = d_conv + HC_DIM;
    float* d_gate = d_value + N;

    auto W = [](const void* p) { return (const void*) strata_vk_compat::wrap((vk::DevicePtr) p); };
    // ple_op's output parameter is void*, so the output arguments need this rather than W.
    auto WO = [](void* p) { return (void*) strata_vk_compat::wrap((vk::DevicePtr) p); };
    const float inv_sqrt_n = 1.0f / std::sqrt((float) N);

    // ---- key = grouped_norm(ple_key @ emb). The quantized path is Qwen4's: its GGUF ships IQ quants.
    if (w.key_codes != nullptr && w.key_scales != nullptr) {
        quantize_q8_0(emb, d_act, N, stream);
        s2_gemv_q8(d_act, w.key_codes, w.key_scales, d_key, N, HC_DIM, 8, stream);
    } else if (w.key_bf16 != nullptr) {
        // The bf16 key projection: widen emb to bf16 (mode 1), then the GEMV (mode 2).
        ple_op(1u, W(emb), W(d_emb16), (void*) strata_vk_compat::wrap((vk::DevicePtr) d_emb16), N, HC, HC_DIM, 0, 0, 0,
               0.0f, inv_sqrt_n, N, nullptr, stream);
        ple_op(2u, W(d_emb16), W(w.key_bf16), (void*) strata_vk_compat::wrap((vk::DevicePtr) 0), N, HC, HC_DIM, 0, 0, 0, 0.0f, inv_sqrt_n, HC_DIM, nullptr,
               stream, 0, 0);
    }

    // ---- the two norms: the key in place, the hidden state into d_query.
    ple_op(0u, W(d_key), W(w.norm_key), (void*) strata_vk_compat::wrap((vk::DevicePtr) 0), N, HC, HC_DIM, 0, 0, 0, 1e-6f, inv_sqrt_n, 0, nullptr, stream);
    ple_op(0u, W(hidden), W(w.norm_query), (void*) strata_vk_compat::wrap((vk::DevicePtr) 0), N, HC, HC_DIM, 0, 0, 0, 1e-6f, inv_sqrt_n, 0, nullptr, stream);

    // ---- value = emb @ value_bf16: widen emb to bf16 (mode 1), then the GEMV (mode 2).
    ple_op(1u, W(emb), W(d_emb16), (void*) strata_vk_compat::wrap((vk::DevicePtr) 0), N, HC, HC_DIM, 0, 0, 0, 0.0f, inv_sqrt_n, N, nullptr, stream);
    ple_op(2u, W(d_emb16), W(w.value_bf16), (void*) strata_vk_compat::wrap((vk::DevicePtr) 0), N, HC, HC_DIM, 0, 0, 0, 0.0f, inv_sqrt_n, N, nullptr, stream,
           0, 0);

    // ---- gate, then broadcast the value across the streams scaled by it.
    ple_op(3u, W(d_key), W(d_query), (void*) strata_vk_compat::wrap((vk::DevicePtr) 0), N, HC, HC_DIM, 0, 0, 0, 0.0f, inv_sqrt_n, 0, nullptr, stream);
    ple_op(4u, W(d_value), W(d_gate), (void*) strata_vk_compat::wrap((vk::DevicePtr) 0), N, HC, HC_DIM, 0, 0, 0, 0.0f, inv_sqrt_n, 0, nullptr, stream);

    // ---- the conv's input norm, then the conv and the residual add.
    ple_op(0u, W(d_gated), W(w.norm_conv), (void*) strata_vk_compat::wrap((vk::DevicePtr) 0), N, HC, HC_DIM, 0, 0, 0, 1e-6f, inv_sqrt_n, 0, nullptr, stream);
    ple_op(5u, W(hist_rows), W(d_norm), (void*) strata_vk_compat::wrap((vk::DevicePtr) 0), N, HC, HC_DIM, NG_HIST, PLE_CONV_KERNEL, 3, 0.0f, inv_sqrt_n, 0,
           W(w.conv1d_f16), stream);
    ple_op(6u, W(hidden), W(d_gated), (void*) strata_vk_compat::wrap((vk::DevicePtr) 0), N, HC, HC_DIM, 0, 0, 0, 0.0f, inv_sqrt_n, 0, W(d_conv), stream);
}

}  // namespace strata::kernels
