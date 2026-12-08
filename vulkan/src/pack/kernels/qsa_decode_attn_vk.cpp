// vulkan/src/pack/kernels/qsa_decode_attn_vk.cpp — the Vulkan launcher for strata::kernels::qsa_decode_attn_batch
// (the CUDA bodies are src/kernels/cuda/qsa_decode_attn.cu's attn_chunk_body at :124 and attn_merge_kernel at
// :698, launched by launch_chunks_batch at :935 and launch_merge_batch at :1029).
//
// KV MODE 0 ONLY — fp16 pools.  kv_q4 and kv_int8 both default to FALSE (layer.hpp:213, :219), so this is the
// engine's DEFAULT configuration; the other three modes refuse by name rather than decoding wrong.
//
// TWO LAUNCHES: the chunk kernel writes per-chunk partials into scratch, then the merge combines them.  The grid
// is dim3(n_chunks, n_head_kv, n_q) for the chunk pass and dim3(n_head, n_q) for the merge — both flattened into
// x with the shader deriving the rest, per the grid-flattening rule this port learned twice the hard way.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>

// Declared here as the other trap objects do (q36_run_trap.cpp:13): there is no header for it.
namespace strata::vk_engine { void missing(const char* name); }

namespace strata::kernels {
namespace {
#include "qsa_decode_attn.spv.h"

const vk::Kernel& pl_qsa_decode_attn() {
    // Twelve fields: eleven uints/int (44 bytes) plus the float at offset 44 — 48 bytes total.
    static const vk::Kernel k =
        vk::kernel_load("qsa_decode_attn", qsa_decode_attn_spv, qsa_decode_attn_spv_len, 8, 48, 256, false);
    return k;
}
}  // namespace

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    (void) stream;
    if (n_q <= 0) return;

    // CUDA's own validation (:1044), reproduced.
    if (s.head_dim != 256 || s.n_head != 12 * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || n_q > 65535) {
        // Name WHICH condition failed: a bare "unsupported geometry" sends the reader to re-derive all seven.
        std::fprintf(stderr,
                     "qsa_decode_attn_batch: head_dim %lld (want 256), n_head %lld vs 12*n_head_kv %lld, cap %lld, "
                     "scratch %p ids %p steps %p page_table %p, n_q %lld\n",
                     (long long) s.head_dim, (long long) s.n_head, (long long) (12 * s.n_head_kv), (long long) cap,
                     (const void*) scratch, (const void*) ids, (const void*) steps,
                     (const void*) pools.page_table, (long long) n_q);
        strata::vk_engine::missing("strata::kernels::qsa_decode_attn_batch (geometry or buffers)");
        return;
    }
    // MODE 0 ONLY.  The other three KV formats need their own decode paths, which are not ported.
    if (pools.k_q4 != nullptr || pools.k_q != nullptr || pools.v_q4 != nullptr) {
        strata::vk_engine::missing("strata::kernels::qsa_decode_attn_batch (only fp16 KV mode 0 is ported)");
        return;
    }

    const uint32_t hd = (uint32_t) s.head_dim, g = (uint32_t) (s.n_head / s.n_head_kv);
    constexpr uint32_t CHUNK = 64;   // qsa_decode_attn.cu:25
    const uint32_t n_chunks = (uint32_t) ((cap + CHUNK - 1) / CHUNK);

    const uint64_t qo = strata_vk_compat::off(q), ko = strata_vk_compat::off(pools.k_pool);
    const uint64_t vo = strata_vk_compat::off(pools.v_pool), pto = strata_vk_compat::off(pools.page_table);
    const uint64_t io = strata_vk_compat::off(ids), so = strata_vk_compat::off(steps);
    const uint64_t sco = strata_vk_compat::off(scratch), ao = strata_vk_compat::off(attn);
    const uint64_t bufs[8] = {qo, ko, vo, pto, io, so, sco, ao};

    // The scratch layout (launch_chunks_batch :941-944): part_acc | part_m | part_l, one stride per query.
    const uint64_t stride_f = qsa_decode_attn_scratch_floats(cap, s);
    const uint64_t sizes[8] = {(uint64_t) n_q * s.n_head * hd * 4,
                               // The pools are bound as UINT buffers — one uint per element, the half in its low
                               // 16 bits — so the span is *4 bytes.  Sizing it *2 declared half the range.
                               (uint64_t) cap * s.n_head_kv * hd * 4,
                               (uint64_t) cap * s.n_head_kv * hd * 4,
                               (uint64_t) (cap / s.page_size + 1) * 4,
                               (uint64_t) n_q * cap * 4,
                               (uint64_t) n_q * 4 * 4,                  // kStepCount = 4 ints
                               (uint64_t) n_q * stride_f * 4,
                               (uint64_t) n_q * s.n_head * hd * 4};

    const float scale = 1.0f / std::sqrt((float) hd);
    // Fill a caller-supplied array rather than returning one: `uint32_t pc[13]` returned by value decays to a
    // pointer to a LOCAL, which is undefined behaviour — the optimiser turned it into a read from address 0.
    auto fill_pc = [&](uint32_t mode, uint32_t* pc) {
        pc[0] = mode;
        pc[1] = g;
        pc[2] = hd;
        pc[3] = CHUNK;
        pc[4] = n_chunks;
        pc[5] = (uint32_t) cap;
        pc[6] = (uint32_t) s.page_size;
        pc[7] = (uint32_t) s.n_head_kv;
        pc[8] = (uint32_t) s.n_head;
        pc[9] = (uint32_t) n_q;
        pc[10] = (int32_t) stride_f;
        // scale is field 11: the block has TWELVE fields, so pc[12] does not exist.  Writing it left `scale` at
        // zero and every score multiplied by 0 — which is why all 6144 outputs differed on the one-cell probe.
        std::memcpy(&pc[11], &scale, 4);
    };

    // --- the chunk pass: dim3(n_chunks, n_head_kv, n_q), flattened.
    {
        const uint32_t groups = n_chunks * s.n_head_kv * (uint32_t) n_q;
        uint32_t pc[12] = {};
        fill_pc(0u, pc);
        vk::kernel_launch_sized_rw(pl_qsa_decode_attn(), groups, bufs, sizes, 1u << 6, 8, pc);
    }
    // --- the merge: dim3(n_head, n_q), flattened.
    {
        const uint32_t groups = s.n_head * (uint32_t) n_q;
        uint32_t pc[12] = {};
        fill_pc(1u, pc);
        vk::kernel_launch_sized_rw(pl_qsa_decode_attn(), groups, bufs, sizes, 1u << 7, 8, pc);
    }
}

}  // namespace strata::kernels
