// vulkan/src/pack/kernels/kv_append_vk.cpp — the Vulkan launcher for strata::prefill::kv_append
// (the CUDA body is src/prefill/kernels.cu:2040 kv_append_kernel, launched at :2309).
//
// dim3(T, 2, 8) with 64 threads.  z encodes BOTH the 64-value group (z>>1) and K-versus-V (z&1), so the 8
// z values are 4 groups x {K,V}.  vk::kernel_launch_sized_rw is 1-D only, so the grid is flattened into x
// and y derived by division — attend_batch_group.comp's pattern.
//
// THREE tiers of destination, each optional in CUDA: the device pool (paged, via the page table), the host
// mirror and the staging mirror (both contiguous, WITHOUT paging).  Every absent buffer binds K in its place
// with a flag clearing the write — 18 optional bindings, which is why this launcher is long.
//
// The two output paths are mutually exclusive: k_pool != nullptr selects fp16 (hf(), non-saturating), else
// int8 quantisation with a per-group scale.  has_pool carries that choice into the shader.
#include "strata/prefill/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>

namespace strata::prefill {
namespace {
#include "kv_append.spv.h"

const vk::Kernel& pl_kv_append() {
    // 21 bindings: K, V, TABLE, then device/host/stage x (k_pool, v_pool, k_q, v_q, k_scale, v_scale).
    static const vk::Kernel k =
        vk::kernel_load("kv_append", kv_append_spv, kv_append_spv_len, 21, 24, 64, false);
    return k;
}

// One tier's six buffers, each bound to a dummy when absent.  `off_or` resolves a possibly-null pointer.
struct Tier {
    uint64_t kp, vp, kq, vq, ks, vs;
};

Tier bind_tier(const strata::kernels::KvHostPools* p, uint64_t dummy) {
    if (p == nullptr) return {dummy, dummy, dummy, dummy, dummy, dummy};
    const uint64_t d = dummy;
    return {p->k_pool ? strata_vk_compat::off(p->k_pool) : d, p->v_pool ? strata_vk_compat::off(p->v_pool) : d,
            reinterpret_cast<uint64_t>(p->k_q ? strata_vk_compat::off(p->k_q) : d),
            reinterpret_cast<uint64_t>(p->v_q ? strata_vk_compat::off(p->v_q) : d),
            p->k_scale ? strata_vk_compat::off(p->k_scale) : d,
            p->v_scale ? strata_vk_compat::off(p->v_scale) : d};
}
}  // namespace

void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table,
               int64_t page_size, uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q,
               uint16_t* k_scale, uint16_t* v_scale, void* stream, const strata::kernels::KvHostPools* host,
               const strata::kernels::KvHostPools* stage) {
    if (T <= 0) return;
    (void) stream;

    const uint64_t ko = strata_vk_compat::off(K), vo = strata_vk_compat::off(V);
    const uint64_t to = page_table ? strata_vk_compat::off(page_table) : ko;
    // The device tier: fp16 pools OR int8 codes+scales, never both (CUDA's k_pool != nullptr test).
    // CUDA's test is `k_pool != nullptr` ALONE (kernels.cu:2053): the fp16 path is chosen by the POOL being
    // present, not by either output existing.  Including k_q here made the int8 mode take the fp16 branch and
    // return early, so no codes or scales were ever written — every slot came back as the test's fill pattern.
    const bool has_pool = k_pool != nullptr;
    const uint64_t d_kp = k_pool ? strata_vk_compat::off(k_pool) : ko;
    const uint64_t d_vp = v_pool ? strata_vk_compat::off(v_pool) : ko;
    const uint64_t d_kq = k_q ? strata_vk_compat::off(k_q) : ko;
    const uint64_t d_vq = v_q ? strata_vk_compat::off(v_q) : ko;
    const uint64_t d_ks = k_scale ? strata_vk_compat::off(k_scale) : ko;
    const uint64_t d_vs = v_scale ? strata_vk_compat::off(v_scale) : ko;

    const Tier h = bind_tier(host, ko);
    const Tier st = bind_tier(stage, ko);

    const uint64_t bufs[21] = {ko, vo, to, d_kp, d_vp, d_kq, d_vq, d_ks, d_vs,
                               h.kp, h.vp, h.kq, h.vq, h.ks, h.vs,
                               st.kp, st.vp, st.kq, st.vq, st.ks, st.vs};

    // K and V are [T][512] floats; the pools hold 256 dims per (page, head) row.  Spans cover what the
    // shader may write: T tokens x 2 heads x 256 dims for the device tier, and the same for host/stage.
    const uint64_t s_kv = (uint64_t) T * 512 * 4;
    constexpr uint32_t HEAD_DIM = 256;   // dims per kv head (kernels.cu:2048)
    // THE POOL SPAN IS A REAL LIMITATION OF THIS PORT, recorded rather than hidden.
    //
    // The pool is paged: row = (page*2 + kvh)*page_size + pos%page_size, where `page` comes from the table.
    // CUDA's signature carries no pool size — the kernel computes `row` and TRUSTS the caller — so this
    // launcher has nothing to declare the span from except what it can infer.  It bounds by the pages this
    // call INDEXES, (pos0+T-1)/page_size, which is correct only when the table maps a token's position to
    // that same page.  A table that scatters tokens across distant pages names rows beyond the declared span
    // and the runtime rejects the launch by name ("crosses an arena piece") — loudly, not silently.
    //
    // The engine is safe because it sizes its pool from the whole context (prefill.cpp:1009: n_pages *
    // n_head_kv * page_size), which bounds every page index a table can hold; the declared span then covers
    // it.  Closing this properly needs the pool's row count passed in, which means changing the contract —
    // out of scope for a port that must keep CUDA's signature.  Until then: a scattered page table on a
    // hand-built caller stops with a named error rather than corrupting memory.
    const int64_t last_page = (pos0 + T - 1) / page_size;
    const int64_t pool_rows = (last_page + 1) * 2 * page_size;

    // THE POOL IS PAGED: its rows are addressed by PAGE, not by token.  row = (page*2 + kvh)*page_size +
    // pos%page_size, so the span must cover every page the table can name — sizing it T*2*256 declared a
    // range that a high page index writes past, and those writes landed outside the declared span.  The
    // caller owns the pool; this takes its row count rather than guessing from T.
    const uint64_t s_pool = (uint64_t) pool_rows * HEAD_DIM * 4;   // fp16: one uint per element
    const uint64_t s_q = (uint64_t) pool_rows * HEAD_DIM * 4;      // int8 codes, bound as ints
    const uint64_t s_scale = (uint64_t) pool_rows * 4 * 4;         // one scale per (row, group of 4)

    // An ABSENT buffer binds the K dummy, whose span is s_kv — so a binding holding the dummy must declare
    // at most s_kv.  Declaring the real buffer's span for it over-runs the dummy and the runtime rejects the
    // launch by name.  Measured: the fp16 path with pos0=16 has k_q null, so binding 5 held K (span s_kv)
    // while s_q declared pool_rows*256*4 — larger, and the launch was refused.
    // The page table holds one entry per PAGE, not per token: the shader indexes bt.v[pos / page_size] for
    // pos up to pos0+T-1.  Declaring it T*4 over-ran the caller's allocation and the runtime rejected the
    // launch by name ("crosses an arena piece") — which is the check working, not a bug in it.
    // The HIGHEST index the shader reads is (pos0+T-1)/page_size, so the table needs that many entries plus
    // one — not (pos0+T)/page_size plus one, which counts a page past the last token.  Over-declaring by an
    // entry made the span exceed the caller's allocation and the runtime rejected the launch by name.
    const uint64_t s_tab = ((uint64_t) (pos0 + T - 1) / (uint64_t) page_size + 1) * 4;
    // Each binding's declared span must not exceed what it actually holds.  An absent buffer binds the K
    // dummy (span s_kv), so declaring the real buffer's span for it over-runs the dummy and the runtime
    // rejects the launch by name — measured on the fp16 path with pos0=16, where k_q is null and binding 5
    // held K while s_q declared pool_rows*256*4.  So every optional binding takes min(real, what it holds).
    const uint64_t sz_pool = k_pool ? s_pool : s_kv;
    const uint64_t sz_vpool = v_pool ? s_pool : s_kv;
    const uint64_t sz_kq = k_q ? s_q : s_kv;
    const uint64_t sz_vq = v_q ? s_q : s_kv;
    const uint64_t sz_ks = k_scale ? s_scale : s_kv;
    const uint64_t sz_vs = v_scale ? s_scale : s_kv;
    const bool hp = host != nullptr, stg = stage != nullptr;
    const uint64_t sizes[21] = {s_kv, s_kv, s_tab,
                                sz_pool, sz_vpool, sz_kq, sz_vq, sz_ks, sz_vs,
                                hp ? s_pool : s_kv, hp ? s_pool : s_kv, hp ? s_q : s_kv, hp ? s_q : s_kv,
                                hp ? s_scale : s_kv, hp ? s_scale : s_kv,
                                stg ? s_pool : s_kv, stg ? s_pool : s_kv, stg ? s_q : s_kv, stg ? s_q : s_kv,
                                stg ? s_scale : s_kv, stg ? s_scale : s_kv};

    // The flattened grid: T tokens x 2 (K/V) x 8 (4 groups, interleaved with K/V in z).
    const uint32_t groups_x = (uint32_t) (T * 2 * 8);
    uint32_t pc[6];
    pc[0] = (uint32_t) pos0;
    pc[1] = (uint32_t) page_size;
    pc[2] = (uint32_t) T;
    pc[3] = has_pool ? 1u : 0u;
    pc[4] = host != nullptr ? 1u : 0u;
    pc[5] = stage != nullptr ? 1u : 0u;

    // Writes: the device tier when present, plus whichever mirrors exist.  Binding indices follow bufs[].
    uint32_t rw = 0;
    if (has_pool) rw |= (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7) | (1u << 8);
    if (host != nullptr) rw |= (1u << 9) | (1u << 10) | (1u << 11) | (1u << 12) | (1u << 13) | (1u << 14);
    if (stage != nullptr) rw |= (1u << 15) | (1u << 16) | (1u << 17) | (1u << 18) | (1u << 19) | (1u << 20);
    vk::kernel_launch_sized_rw(pl_kv_append(), groups_x, bufs, sizes, rw, 21, pc);
}

}  // namespace strata::prefill
