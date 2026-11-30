// vulkan/src/ik2/host_queries.cpp — the ik2 launch-shape queries, host-side (Phase 7.4).
//
// Three of the roster's 101 traps are NOT kernels: they are pure arithmetic the engine asks
// BEFORE launching, to size splits and scratch (ik2_kernels.cu:5284/5996/6004). Their CUDA
// bodies read occupancy of kernel templates that have no device image here — so they get
// honest Vulkan arms, defined by hand and winning the link (the trap object sits at link tail;
// this file sits in strata_vk_ik2_stubs before it). The ported attention kernels must consume
// the SAME n_split the engine got from these queries (main_vk.cpp reads it once at load), so
// the values are a contract, not a guess: they change only together with their .comp twins.
#include "ik2_kernels.cuh"
#include "strata/vulkan_runtime.hpp"

#include <algorithm>

namespace ik2::k {

// ik2_kernels.cu's launch-shape constants, transcribed with their source lines (the .cu keeps
// the originals; these three queries are the only consumers outside a kernel body).
namespace {
constexpr int kFaNW = 4;    // :1008 warps a flash-attn block
constexpr int kFaBN = 64;   // :893  keys a flash tile
constexpr int kFaD  = 128;  // :893  head width
constexpr int kWaNW = 4;    // :1372 warps a decode-mma block (128 threads)
// The decode-mma kernel's blocks per CU on this backend. CUDA asks the driver; the honest
// answer here is the value the .comp port's layout gives: 128 threads, no shared beyond the
// 64 KB pieces the runtime sizes — 4 blocks an SM keeps the wave full on gfx1013's 24 CUs.
// (Tune with the kernel port; every consumer reads the split count from here at load only.)
constexpr int kDecodeMmaOcc = 4;
}  // namespace

bool g_grouped_tensor_products = false;   // ik2_kernels.cu's `grouped_tensor_products` global

// ik2_kernels.cu:5284, verbatim arithmetic (n_sm comes from the real device probe now).
int attn_flash_splits(int Tq, int H, int nk, int n_sm) {
    const int blocks = (Tq + 16 * kFaNW - 1) / (16 * kFaNW) * H;
    const int want = (6 * n_sm + blocks - 1) / blocks;   // (about three waves of two blocks an SM)
    const int most = std::max(1, (nk + 16 * kFaBN - 1) / (16 * kFaBN));   // (>= 1024 keys a split)
    return std::max(1, std::min({want, most, 16}));
}

// ik2_kernels.cu:5996 with the occupancy query replaced by the constant above (the kernel
// templates it measured do not exist on this backend; the formula shape is kept).
int attn_decode_mma_blocks(int Hkv) {
    const int n_sm = (int) strata::vk::device_info().multi_processor_count;   // BC-250: 24
    return std::max(1, n_sm * kDecodeMmaOcc / std::max(1, Hkv));
}

// ik2_kernels.cu:6004, verbatim.
size_t attn_decode_mma_scratch(int H, int n_split) { return (size_t) n_split * kWaNW * H * (kFaD + 2); }

// ik2_kernels.cu:5436, verbatim (kCandPer :5435 = 8192 values a histogram block, kCandBins :1891 = 1024).
size_t cand_scratch(int n) { return (size_t) ((n + 8191) / 8192) * 1024; }

// ik2_kernels.cu:5523 — the tensor-core expert path's eligibility predicate. False on this
// backend by law, not by omission: the mma lanes (grouped_expert_mma / experts_mma_*) are
// unported, and answering false sends the engine down the scalar row_dot group path this
// port already runs green (the native_q8_0_packed_eligible precedent, PORT-STATUS row 45:
// the plain lane answers, the tensor lane stays a named trap).
bool experts_mma_fits(int, int, int, int, int) { return false; }

// ik2_kernels.cu: the setter of the grouped-tensor-product gate. The flag's only consumers are
// the grouped mma launchers (CUDA tensor cores); on this backend those launches land on their
// named traps, so storing the flag verbatim is the complete honest arm — the engine's config
// bookkeeping stays intact and the demand order (which kernel the engine tries to launch) is
// unchanged by the arm.
void enable_grouped_tensor_products(bool enabled) { g_grouped_tensor_products = enabled; }
bool grouped_tensor_products_enabled() { return g_grouped_tensor_products; }

}  // namespace ik2::k
