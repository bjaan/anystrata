// vulkan/src/poly/kernels/copy2_vk.cpp - the Vulkan launcher for strata::poly::copy2
// (include/strata/poly/kernels.hpp:143; the CUDA body is src/poly/kernels.cu:859 copy2_kernel +
// the wrapper at :2395).
//
// copy2 moves two vectors of 4-byte words in one launch, thread i < n0 copies pair 0, the next n1
// copy pair 1. The CUDA kernel reads both pinned host and device pointers through unified
// addressing; a Vulkan kernel sees only arena buffers, so the launcher classifies each pointer
// (arena device pointer = offset + kPtrBias under the arena's cursor; everything else is host RAM
// from cudaHostAlloc/cudaMallocHost or ordinary malloc) and dispatches per pair:
//   * all four pointers arena-side: ONE copy2.comp launch reproducing the kernel's two-range mapping;
//   * any host-side pointer: the staged copies (copy_h2d/copy_d2h walk piece boundaries themselves);
//   * both host: plain memcpy.
// Semantics identical to CUDA's (word copies, n0/n1 in 4-byte words; a null pair carries n=0).
#include "strata/poly/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <vector>
#include <cstring>
#include <stdexcept>

namespace strata::poly {
namespace {
#include "copy2.spv.h"     // copy2_spv[] / copy2_spv_len, embedded by tools/embed_spv.py

bool is_device(const void* p) {
    const uint64_t o = strata_vk_compat::off(p);
    const uint64_t used = strata::vk::Arena::instance().used();
    const bool result = o < used;
    
    // Debug logging for first few calls
    static int debug_count = 0;
    if (debug_count < 10) {
        std::cerr << "[IS_DEVICE DEBUG] p=" << p 
                  << ", offset=" << o 
                  << ", arena_used=" << used 
                  << ", result=" << result << std::endl;
        debug_count++;
    }
    
    return result;   // an arena offset (bias already stripped)
}
}  // namespace

void copy2(const void* x0, void* y0, int n0, const void* x1, void* y1, int n1, void* stream) {
    std::cerr << "[COPY2 DEBUG] Entry: n0=" << n0 << ", n1=" << n1 << std::endl;
    std::cerr << "[COPY2 DEBUG]   x0=" << x0 << ", y0=" << y0 
              << ", x1=" << x1 << ", y1=" << y1 << std::endl;
    
    if (n0 < 0 || n1 < 0) throw std::runtime_error("copy2: negative element count");
    const bool live0 = n0 > 0, live1 = n1 > 0;
    if (!live0 && !live1) return;

    const bool dev0 = live0 && is_device(x0) && is_device(y0);
    const bool dev1 = live1 && is_device(x1) && is_device(y1);
    
    std::cerr << "[COPY2 DEBUG]   dev0=" << dev0 << ", dev1=" << dev1 
              << ", live0=" << live0 << ", live1=" << live1 << std::endl;

    if ((dev0 || !live0) && (dev1 || !live1)) {
        // every live pair is arena-side: one dispatch, the CUDA kernel's exact two-range mapping.
        static const vk::Kernel k = vk::kernel_load(
            "copy2", copy2_spv, copy2_spv_len, /*storage buffers*/ 4, /*push bytes*/ 8,
            /*workgroup*/ 256, /*force 32-wide subgroups*/ false);
        // bindings: [x0,y0,x1,y1]; a dead pair aliases the live one (its branch never runs).
        const uint64_t a0 = live0 ? strata_vk_compat::off(x0) : strata_vk_compat::off(x1);
        const uint64_t b0 = live0 ? strata_vk_compat::off(y0) : strata_vk_compat::off(y1);
        const uint64_t a1 = live1 ? strata_vk_compat::off(x1) : a0;
        const uint64_t b1 = live1 ? strata_vk_compat::off(y1) : b0;
        const uint64_t bufs[4]  = {a0, b0, a1, b1};
        const uint64_t sizes[4] = {live0 ? (uint64_t)n0 * 4 : 4, live0 ? (uint64_t)n0 * 4 : 4,
                                   live1 ? (uint64_t)n1 * 4 : 4, live1 ? (uint64_t)n1 * 4 : 4};
        const uint32_t pc[2] = {(uint32_t)(live0 ? n0 : 0), (uint32_t)(live1 ? n1 : 0)};
        vk::kernel_launch_sized(k, (n0 + n1 + 255) / 256, bufs, sizes, 4, pc);
        return;
    }

    // any pair mixing host memory: staged per-pair copies (correct through the piece chain).
    std::cerr << "[COPY2 DEBUG] Taking staged copy path" << std::endl;
    auto pair = [&](const void* x, void* y, int n) {
        if (n <= 0) return;
        const size_t bytes = (size_t)n * 4;
        const bool dx = is_device(x), dy = is_device(y);
        
        std::cerr << "[COPY2 PAIR DEBUG] x=" << x << ", y=" << y 
                  << ", n=" << n << ", bytes=" << bytes
                  << ", dx=" << dx << ", dy=" << dy << std::endl;
        
        if (dx && dy) {    // D2D through a host scratch (y is a device pointer: never a memcpy target)
            std::cerr << "[COPY2 PAIR DEBUG]   D2D path" << std::endl;
            std::vector<uint8_t> scratch(bytes);
            vk::copy_d2h(scratch.data(), (void*)(uintptr_t)strata_vk_compat::off(x), bytes, stream);
            vk::copy_h2d((void*)(uintptr_t)strata_vk_compat::off(y), scratch.data(), bytes, stream);
        }
        else if (dx) {
            const uint64_t src_offset = strata_vk_compat::off(x);
            std::cerr << "[COPY2 PAIR DEBUG]   D2H path" << std::endl;
            std::cerr << "[COPY2 PAIR DEBUG]     x=" << x 
                      << " -> offset=" << src_offset 
                      << ", y=" << y 
                      << ", bytes=" << bytes << std::endl;
            
            // Validate the offset before using it
            // Allow up to 16 GB for large VRAM allocations (BC-250 has ~10 GB device local)
            if (src_offset > 0x400000000ULL) {  // 16 GB sanity check
                std::cerr << "[COPY2 ERROR] Invalid device offset: " << src_offset << std::endl;
                throw std::runtime_error("copy2: invalid device offset");
            }
            
            // Convert offset back to proper device pointer using wrap()
            void* src_ptr = strata_vk_compat::wrap(src_offset);
            std::cerr << "[COPY2 PAIR DEBUG]     wrapped src_ptr=" << src_ptr << std::endl;
            
            vk::copy_d2h(y, src_ptr, bytes, stream);
        }
        else if (dy) {
            std::cerr << "[COPY2 PAIR DEBUG]   H2D path" << std::endl;
            vk::copy_h2d((void*)(uintptr_t)strata_vk_compat::off(y), x, bytes, stream);
        }
        else {
            std::cerr << "[COPY2 PAIR DEBUG]   memcpy path" << std::endl;
            std::memcpy(y, x, bytes);
        }
    };
    pair(x0, y0, n0);
    pair(x1, y1, n1);
    std::cerr << "[COPY2 DEBUG] Staged copies complete" << std::endl;
}

}  // namespace strata::poly
