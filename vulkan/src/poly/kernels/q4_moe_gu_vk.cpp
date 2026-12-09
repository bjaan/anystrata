// q4_moe_gu_vk.cpp - Vulkan launcher for Q4Lite MoE gate-up projection kernel
// Port of upstream CUDA k_gemv kernel from q4_moe.cu

#include "q4_moe_gu_vk.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"
#include "q4_moe_gu_simple.spv.h"
#include <cstring>

namespace strata::poly::kernels {

namespace {
// Load (once) and return the pipeline for the simplified moe_gu kernel
const vk::Kernel& pl_q4_moe_gu() {
    static const vk::Kernel k = vk::kernel_load("q4_moe_gu_simple", 
                                                q4_moe_gu_simple_spv,
                                                q4_moe_gu_simple_spv_len, 
                                                /*storage buffers*/ 5, 
                                                /*push bytes*/ sizeof(uint32_t) * 7,  
                                                /*workgroup*/ 128, 
                                                /*force 32-wide subgroups*/ false);
    return k;
}
}  // namespace

// Launch the moe_gu kernel (declaration in q4_moe_gu_vk.hpp)
void launch_q4_moe_gu(
    uint64_t sec4_offset,          // Arena offset for section 4 data
    uint64_t desc_offset,          // Arena offset for expert descriptions
    uint32_t layer_base,           // Base expert index for this layer
    uint64_t idx_offset,           // Arena offset for expert indices
    uint32_t top_k,                // Number of experts per token (8 for Qwen4)
    uint32_t rows,                 // Number of rows in weight matrix (2*I for gate-up)
    uint32_t K,                    // Input dimension (D for gate-up)
    uint32_t I,                    // FFN dimension (512 for Qwen4)
    uint64_t act_offset,           // Arena offset for activation input
    uint64_t out_offset,           // Arena offset for output
    uint32_t code,                 // Quantization code to use
    void* stream                   // Vulkan stream/command buffer
) {
    // Calculate grid dimensions
    // CUDA: dim3(blocks_x, P), 128 threads
    // blocks_x = (rows + 4*kRB - 1) / (4*kRB) where kRB=2
    uint32_t kRB = 2;  // Rows per warp in CUDA
    uint32_t blocks_x = (rows + 4 * kRB - 1) / (4 * kRB);
    
    // P = number of pairs = top_k (for single token) or N * top_k (for batch)
    // For now, assume single token: P = top_k
    uint32_t P = top_k;
    
    // Load kernel using the proper pipeline loader
    const vk::Kernel& k = pl_q4_moe_gu();
    
    // Prepare push constants
    struct PushConstants {
        uint32_t layer_base;
        uint32_t top_k;
        uint32_t rows;
        uint32_t K;
        uint32_t I;
        uint32_t code;
        uint32_t padding;
    } pc = {layer_base, top_k, rows, K, I, code, 0};
    
    // Prepare buffer bindings - use arena offsets directly
    const uint64_t bufs[5] = {
        sec4_offset,
        desc_offset,
        idx_offset,
        act_offset,
        out_offset
    };
    
    const uint64_t sizes[5] = {
        1024 * 1024,  // sec4 size (estimate)
        sizeof(ExpertDesc) * 256,  // desc array (256 experts for Qwen4)
        std::max((uint64_t)(sizeof(int) * P), (uint64_t)64),  // idx array (min 64 bytes for alignment)
        sizeof(float) * K,  // act array (single token for now)
        sizeof(float) * P * rows   // out array
    };
    
    // Launch kernel
    vk::kernel_launch_sized(
        k,
        blocks_x * P,  // Total workgroups (blocks_x * P)
        bufs,
        sizes,
        5,
        &pc
    );
}

}  // namespace strata::poly::kernels