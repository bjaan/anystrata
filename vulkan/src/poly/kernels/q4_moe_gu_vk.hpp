// q4_moe_gu_vk.hpp - Header for Q4Lite MoE gate-up projection kernel launcher

#pragma once

#include <cstdint>

namespace strata::poly::kernels {

// ExpertDesc structure matching the CUDA version
struct ExpertDesc {
    uint64_t off;        // Offset relative to sec4
    uint8_t gu_code;     // Gate-up quantization code (1-8)
    uint8_t dn_code;     // Down quantization code (1-8)
    uint64_t dn_off;     // Down projection offset
    uint32_t body_bytes; // Total expert size
};

// Launch the moe_gu kernel
// Note: Buffer parameters are arena offsets (uint64_t), not host pointers
void launch_q4_moe_gu(
    uint64_t sec4_offset,          // Arena offset for section 4 data (expert weights)
    uint64_t desc_offset,          // Arena offset for expert descriptions array
    uint32_t layer_base,           // Base expert index for this layer
    uint64_t idx_offset,           // Arena offset for expert indices
    uint32_t top_k,                // Number of experts per token (8 for Qwen4)
    uint32_t rows,                 // Number of rows in weight matrix (2*I for gate-up)
    uint32_t K,                    // Input dimension (D for gate-up)
    uint32_t I,                    // FFN dimension (512 for Qwen4)
    uint64_t act_offset,           // Arena offset for activation input [N, K]
    uint64_t out_offset,           // Arena offset for output [P, rows] where P = N * top_k
    uint32_t code,                 // Quantization code to use
    void* stream                   // Vulkan stream/command buffer
);

}  // namespace strata::poly::kernels