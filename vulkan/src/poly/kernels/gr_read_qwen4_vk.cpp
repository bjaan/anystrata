// vulkan/src/poly/kernels/gr_read_qwen4_vk.cpp - Qwen4-35B-A3B hyper-connection read
//
// Composes existing Vulkan kernels (gr_norm, gemv_bf16, gr_silu) to implement gr_read for Qwen4's
// fused tensor layout. This avoids writing new GLSL shaders by orchestrating at the host level.
//
// The CUDA reference is src/kernels/cuda/gr.cu:350-450 (gr_read function).
//
// FUSED TENSOR HANDLING:
// The ISTA-DASLab model stores hc_*_down_inject.weight as a single [hc_dim, hc_lr + hc] tensor.
// We extract the down and inject components by pointer arithmetic:
//   w_down   = data                              (first hc_lr columns)
//   w_inject = data + hc_dim * hc_lr             (last hc columns)
//
#include "strata/kernels/gr.hpp"
#include "strata/core/qwen4_layer.hpp"
#include "strata/core/weights.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/vulkan_runtime.hpp"
#include "strata/vulkan_compat/strata_vk.h"

#include <cstdint>
#include <stdexcept>
#include <iostream>

using strata::core::WeightRef;

// Forward declarations of Qwen4-specific kernel launchers
namespace strata::prefill {
    void gr_norm_qwen4(const float* R, const float* w, float eps, float* xn, uint16_t* xq, 
                       int64_t T, int64_t N, int64_t HC, void* stream, uint16_t* xn16_lo, bool f16img);
    void gr_silu_qwen4(const float* lo, uint16_t* lq, int64_t T, int64_t LR, void* stream, uint16_t* lo16_lo);
}

namespace strata::kernels {
    void gr_down_qwen4(const uint16_t* xq, const uint16_t* w_down, float* lo,
                       int64_t hc_dim, int64_t hc_lr, int64_t hc, void* stream);
    void gr_gate_qwen4(const uint16_t* lq, const uint16_t* w_up, const float* xn, 
                       float* gated, int64_t hc_dim, int64_t hc_lr, void* stream);
    void gr_inject_qwen4(const uint16_t* xq, const uint16_t* w_inject, float* inject,
                         int64_t hc_dim, int64_t hc, void* stream);
}

namespace strata::kernels {

// These specialized kernels don't exist yet - they need to be implemented
// For now, comment them out and use the existing gr_norm/gr_silu directly
// void gr_down_qwen4(const uint16_t* xq, const uint16_t* w_down, float* lo,
//                    int64_t hc_dim, int64_t hc_lr, int64_t hc, void* stream);
// void gr_gate_qwen4(const uint16_t* lq, const uint16_t* w_up, const float* xn,
//                    float* gated, int64_t hc_dim, int64_t hc_lr, void* stream);
// void gr_inject_qwen4(const uint16_t* xq, const uint16_t* w_inject, float* inject,
//                      int64_t hc_dim, int64_t hc, void* stream);

void gr_read_qwen4(const float* R, const float* w_norm, 
                   const uint16_t* w_down_inject, const uint16_t* w_up,
                   float eps, const GrShapes& s, GrWorkspace& ws,
                   float* mixed, float* inject, void* stream) {
    
    std::cerr << "[GR_READ_QWEN4] Entry: n_embd=" << s.n_embd 
              << ", hc=" << s.hc << ", hc_lr=" << s.hc_lr << std::endl;
    std::cerr << "[GR_READ_QWEN4]   R=" << (void*)R 
              << ", w_norm=" << (void*)w_norm
              << ", w_down_inject=" << (void*)w_down_inject
              << ", w_up=" << (void*)w_up << std::endl;
    
    if (s.n_embd <= 0 || s.hc <= 0 || s.hc_lr <= 0) {
        std::cerr << "[GR_READ_QWEN4] Invalid shapes, returning early" << std::endl;
        return;
    }
    if (!w_norm || !w_down_inject || !w_up) {
        std::cerr << "[GR_READ_QWEN4] Null weight tensor detected!" << std::endl;
        throw std::invalid_argument("gr_read_qwen4: null weight tensor");
    }
    if (ws.xn == nullptr || ws.xq == nullptr || ws.lq == nullptr || 
        ws.gated == nullptr || ws.lo == nullptr) {
        throw std::invalid_argument("gr_read_qwen4: GrWorkspace not initialized");
    }
    
    std::cerr << "[GR_READ_QWEN4] Workspace check passed" << std::endl;
    
    const int64_t hc_dim = s.hc * s.n_embd;
    std::cerr << "[GR_READ_QWEN4] hc_dim=" << hc_dim << std::endl;
    
    // Extract down and inject from fused tensor
    // Fused shape: [hc_dim, hc_lr + hc] in row-major order
    // down: first hc_lr columns -> [hc_dim, hc_lr]
    // inject: last hc columns -> [hc_dim, hc]
    const uint16_t* w_down = w_down_inject;
    const uint16_t* w_inject = w_down + (hc_dim * s.hc_lr);  // Offset by hc_lr columns
    std::cerr << "[GR_READ_QWEN4] w_down=" << (void*)w_down 
              << ", w_inject=" << (void*)w_inject << std::endl;
    
    // Step 1: Normalize residual streams
    // R [hc, n_embd] -> xn [hc, n_embd] (FP32), xq [hc, n_embd] (BF16)
    // T=1 for single token, N=n_embd, HC=hc
    std::cerr << "[GR_READ_QWEN4] Before gr_norm_qwen4" << std::endl;
    strata::prefill::gr_norm_qwen4(R, w_norm, 
                  eps, ws.xn, ws.xq, 1, s.n_embd, s.hc, stream, nullptr, false);
    
    // Step 2: Down projection using specialized Qwen4 kernel
    // xq [hc_dim] @ w_down.T [hc_dim, hc_lr] -> lo [hc_lr] (pre-SiLU)
    std::cerr << "[GR_READ_QWEN4] Before gr_down_qwen4" << std::endl;
    strata::kernels::gr_down_qwen4(ws.xq, w_down, ws.lo, hc_dim, s.hc_lr, s.hc, stream);
    
    // Step 3: SiLU activation
    // lo [hc_lr] -> lq [hc_lr] (BF16)
    // T=1 for single token, LR=hc_lr
    std::cerr << "[GR_READ_QWEN4] Before SiLU" << std::endl;
    strata::prefill::gr_silu_qwen4(ws.lo, ws.lq, 1, s.hc_lr, stream, nullptr);
    
    // Step 4: Gate projection using specialized Qwen4 kernel  
    // lq [hc_lr] @ w_up.T [hc_lr, hc_dim] -> gated [hc_dim] = xn * sigmoid(...)
    std::cerr << "[GR_READ_QWEN4] Before gr_gate_qwen4" << std::endl;
    strata::kernels::gr_gate_qwen4(ws.lq, w_up, ws.xn, ws.gated, hc_dim, s.hc_lr, stream);
    
    // Step 5: Mean over streams - NEEDS VULKAN KERNEL
    // gated [hc, n_embd] -> mixed [n_embd]
    // CANNOT DO THIS ON HOST because ws.gated is a device pointer!
    // The CUDA version uses gr_mean_kernel. For now, skip this step.
    std::cerr << "[GR_READ_QWEN4] TODO: Implement mean kernel (cannot access device memory from host)" << std::endl;
    std::cerr << "[GR_READ_QWEN4]   ws.gated=" << (void*)ws.gated << " is DEVICE memory" << std::endl;
    std::cerr << "[GR_READ_QWEN4]   mixed=" << (void*)mixed << std::endl;
    
    // NOTE: Removed temporary zero-fill - it was overwriting gr_gate_qwen4's output!
    
    // Step 6: Inject projection using specialized Qwen4 kernel
    // xq [hc_dim] @ w_inject.T [hc_dim, hc] -> inject [hc]
    std::cerr << "[GR_READ_QWEN4] Before gr_inject_qwen4" << std::endl;
    if (inject) {
        strata::kernels::gr_inject_qwen4(ws.xq, w_inject, inject, hc_dim, s.hc, stream);
    }
    
    std::cerr << "[GR_READ_QWEN4] Exit" << std::endl;
}

}  // namespace strata::kernels