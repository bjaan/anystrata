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

#include <vector>
#include <cuda_runtime.h>

#include <cmath>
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
    
    static int call_count = 0;
    call_count++;
    std::cerr << "[GR_READ_QWEN4] Entry #" << call_count << ": n_embd=" << s.n_embd 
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
    // Debug: Check R (residual) and w_norm before normalization
    std::cerr << "[GR_READ_QWEN4] Before Step 1: checking inputs..." << std::endl;
    {
        std::vector<float> r_host(s.hc * s.n_embd);
        cudaMemcpy(r_host.data(), R, s.hc * s.n_embd * sizeof(float), cudaMemcpyDeviceToHost);
        std::cerr << "[GR_READ_QWEN4]   R first 5: ";
        for (int i = 0; i < 5 && i < s.hc * s.n_embd; ++i) std::cerr << r_host[i] << " ";
        std::cerr << std::endl;
        
        std::vector<float> wnorm_host(s.hc * s.n_embd);
        cudaMemcpy(wnorm_host.data(), w_norm, s.hc * s.n_embd * sizeof(float), cudaMemcpyDeviceToHost);
        std::cerr << "[GR_READ_QWEN4]   w_norm first 5: ";
        for (int i = 0; i < 5 && i < s.hc * s.n_embd; ++i) std::cerr << wnorm_host[i] << " ";
        std::cerr << std::endl;
    }
    
    std::cerr << "[GR_READ_QWEN4] Before gr_norm_qwen4" << std::endl;
    strata::prefill::gr_norm_qwen4(R, w_norm, 
                  eps, ws.xn, ws.xq, 1, s.n_embd, s.hc, stream, nullptr, false);
    
    // Debug: Check xn and xq after Step 1
    std::cerr << "[GR_READ_QWEN4] After Step 1 (normalize): checking workspace..." << std::endl;
    {
        std::vector<float> xn_host(s.hc * s.n_embd);
        cudaMemcpy(xn_host.data(), ws.xn, s.hc * s.n_embd * sizeof(float), cudaMemcpyDeviceToHost);
        std::cerr << "[GR_READ_QWEN4]   xn first 5: ";
        for (int i = 0; i < 5 && i < s.hc * s.n_embd; ++i) std::cerr << xn_host[i] << " ";
        std::cerr << std::endl;
    }
    
    // Debug: Check xq before Step 2
    std::cerr << "[GR_READ_QWEN4] Before Step 2: checking xq..." << std::endl;
    {
        std::vector<uint16_t> xq_host(s.hc * s.n_embd);
        cudaMemcpy(xq_host.data(), ws.xq, s.hc * s.n_embd * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::cerr << "[GR_READ_QWEN4]   xq first 5 (as BF16->float): ";
        for (int i = 0; i < 5 && i < s.hc * s.n_embd; ++i) {
            uint32_t bits = ((uint32_t)xq_host[i]) << 16;
            float val;
            memcpy(&val, &bits, sizeof(float));
            std::cerr << val << " ";
        }
        std::cerr << std::endl;
    }
    
    // Debug: Check w_down weights for NaN/invalid values
    std::cerr << "[GR_READ_QWEN4]   w_down=" << (void*)w_down << ", hc_dim=" << hc_dim 
              << ", hc_lr=" << s.hc_lr << std::endl;
    

    
    // Step 2: Down projection using specialized Qwen4 kernel
    // xq [hc_dim] @ w_down.T [hc_dim, hc_lr] -> lo [hc_lr] (pre-SiLU)
    // Debug: Check xq before gr_down_qwen4
    std::cerr << "[GR_READ_QWEN4] Before Step 2: checking xq..." << std::endl;
    {
        std::vector<uint16_t> xq_host(hc_dim);
        cudaMemcpy(xq_host.data(), ws.xq, hc_dim * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::cerr << "[GR_READ_QWEN4]   xq first 5 (as BF16->float): ";
        for (int i = 0; i < 5 && i < hc_dim; ++i) {
            uint32_t bits = ((uint32_t)xq_host[i]) << 16;
            float val;
            memcpy(&val, &bits, sizeof(float));
            std::cerr << val << " ";
        }
        std::cerr << std::endl;
    }
    
    std::cerr << "[GR_READ_QWEN4] Before gr_down_qwen4" << std::endl;
    strata::kernels::gr_down_qwen4(ws.xq, w_down, ws.lo, hc_dim, s.hc_lr, s.hc, stream);
    
    // Debug: Check lo after Step 2
    std::cerr << "[GR_READ_QWEN4] After Step 2 (down): checking lo..." << std::endl;
    {
        std::vector<float> lo_host(s.hc_lr);
        cudaMemcpy(lo_host.data(), ws.lo, s.hc_lr * sizeof(float), cudaMemcpyDeviceToHost);
        std::cerr << "[GR_READ_QWEN4]   lo first 5: ";
        for (int i = 0; i < 5 && i < s.hc_lr; ++i) std::cerr << lo_host[i] << " ";
        std::cerr << std::endl;
    }
    
    // Step 3: SiLU activation
    // lo [hc_lr] -> lq [hc_lr] (BF16)
    // T=1 for single token, LR=hc_lr
    std::cerr << "[GR_READ_QWEN4] Before SiLU" << std::endl;
    strata::prefill::gr_silu_qwen4(ws.lo, ws.lq, 1, s.hc_lr, stream, nullptr);
    
    // Debug: Check lq after Step 3 (SiLU)
    std::cerr << "[GR_READ_QWEN4] After Step 3 (SiLU): checking lq..." << std::endl;
    {
        std::vector<uint16_t> lq_host(s.hc_lr);
        cudaMemcpy(lq_host.data(), ws.lq, s.hc_lr * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::cerr << "[GR_READ_QWEN4]   lq first 5 (as BF16->float): ";
        for (int i = 0; i < 5 && i < s.hc_lr; ++i) {
            uint32_t bits = ((uint32_t)lq_host[i]) << 16;
            float val;
            memcpy(&val, &bits, sizeof(float));
            std::cerr << val << " ";
        }
        std::cerr << std::endl;
    }
    
    // Step 4: Gate projection using specialized Qwen4 kernel  
    // lq [hc_lr] @ w_up.T [hc_lr, hc_dim] -> gated [hc_dim] = xn * sigmoid(...)
    std::cerr << "[GR_READ_QWEN4] Before gr_gate_qwen4" << std::endl;
    strata::kernels::gr_gate_qwen4(ws.lq, w_up, ws.xn, ws.gated, hc_dim, s.hc_lr, stream);
    
    // Step 5: Mean over streams
    // gated [hc, n_embd] -> mixed [n_embd]
    // Compute mean across hyper-connection streams: mixed[d] = mean(gated[0][d], ..., gated[hc-1][d])
    std::cerr << "[GR_READ_QWEN4] Before gr_mean_qwen4" << std::endl;
    
    // For now, implement a simple CPU-based workaround since we cannot easily add a new Vulkan kernel
    // This copies gated to host, computes mean, and copies back
    // NOTE: This is NOT optimal but will allow us to test if this fixes the zero routing scores issue
    
    // TODO: Replace with proper Vulkan compute kernel for production use
    const int n_embd = s.n_embd;
    const int hc = s.hc;
    
    std::cerr << "[GR_READ_QWEN4] Computing mean on CPU (workaround): n_embd=" << n_embd 
              << ", hc=" << hc << std::endl;
    
    // Allocate temporary host buffers
    std::vector<float> gated_host(hc * n_embd);
    std::vector<float> mixed_host(n_embd);
    
    // Copy gated from device to host
    cudaMemcpy(gated_host.data(), ws.gated, hc * n_embd * sizeof(float), cudaMemcpyDeviceToHost);
    
    std::cerr << "[GR_READ_QWEN4] Copied gated to host, first few values: ";
    for (int i = 0; i < 5 && i < hc * n_embd; ++i) {
        std::cerr << gated_host[i] << " ";
    }
    std::cerr << std::endl;
    
    // Compute mean across streams
    for (int d = 0; d < n_embd; ++d) {
        float sum = 0.0f;
        for (int c = 0; c < hc; ++c) {
            sum += gated_host[c * n_embd + d];
        }
        mixed_host[d] = sum / static_cast<float>(hc);
    }
    
    std::cerr << "[GR_READ_QWEN4] Computed mean (mixed_host), first few values: ";
    for (int i = 0; i < 5 && i < n_embd; ++i) {
        std::cerr << mixed_host[i] << " ";
    }
    std::cerr << std::endl;
    
    // Debug: Check if mixed pointer is valid before copy
    std::cerr << "[GR_READ_QWEN4] About to copy to mixed=" << (void*)mixed << std::endl;
    
    // Copy result back to device
    cudaMemcpy(mixed, mixed_host.data(), n_embd * sizeof(float), cudaMemcpyHostToDevice);
    
    std::cerr << "[GR_READ_QWEN4] Mean computation complete" << std::endl;
    
    // Step 6: Inject projection using specialized Qwen4 kernel
    // xq [hc_dim] @ w_inject.T [hc_dim, hc] -> inject [hc]
    std::cerr << "[GR_READ_QWEN4] Before gr_inject_qwen4" << std::endl;
    if (inject) {
        strata::kernels::gr_inject_qwen4(ws.xq, w_inject, inject, hc_dim, s.hc, stream);
    }
    
    std::cerr << "[GR_READ_QWEN4] Exit" << std::endl;
}

}  // namespace strata::kernels