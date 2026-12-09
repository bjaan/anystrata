// include/strata/kernels/gr_qwen4.hpp - Qwen4-35B-A3B hyper-connection read (Vulkan)
//
// Implements gr_read for Qwen4's fused tensor layout by composing existing Vulkan kernels.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/kernels/gr.hpp"
#include <cstdint>

namespace strata::kernels {

struct WeightRef;  // Forward declaration

/// Qwen4-35B-A3B gr_read with fused down_inject tensor
///
/// This is the Vulkan implementation that handles the ISTA-DASLab model's fused tensor layout:
///   hc_*_down_inject.weight [hc_dim, hc_lr + hc] = concat(down, inject)
///
/// Parameters:
///   R             - residual stack [hc, n_embd]
///   w_norm        - RMSNorm weights [hc_dim]
///   w_down_inject - FUSED down+inject weights [hc_dim, hc_lr + hc]
///   w_up          - up projection weights [hc_lr, hc_dim]
///   eps           - RMSNorm epsilon
///   s             - geometry shapes (n_embd, hc, hc_lr)
///   ws            - workspace buffers (must be initialized with gr_workspace_init)
///   mixed         - output: collapsed residual stream [n_embd]
///   inject        - output: per-stream injection values [hc]
///   stream        - Vulkan command buffer/stream
void gr_read_qwen4(const float* R, const WeightRef* w_norm,
                   const WeightRef* w_down_inject, const WeightRef* w_up,
                   float eps, const GrShapes& s, GrWorkspace& ws,
                   float* mixed, float* inject, void* stream);

}  // namespace strata::kernels