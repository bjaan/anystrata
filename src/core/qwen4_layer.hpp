// src/core/qwen4_layer.hpp - Qwen4-35B-A3B layer structure with hyper-connections
//
// This defines the tensor layout for qwen4exp models, which use hyper-connections (hc)
// instead of simple residual connections. The key difference is that each layer has
// TWO sets of GR tensors: one for attention (hc_attn_*) and one for FFN (hc_ffn_*).
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/kernels/gr.hpp"
#include <cstdint>
#include <string>

namespace strata::core {

// Forward declarations
struct WeightRef;
struct WeightTable;

/// Qwen4-35B-A3B layer tensors
/// 
/// Each layer has:
/// - hc_attn_{norm,down_inject,up}.weight  (attention hyper-connection, FUSED down+inject)
/// - hc_ffn_{norm,down_inject,up}.weight   (FFN hyper-connection, FUSED down+inject)
/// - Standard GDN/QSA tensors (attn_qkv_gate for GDN, attn_q/k/v for QSA, ssm_*, etc.)
/// - MoE tensors (ffn_gate_exps, ffn_up_exps, ffn_down_exps, etc.)
/// 
/// NOTE: The ISTA-DASLab model uses FUSED tensors:
///   - hc_*_down_inject.weight [hc_dim, hc_lr + hc] contains both down and inject
///   - attn_qkv_gate.weight [n_embd, conv_channels + value_dim] contains both QKV and gate
/// We store the fused tensor and provide accessor methods to extract components.
struct Qwen4Layer {
    // Hyper-connection weights for attention half
    const WeightRef* hc_attn_norm = nullptr;      // F32, shape: (hc_dim,)
    const WeightRef* hc_attn_down_inject = nullptr; // BF16/Q8_0, shape: (hc_dim, hc_lr + hc) FUSED
    const WeightRef* hc_attn_up = nullptr;        // BF16/Q8_0, shape: (hc_lr, hc_dim)
    
    // Hyper-connection weights for FFN half
    const WeightRef* hc_ffn_norm = nullptr;       // F32, shape: (hc_dim,)
    const WeightRef* hc_ffn_down_inject = nullptr; // BF16/Q8_0, shape: (hc_dim, hc_lr + hc) FUSED
    const WeightRef* hc_ffn_up = nullptr;         // BF16/Q8_0, shape: (hc_lr, hc_dim)
    
    // GDN/QSA tensors
    const WeightRef* attn_qkv_gate = nullptr;     // For GDN layers, FUSED [n_embd, conv_channels + value_dim]
    const WeightRef* ssm_conv1d = nullptr;        // For GDN layers
    const WeightRef* ssm_out = nullptr;           // For GDN layers
    const WeightRef* attn_q = nullptr;            // For QSA layers
    const WeightRef* attn_k = nullptr;            // For QSA layers
    const WeightRef* attn_v = nullptr;            // For QSA layers
    
    // MoE tensors (same as Qwen3.6)
    const WeightRef* ffn_gate_exps = nullptr;
    const WeightRef* ffn_up_exps = nullptr;
    const WeightRef* ffn_down_exps = nullptr;
    const WeightRef* ffn_gate_inp = nullptr;
    const WeightRef* ffn_gate_shexp = nullptr;
    const WeightRef* ffn_up_shexp = nullptr;
    const WeightRef* ffn_down_shexp = nullptr;
    
    /// Load all tensors for this layer from the weight table
    /// Returns true on success, false on error (with err message set)
    bool load(const WeightTable& tables, int64_t layer, const ModelGeometry& g, std::string& err);
    
    /// Validate that all required tensors are present and have correct shapes
    /// Returns true if valid, false otherwise (with err message set)
    bool validate(const ModelGeometry& g, std::string& err) const;
};

/// Block buffers for Qwen4 layer execution
/// 
/// These are the intermediate buffers needed during layer computation,
/// including the hyper-connection workspace.
struct Qwen4BlockBuffers {
    // Residual stack: (hc, n_embd) floats
    float* R = nullptr;
    
    // Hyper-connection workspace (from GrWorkspace)
    kernels::GrWorkspace gr_ws;
    
    // Intermediate buffers
    float* mixed = nullptr;       // (n_embd,) - collapsed residual stream
    float* inject = nullptr;      // (hc,) - per-stream injection values
    float* block_out = nullptr;   // (n_embd,) - output from attention/FFN
    
    /// Allocate all buffers based on geometry
    /// Returns total bytes needed, or 0 on error
    uint64_t allocate(const ModelGeometry& g, void* base);
    
    /// Initialize the GR workspace
    bool init_gr_workspace(const ModelGeometry& g);
};

/// Load a Qwen4 layer's tensors from the weight table
/// 
/// This is the main entry point for loading qwen4exp layers.
/// It constructs tensor names dynamically (hc_attn_norm.weight, etc.)
/// and validates their shapes against the geometry.
bool load_qwen4_layer(const WeightTable& tables, int64_t layer, 
                      Qwen4Layer& out, const ModelGeometry& g, std::string& err);

}  // namespace strata::core