// src/core/qwen4_layer.cpp - Qwen4-35B-A3B layer tensor loading
//
// Ports the tensor loading logic from upstream Strata's engine/src/core/layer.cpp
// for qwen4exp models with hyper-connections.
#include "strata/core/qwen4_layer.hpp"
#include "strata/core/weights.hpp"
#include <cstring>

namespace strata::core {

bool Qwen4Layer::load(const WeightTable& tables, int64_t layer, const ModelGeometry& g, std::string& err) {
    // Build tensor names dynamically: hc_attn_norm.weight, hc_ffn_norm.weight, etc.
    const char* prefixes[2] = {"hc_attn_", "hc_ffn_"};
    
    for (int h = 0; h < 2; ++h) {
        std::string prefix = prefixes[h];
        
        // Load norm weights (F32)
        std::string norm_name = "blk." + std::to_string(layer) + "." + prefix + "norm.weight";
        const WeightRef* norm = tables.find(norm_name);
        if (!norm) {
            err = "layer " + std::to_string(layer) + ": missing " + norm_name;
            return false;
        }
        if (h == 0) hc_attn_norm = norm;
        else hc_ffn_norm = norm;
        
        // Load down_inject weights (FUSED: contains both down and inject)
        std::string down_inject_name = prefix + "down_inject.weight";
        const WeightRef* down_inject = tables.find("blk." + std::to_string(layer) + "." + down_inject_name);
        if (!down_inject) {
            err = "layer " + std::to_string(layer) + ": missing " + down_inject_name;
            return false;
        }
        
        // Store the fused tensor - kernels will handle extracting components
        if (h == 0) {
            hc_attn_down_inject = down_inject;
        } else {
            hc_ffn_down_inject = down_inject;
        }
        
        // Load up weights (BF16)
        std::string up_name = prefix + "up.weight";
        const WeightRef* up = tables.find("blk." + std::to_string(layer) + "." + up_name);
        if (!up) {
            err = "layer " + std::to_string(layer) + ": missing " + up_name;
            return false;
        }
        if (h == 0) hc_attn_up = up;
        else hc_ffn_up = up;
    }
    
    // Load GDN/QSA tensors (same as Qwen3.6)
    // Check if this is a GDN layer or QSA layer based on geometry
    bool is_gdn = (layer % g.qsa_interval) != (g.qsa_interval - 1);
    
    if (is_gdn) {
        // Load fused attn_qkv_gate tensor (contains both QKV and gate)
        attn_qkv_gate = tables.find("blk." + std::to_string(layer) + ".attn_qkv_gate.weight");
        if (!attn_qkv_gate) {
            err = "layer " + std::to_string(layer) + ": missing attn_qkv_gate.weight";
            return false;
        }
        
        ssm_conv1d = tables.find("blk." + std::to_string(layer) + ".ssm_conv1d.weight");
        ssm_out = tables.find("blk." + std::to_string(layer) + ".ssm_out.weight");
        
        if (!ssm_conv1d || !ssm_out) {
            err = "layer " + std::to_string(layer) + ": missing SSM tensors";
            return false;
        }
    } else {
        attn_q = tables.find("blk." + std::to_string(layer) + ".attn_q.weight");
        attn_k = tables.find("blk." + std::to_string(layer) + ".attn_k.weight");
        attn_v = tables.find("blk." + std::to_string(layer) + ".attn_v.weight");
        
        if (!attn_q || !attn_k || !attn_v) {
            err = "layer " + std::to_string(layer) + ": missing QSA tensors";
            return false;
        }
    }
    
    // Load MoE tensors (same as Qwen3.6)
    ffn_gate_exps = tables.find("blk." + std::to_string(layer) + ".ffn_gate_exps.weight");
    ffn_up_exps = tables.find("blk." + std::to_string(layer) + ".ffn_up_exps.weight");
    ffn_down_exps = tables.find("blk." + std::to_string(layer) + ".ffn_down_exps.weight");
    ffn_gate_inp = tables.find("blk." + std::to_string(layer) + ".ffn_gate_inp.weight");
    ffn_gate_shexp = tables.find("blk." + std::to_string(layer) + ".ffn_gate_shexp.weight");
    ffn_up_shexp = tables.find("blk." + std::to_string(layer) + ".ffn_up_shexp.weight");
    ffn_down_shexp = tables.find("blk." + std::to_string(layer) + ".ffn_down_shexp.weight");
    
    if (!ffn_gate_exps || !ffn_up_exps || !ffn_down_exps) {
        err = "layer " + std::to_string(layer) + ": missing MoE tensors";
        return false;
    }
    
    return true;
}

bool Qwen4Layer::validate(const ModelGeometry& g, std::string& err) const {
    int64_t hc_dim = g.hc * g.n_embd;
    int64_t fused_cols = g.hc_lr + g.hc;  // Fused tensor has hc_lr + hc columns
    
    // Validate hyper-connection tensor shapes (FUSED layout)
    auto validate_hc = [&](const WeightRef* norm, const WeightRef* down_inject, 
                          const WeightRef* up, const char* prefix) -> bool {
        if (!norm || !down_inject || !up) {
            err = std::string(prefix) + ": missing hyper-connection tensors";
            return false;
        }
        
        // Check norm shape: (hc_dim,)
        if (norm->ne0 != hc_dim) {
            err = std::string(prefix) + "norm: expected shape (" + 
                  std::to_string(hc_dim) + "), got (" + std::to_string(norm->ne0) + ")";
            return false;
        }
        
        // Check fused down_inject shape: (hc_dim, hc_lr + hc)
        if (down_inject->ne0 != hc_dim || down_inject->ne1 != fused_cols) {
            err = std::string(prefix) + "down_inject: expected shape (" + 
                  std::to_string(hc_dim) + ", " + std::to_string(fused_cols) + "), got (" +
                  std::to_string(down_inject->ne0) + ", " + std::to_string(down_inject->ne1) + ")";
            return false;
        }
        
        // Check up shape: (hc_lr, hc_dim)
        if (up->ne0 != g.hc_lr || up->ne1 != hc_dim) {
            err = std::string(prefix) + "up: expected shape (" + 
                  std::to_string(g.hc_lr) + ", " + std::to_string(hc_dim) + "), got (" +
                  std::to_string(up->ne0) + ", " + std::to_string(up->ne1) + ")";
            return false;
        }
        
        return true;
    };
    
    if (!validate_hc(hc_attn_norm, hc_attn_down_inject, hc_attn_up, "hc_attn_"))
        return false;
    
    if (!validate_hc(hc_ffn_norm, hc_ffn_down_inject, hc_ffn_up, "hc_ffn_"))
        return false;
    
    return true;
}

uint64_t Qwen4BlockBuffers::allocate(const ModelGeometry& g, void* base) {
    if (!base) return 0;
    
    uint8_t* ptr = static_cast<uint8_t*>(base);
    
    // Allocate R: (hc, n_embd) floats
    size_t r_bytes = g.hc * g.n_embd * sizeof(float);
    R = reinterpret_cast<float*>(ptr);
    ptr += r_bytes;
    
    // Allocate mixed: (n_embd,) floats
    size_t mixed_bytes = g.n_embd * sizeof(float);
    mixed = reinterpret_cast<float*>(ptr);
    ptr += mixed_bytes;
    
    // Allocate inject: (hc,) floats
    size_t inject_bytes = g.hc * sizeof(float);
    inject = reinterpret_cast<float*>(ptr);
    ptr += inject_bytes;
    
    // Allocate block_out: (n_embd,) floats
    size_t block_out_bytes = g.n_embd * sizeof(float);
    block_out = reinterpret_cast<float*>(ptr);
    ptr += block_out_bytes;
    
    // TODO: Allocate GR workspace
    // For now, just return the bytes used so far
    
    return static_cast<uint8_t*>(ptr) - static_cast<uint8_t*>(base);
}

bool Qwen4BlockBuffers::init_gr_workspace(const ModelGeometry& g) {
    kernels::GrShapes shapes{g.n_embd, g.hc, g.hc_lr};
    
    // TODO: Initialize workspace
    // This will need to be implemented when we port the full gr_read logic
    
    return true;
}

bool load_qwen4_layer(const WeightTable& tables, int64_t layer, 
                      Qwen4Layer& out, const ModelGeometry& g, std::string& err) {
    if (!out.load(tables, layer, g, err))
        return false;
    
    if (!out.validate(g, err))
        return false;
    
    return true;
}

}  // namespace strata::core