// src/poly/qwen4.hpp - Qwen4-35B-A3B with hyper-connections (llama.cpp architecture "qwen4exp")
//
// One residual STACK of hc streams.  Each layer has TWO sets of hyper-connection tensors:
// one for attention (hc_attn_*) and one for FFN (hc_ffn_*).  The ISTA-DASLab model uses FUSED tensors:
//   hc_*_down_inject.weight [hc_dim, hc_lr + hc] = concat(down, inject)
//   attn_qkv_gate.weight [n_embd, conv_channels + value_dim] = concat(qkv, gate)
//
#pragma once

#include "engine.hpp"
#include "strata/core/qwen4_layer.hpp"

namespace strata::poly {

class Qwen4Exp final : public Engine {
public:
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    bool sees() const override { return true; }

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    void check_draft_block() override;
    size_t recurrent_floats() const override;
    bool snaps_spread() const override { return true; }
    int guess_vocab() const override { return 131072; }
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return 1; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;
    void block_attend(int64_t pos, int n) override;
    void block_rows(int64_t pos, int n) override;
    int head_key(int il, int n) const override;
    bool batch_heads() const override { return true; }
    int64_t turn(int64_t row) const override;

private:
    /// A layer's weights beside the ones every architecture has (Layer), and its places in the state and caches.
    struct Block {
        bool gdn = false;   ///< the gated delta net; else attention over the cache
        
        // Hyper-connection tensors (fused layout) - stored as Dev objects
        Dev hc_attn_norm;           // [hc_dim] F32
        Dev hc_attn_down_inject;    // [hc_dim, hc_lr + hc] BF16/Q8_0 FUSED
        Dev hc_attn_up;             // [hc_lr, hc_dim] BF16/Q8_0
        
        Dev hc_ffn_norm;            // [hc_dim] F32
        Dev hc_ffn_down_inject;     // [hc_dim, hc_lr + hc] BF16/Q8_0 FUSED
        Dev hc_ffn_up;              // [hc_lr, hc_dim] BF16/Q8_0
        
        // GDN tensors
        Dev wqkv_gate;  // FUSED [n_embd, conv_channels + value_dim]
        Dev conv, dt, a, alpha, beta, o_norm, wo;
        float* past = nullptr;   ///< the convolution's: 3 * conv_dim
        float* s = nullptr;      ///< v_heads * s_dim * s_dim
        
        // QSA tensors (separate, not fused)
        Dev wq, wk, wv, q_norm, k_norm, wo_attn;
        
        // KV cache for attention layers
        uint16_t* keys = nullptr;    ///< max_context * n_kv * head_dim, fp16
        uint16_t* vals = nullptr;
        int8_t*   k_codes  = nullptr;  ///< q8_0 cache: codes are n_kv*head_dim int8 a row
        uint16_t* k_scales = nullptr;  ///< q8_0 cache: one fp16 per 32-value block
        int8_t*   v_codes  = nullptr;
        uint16_t* v_scales = nullptr;
        
        // Shared expert gate
        Dev sh_gate_inp;
    };

    void gdn(Block& B, int n);
    void attn(Block& B, int64_t pos, int n);
    void attn_rows(Block& B, int n);
    void attn_store(Block& B, int64_t pos, int n);
    
    std::vector<Block> blocks_;   ///< one a layer of layers_
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0, n_rot_ = 0;
    float theta_scale_ = 0;
    int sections_ = 1;
    
    // GDN/QSA dimensions (from geometry)
    int s_dim_ = 0, k_heads_ = 0, v_heads_ = 0, d_inner_ = 0, conv_dim_ = 0;
    int qsa_interval_ = 4;  // full_attention_interval
    
    // Attention chunking and rotary position helpers
    const int32_t* turns(int64_t pos, int n, int64_t* first);
    int chunk_ = 1;   ///< tokens the attention takes at a time
    
    // Weight table and geometry for tensor loading
    const core::WeightTable* weights_ = nullptr;
    core::ModelGeometry geometry_;
    
    // Hyper-connection workspace (allocated in alloc_caches)
    kernels::GrWorkspace gr_ws_;
    uint8_t* gr_ws_mem_ = nullptr;  ///< VRAM allocation for workspace
    
    // GDN workspace buffers (allocated in assign_scratch)
    float *proj_ = nullptr, *qkv_ = nullptr, *z_ = nullptr, 
          *alpha_ = nullptr, *beta_ = nullptr, *gated_ = nullptr;
    
    // QSA attention workspace buffers (allocated in assign_scratch)
    float *qg_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, 
          *v_ = nullptr, *att_ = nullptr, *score_ = nullptr, *sg_ = nullptr;
    
    // Attention batch processing buffers
    float* awork_ = nullptr;   ///< a prompt batch's attention (attend_batch)
    float* q8w_ = nullptr;     ///< a q8 prompt batch's K and V blocks, dequantized to fp16
    size_t work_halves_ = 0;   ///< the halves of each of q8w_'s two halves
};

}  // namespace strata::poly