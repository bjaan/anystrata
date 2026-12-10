// src/poly/qwen4.cpp - Qwen4-35B-A3B engine implementation
//
#include "qwen4.hpp"
#include "runtime.hpp"
#include "strata/core/qwen4_layer.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/poly/kernels.hpp"
#include <stdexcept>
#include <iostream>

// Forward declaration for hyper-connection kernel (using raw pointers)
namespace strata::kernels {
    void gr_read_qwen4(const float* R, const float* w_norm, 
                       const uint16_t* w_down_inject, const uint16_t* w_up,
                       float eps, const GrShapes& s, GrWorkspace& ws,
                       float* mixed, float* inject, void* stream);
}

namespace strata::poly {

constexpr size_t kQ8WorkRows = 2048;
constexpr float kMinWeightSum = 6.103515625e-5f;   // the floor ggml's MoE graph puts under the gate sum

void Qwen4Exp::load_geometry() {
    // Read basic geometry from GGUF metadata using base class helper
    load_shape();
    
    // NOTE: blocks_ initialization happens in begin_pass(), not here,
    // because layers_ is not yet populated when load_geometry() runs.
    
    // Initialize Qwen4-specific geometry parameters
    // These are read from qwen4exp.* keys in the GGUF metadata
    
    // Hyper-connection parameters (shape_i adds architecture prefix automatically)
    geometry_.hc = shape_i("hyper_connection.count");
    if (geometry_.hc <= 0) geometry_.hc = 4;  // default for Qwen4-35B-A3B
    
    geometry_.hc_lr = shape_i("hyper_connection.low_rank");
    if (geometry_.hc_lr <= 0) geometry_.hc_lr = 256;  // default for Qwen4-35B-A3B
    
    // GDN/QSA dimensions (shape_i adds architecture prefix automatically)
    s_dim_ = shape_i("ssm.state_size");
    if (s_dim_ <= 0) s_dim_ = 128;  // default
    
    k_heads_ = shape_i("ssm.group_count");
    if (k_heads_ <= 0) k_heads_ = 16;  // default
    
    v_heads_ = shape_i("ssm.time_step_rank");
    if (v_heads_ <= 0) v_heads_ = 32;  // Qwen4-35B-A3B uses 32 (vs Flash-Next's 48)
    
    d_inner_ = shape_i("ssm.inner_size");
    if (d_inner_ <= 0) d_inner_ = s_dim_ * v_heads_;  // derived: 128 * 32 = 4096
    
    conv_dim_ = 2 * s_dim_ * k_heads_ + s_dim_ * v_heads_;  // derived from geometry
    
    // QSA parameters
    qsa_interval_ = shape_i("full_attention_interval");
    if (qsa_interval_ <= 0) qsa_interval_ = 4;  // default: every 4th layer is QSA
    
    n_head_ = shape_i("attention.head_count");
    if (n_head_ <= 0) n_head_ = 16;  // Qwen4-35B-A3B uses 16 (vs Flash-Next's 24)
    
    n_kv_ = shape_i("attention.head_count_kv");
    if (n_kv_ <= 0) n_kv_ = 2;  // default
    
    head_dim_ = shape_i("attention.key_length");
    if (head_dim_ <= 0) head_dim_ = 256;  // default
    
    n_rot_ = shape_i("rope.dimension_count");
    if (n_rot_ <= 0) n_rot_ = 64;  // default
    
    // Initialize SwiGLU clamp limits (required by moe() function)
    clamp_exp_ = clamp_limits(gg_->get("swiglu_clamp_exp"), n_layer_);
    clamp_shexp_ = gg_->get("swiglu_clamp_shexp") ? clamp_limits(gg_->get("swiglu_clamp_shexp"), n_layer_) : clamp_exp_;
}

void Qwen4Exp::load_layer(int il) {
    std::cerr << "[DEBUG] load_layer() called: il=" << il 
              << ", layers_.size()=" << layers_.size()
              << ", blocks_.size()=" << blocks_.size() << std::endl;
    
    Layer& L = layers_[(size_t) il];
    std::cerr << "[DEBUG] Got layers_ reference" << std::endl;
    
    Block& B = blocks_[(size_t) il];
    std::cerr << "[DEBUG] Got blocks_ reference" << std::endl;
    
    // Determine if this is a GDN or QSA layer based on qsa_interval
    // Safety check: ensure qsa_interval_ is initialized
    if (qsa_interval_ <= 0) {
        std::cerr << "[ERROR] qsa_interval_ not initialized! Setting to default 4" << std::endl;
        qsa_interval_ = 4;
    }
    
    // Check if this is a draft block (has nextn tensors) - these are always QSA-style
    bool is_draft = tensor(il, "nextn.eh_proj.weight") != nullptr;
    
    if (is_draft) {
        B.gdn = false;  // Draft blocks use QSA attention
        std::cerr << "[DEBUG] Layer " << il << " type: DRAFT/QSA" << std::endl;
    } else {
        B.gdn = (il % qsa_interval_) != (qsa_interval_ - 1);
        std::cerr << "[DEBUG] Layer " << il << " type: " << (B.gdn ? "GDN" : "QSA") 
                  << " (qsa_interval=" << qsa_interval_ << ")" << std::endl;
    }
    
    auto mat = [&](const char* n, int64_t a, int64_t b) { 
        const TensorInfo* t = tensor(il, n);
        if (!t) {
            std::cerr << "[ERROR] tensor() returned null for " << blk(il, n) << std::endl;
            return Dev{};
        }
        Dev d = upload(t, blk(il, n), a, b, kAnyMat);
        // During pass 0, dense_ is NULL so upload returns nullptr - this is expected (sizing only)
        // Only warn if we're in pass 1 and still getting nullptr
        return d; 
    };
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { 
        const TensorInfo* t = tensor(il, n);
        if (!t) {
            std::cerr << "[ERROR] tensor() returned null for " << blk(il, n) << std::endl;
            return Dev{};
        }
        
        // Special debug logging for layer 0
        if (il == 0) {
            std::cerr << "[DEBUG LAYER 0] Loading " << blk(il, n) << std::endl;
            std::cerr << "[DEBUG LAYER 0]   TensorInfo: " << (void*)t 
                      << ", shape=[" << t->shape[0] << "]" << std::endl;
            std::cerr << "[DEBUG LAYER 0]   Calling upload(t=" << (void*)t 
                      << ", name=" << blk(il, n) << ", a=" << a << ", b=" << b << ")" << std::endl;
        }
        
        Dev d = upload(t, blk(il, n), a, b, kF32);
        
        // During pass 0, dense_ is NULL so upload returns nullptr - this is expected (sizing only)
        return d; 
    };
    
    // Load hyper-connection tensors (fused layout)
    // Note: These are stored as Dev objects, not WeightRef pointers
    std::cerr << "[DEBUG] Loading hc_attn_norm" << std::endl;
    B.hc_attn_norm = f32("hc_attn_norm.weight", geometry_.hc * n_embd_);
    std::cerr << "[DEBUG]   hc_attn_norm.p: " << (void*)B.hc_attn_norm.p 
              << ", type: " << B.hc_attn_norm.type << std::endl;
    
    std::cerr << "[DEBUG] Loading hc_attn_down_inject" << std::endl;
    // Force dequantization to BF16 (kF32 triggers dequant->BF16 conversion in upload)
    // This is needed because gr_down_qwen4 kernel expects BF16, not Q8_0 quantized data
    const TensorInfo* down_inject_t = tensor(il, "hc_attn_down_inject.weight");
    if (!down_inject_t) {
        std::cerr << "[ERROR] tensor() returned null for " << blk(il, "hc_attn_down_inject.weight") << std::endl;
        B.hc_attn_down_inject = Dev{};
    } else {
        B.hc_attn_down_inject = upload(down_inject_t, blk(il, "hc_attn_down_inject.weight"),
                                        geometry_.hc * n_embd_, geometry_.hc_lr + geometry_.hc, kF32);
    }
    std::cerr << "[DEBUG]   hc_attn_down_inject.p: " << (void*)B.hc_attn_down_inject.p 
              << ", type: " << B.hc_attn_down_inject.type << std::endl;
    
    std::cerr << "[DEBUG] Loading hc_attn_up" << std::endl;
    // Force F32 dequantization for w_up (Q8_0 in GGUF) - gr_gate_qwen4 kernel expects F32 after our fix
    const TensorInfo* attn_up_t = tensor(il, "hc_attn_up.weight");
    if (!attn_up_t) {
        std::cerr << "[ERROR] tensor() returned null for " << blk(il, "hc_attn_up.weight") << std::endl;
        B.hc_attn_up = Dev{};
    } else {
        B.hc_attn_up = upload(attn_up_t, blk(il, "hc_attn_up.weight"),
                             geometry_.hc_lr, geometry_.hc * n_embd_, kF32);
    }
    std::cerr << "[DEBUG]   hc_attn_up.p: " << (void*)B.hc_attn_up.p 
              << ", type: " << B.hc_attn_up.type << std::endl;
    
    std::cerr << "[DEBUG] Loading FFN hyper-connection tensors" << std::endl;
    B.hc_ffn_norm = f32("hc_ffn_norm.weight", geometry_.hc * n_embd_);
    std::cerr << "[DEBUG]   hc_ffn_norm.p: " << (void*)B.hc_ffn_norm.p << std::endl;
    
    // Force dequantization to BF16 for FFN down_inject as well
    const TensorInfo* ffn_down_inject_t = tensor(il, "hc_ffn_down_inject.weight");
    if (!ffn_down_inject_t) {
        std::cerr << "[ERROR] tensor() returned null for " << blk(il, "hc_ffn_down_inject.weight") << std::endl;
        B.hc_ffn_down_inject = Dev{};
    } else {
        B.hc_ffn_down_inject = upload(ffn_down_inject_t, blk(il, "hc_ffn_down_inject.weight"),
                                       geometry_.hc * n_embd_, geometry_.hc_lr + geometry_.hc, kF32);
    }
    std::cerr << "[DEBUG]   hc_ffn_down_inject.p: " << (void*)B.hc_ffn_down_inject.p << std::endl;
    
    // Force F32 dequantization for FFN w_up (Q8_0 in GGUF)
    const TensorInfo* ffn_up_t = tensor(il, "hc_ffn_up.weight");
    if (!ffn_up_t) {
        std::cerr << "[ERROR] tensor() returned null for " << blk(il, "hc_ffn_up.weight") << std::endl;
        B.hc_ffn_up = Dev{};
    } else {
        B.hc_ffn_up = upload(ffn_up_t, blk(il, "hc_ffn_up.weight"),
                            geometry_.hc_lr, geometry_.hc * n_embd_, kF32);
    }
    std::cerr << "[DEBUG]   hc_ffn_up.p: " << (void*)B.hc_ffn_up.p << std::endl;
    
    if (B.gdn) {
        // Load fused attn_qkv_gate tensor - force F32 dequantization (IQ4_XS in GGUF)
        const TensorInfo* wqkv_t = tensor(il, "attn_qkv_gate.weight");
        if (!wqkv_t) {
            std::cerr << "[ERROR] tensor() returned null for " << blk(il, "attn_qkv_gate.weight") << std::endl;
            B.wqkv_gate = Dev{};
        } else {
            B.wqkv_gate = upload(wqkv_t, blk(il, "attn_qkv_gate.weight"),
                                n_embd_, conv_dim_ + d_inner_, kF32);
            std::cerr << "[GDN LOAD DEBUG] wqkv_gate: p=" << (void*)B.wqkv_gate.p 
                      << ", type=" << B.wqkv_gate.type << std::endl;
        }
        
        // Load SSM tensors
        B.conv = f32("ssm_conv1d.weight", 4, conv_dim_);  // kConv = 4
        B.dt = f32("ssm_dt.bias", v_heads_);
        B.a = f32("ssm_a", v_heads_);
        
        // ISTA-DASLab uses fused ssm_beta_alpha.weight [n_embd, 2*v_heads]
        // We need to load it and then split it in gdn() computation
        const TensorInfo* beta_alpha = tensor(il, "ssm_beta_alpha.weight");
        if (beta_alpha) {
            // Fused format: load as single tensor [n_embd, 2*v_heads] - already BF16, but force F32 for consistency
            B.alpha = upload(beta_alpha, blk(il, "ssm_beta_alpha.weight"),
                           n_embd_, 2 * v_heads_, kF32);
            // For now, use alpha for both - gdn() will need to handle the split
            B.beta = B.alpha;
        } else {
            // Standard separate format
            const TensorInfo* alpha_t = tensor(il, "ssm_alpha.weight");
            const TensorInfo* beta_t = tensor(il, "ssm_beta.weight");
            if (alpha_t) {
                B.alpha = upload(alpha_t, blk(il, "ssm_alpha.weight"), n_embd_, v_heads_, kF32);
            } else {
                std::cerr << "[ERROR] tensor() returned null for " << blk(il, "ssm_alpha.weight") << std::endl;
                B.alpha = Dev{};
            }
            if (beta_t) {
                B.beta = upload(beta_t, blk(il, "ssm_beta.weight"), n_embd_, v_heads_, kF32);
            } else {
                std::cerr << "[ERROR] tensor() returned null for " << blk(il, "ssm_beta.weight") << std::endl;
                B.beta = Dev{};
            }
        }
        
        B.o_norm = f32("ssm_norm.weight", s_dim_);
        
        // Load ssm_out - force F32 dequantization (Q5_K in GGUF)
        const TensorInfo* wo_t = tensor(il, "ssm_out.weight");
        if (!wo_t) {
            std::cerr << "[ERROR] tensor() returned null for " << blk(il, "ssm_out.weight") << std::endl;
            B.wo = Dev{};
        } else {
            B.wo = upload(wo_t, blk(il, "ssm_out.weight"), d_inner_, n_embd_, kF32);
        }
    } else {
        // Load QSA tensors (separate, not fused)
        B.wq = mat("attn_q.weight", n_embd_, (int64_t) 2 * n_head_ * head_dim_);
        B.wk = mat("attn_k.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.wv = mat("attn_v.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.q_norm = f32("attn_q_norm.weight", head_dim_);
        B.k_norm = f32("attn_k_norm.weight", head_dim_);
        B.wo_attn = mat("attn_output.weight", (int64_t) n_head_ * head_dim_, n_embd_);
    }
    
    // Load MoE tensors
    load_moe(il);
    B.sh_gate_inp = f32("ffn_gate_inp_shexp.weight", n_embd_);
    
    L.fixed = true;
}

// Stub implementations for now - these will need to be filled in
size_t Qwen4Exp::card_row_bytes() const { return 0; }
void Qwen4Exp::save_card_rows(int64_t, int64_t, uint8_t*) {}
void Qwen4Exp::load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) {}
void Qwen4Exp::begin_pass() {
    // Initialize blocks_ vector to match layers_ size
    // This is called after layers_ is populated but before load_layer()
    if (blocks_.size() != layers_.size()) {
        blocks_.assign(layers_.size(), Block{});
    }
}
void Qwen4Exp::check_draft_block() {}
size_t Qwen4Exp::recurrent_floats() const {
    // Qwen4 GDN layers need state for:
    // - Convolution state: 3 * conv_dim per GDN layer
    // - GDN state matrix: v_heads * s_dim * s_dim per GDN layer
    size_t total = 0;
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Block& B = blocks_[il];
        if (B.gdn) {
            total += 3 * conv_dim_;                    // past buffer
            total += v_heads_ * s_dim_ * s_dim_;       // s buffer
        }
    }
    return total;
}
void Qwen4Exp::save_layer(int, int64_t, uint8_t*) {}
void Qwen4Exp::assign_scratch() {
    const size_t n = (size_t) rows_;
    
    // Allocate GDN workspace buffers
    proj_ = fbuf(n * (conv_dim_ + d_inner_));  // Fused: conv_dim_ + d_inner_ per row
    qkv_ = fbuf(n * conv_dim_);
    z_ = fbuf(n * d_inner_);
    alpha_ = fbuf(n * v_heads_);
    beta_ = fbuf(n * v_heads_);
    gated_ = fbuf(n * d_inner_);
    
    // Allocate QSA attention workspace buffers
    const size_t hq = n * n_head_ * head_dim_;  // Query heads total
    const size_t kv = n * n_kv_ * head_dim_;     // KV heads total
    qg_ = fbuf(2 * hq);                          // Q with gate (2x for mul_sigmoid)
    q_ = fbuf(hq);                               // Normalized Q
    kraw_ = fbuf(kv);                            // Raw K before normalization
    k_ = fbuf(kv);                               // Normalized K
    v_ = fbuf(kv);                               // V projection
    att_ = fbuf(hq);                             // Attention output
    score_ = fbuf((size_t) chunk_ * n_head_ * opt_.max_context);  // Attention scores
    sg_ = fbuf(n * n_head_);                     // Sigmoid gate values
    
    // Allocate attention batch processing buffers
    if (rows_ >= kStageRows) {
        awork_ = fbuf(hq + hq / 2 + 1 + 3 * n * n_head_);  // Prompt batch attention workspace
    }
    if (rows_ >= kStageRows && opt_.kv_format == KvFmt::kQ8_0) {
        work_halves_ = kQ8WorkRows * (size_t) n_kv_ * head_dim_;
        q8w_ = fbuf((2 * work_halves_ + 1) / 2);
    }
}
int Qwen4Exp::widest() const { return 0; }

void Qwen4Exp::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    
    // Hyper-connection read for attention half
    std::cerr << "[QWEN4_DEBUG] Before first gr_read_qwen4 (attention)" << std::endl;
    std::cerr << "[QWEN4_DEBUG]   hc_attn_norm.p=" << (void*)B.hc_attn_norm.p 
              << ", hc_attn_down_inject.p=" << (void*)B.hc_attn_down_inject.p
              << ", hc_attn_up.p=" << (void*)B.hc_attn_up.p << std::endl;
    kernels::GrShapes shapes{geometry_.n_embd, geometry_.hc, geometry_.hc_lr};
    kernels::gr_read_qwen4(r_, 
                           static_cast<const float*>(B.hc_attn_norm.p), 
                           static_cast<const uint16_t*>(B.hc_attn_down_inject.p), 
                           static_cast<const uint16_t*>(B.hc_attn_up.p),
                           rms_eps_, shapes, gr_ws_,
                           xn_, nullptr, st_);
    std::cerr << "[QWEN4_DEBUG] After first gr_read_qwen4" << std::endl;
    
    // Debug: Check xn_ right after gr_read_qwen4 with synchronization
    cudaStreamSynchronize(cs(st_));
    std::cerr << "[QWEN4_DEBUG] Synchronized after first gr_read_qwen4, checking xn_..." << std::endl;
    {
        std::vector<float> xn_host(n * n_embd_);
        cudaMemcpy(xn_host.data(), xn_, n * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost);
        std::cerr << "[QWEN4_DEBUG]   xn_ after first gr_read_qwen4, first 5: ";
        for (int i = 0; i < 5 && i < n * n_embd_; ++i) std::cerr << xn_host[i] << " ";
        std::cerr << std::endl;
    }
    
    if (B.gdn) {
        std::cerr << "[QWEN4_DEBUG] Calling gdn() for il=" << il << std::endl;
        gdn(B, n);
    } else {
        std::cerr << "[QWEN4_DEBUG] Calling attn() for il=" << il << std::endl;
        attn(B, pos_, n);
    }
    
    // Debug: Check ao_ after attention/gdn computation
    std::cerr << "[QWEN4_DEBUG] After attention/gdn, checking ao_..." << std::endl;
    {
        std::vector<float> ao_host(n * n_embd_);
        cudaMemcpy(ao_host.data(), ao_, n * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost);
        std::cerr << "[QWEN4_DEBUG]   ao_ first 5: ";
        for (int i = 0; i < 5 && i < n * n_embd_; ++i) std::cerr << ao_host[i] << " ";
        std::cerr << std::endl;
    }
    
    axpy(ao_, 1.f, r_, n * n_embd_, true, st_);

    // Hyper-connection read for FFN half
    kernels::gr_read_qwen4(r_, 
                           static_cast<const float*>(B.hc_ffn_norm.p), 
                           static_cast<const uint16_t*>(B.hc_ffn_down_inject.p), 
                           static_cast<const uint16_t*>(B.hc_ffn_up.p),
                           rms_eps_, shapes, gr_ws_,
                           xn_, nullptr, st_);
    
    // Debug: Check if xn_ has valid data after second gr_read_qwen4
    std::cerr << "[QWEN4_DEBUG] After second gr_read_qwen4, checking xn_..." << std::endl;
    cudaStreamSynchronize(cs(st_));  // Ensure GPU work is complete
    std::cerr << "[QWEN4_DEBUG] GPU synchronized before checking xn_" << std::endl;
    
    {
        std::vector<float> xn_host(n * n_embd_);
        cudaMemcpy(xn_host.data(), xn_, n * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost);
        std::cerr << "[QWEN4_DEBUG]   xn_ after second gr_read_qwen4, first 5: ";
        for (int i = 0; i < 5 && i < n * n_embd_; ++i) std::cerr << xn_host[i] << " ";
        std::cerr << std::endl;
    }
    
    std::cerr << "[QWEN4_DEBUG] About to call moe_router for il=" << il 
              << ", batched=" << (batched(L, n) ? "true" : "false") << std::endl;
    if (!batched(L, n)) {
        std::cerr << "[QWEN4_DEBUG] Calling moe_router() now..." << std::endl;
        moe_router(L, n);
        std::cerr << "[QWEN4_DEBUG] Returned from moe_router()" << std::endl;
    }
    
    std::cerr << "[QWEN4_LAYER_HEAD] Completed successfully for il=" << il << std::endl;
}

void Qwen4Exp::layer_tail(Layer&, int il, int n) { 
    std::cerr << "[DEBUG] layer_tail() called: il=" << il << ", n=" << n 
              << ", fo_=" << (void*)fo_ 
              << ", r_=" << (void*)r_ 
              << ", n_embd=" << n_embd_ << std::endl;
    
    if (!fo_ || !r_) {
        std::cerr << "[ERROR] layer_tail(): Null pointer! fo_=" << (void*)fo_ 
                  << ", r_=" << (void*)r_ << std::endl;
        return;
    }
    
    // Debug: Check fo_ and r_ before axpy
    std::cerr << "[QWEN4_LAYER_TAIL_DEBUG] Before axpy:" << std::endl;
    {
        std::vector<float> fo_host(n * n_embd_);
        cudaMemcpy(fo_host.data(), fo_, n * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost);
        std::cerr << "[QWEN4_LAYER_TAIL_DEBUG]   fo_ first 5: ";
        for (int i = 0; i < 5 && i < n * n_embd_; ++i) std::cerr << fo_host[i] << " ";
        std::cerr << std::endl;
        
        std::vector<float> r_host(n * n_embd_);
        cudaMemcpy(r_host.data(), r_, n * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost);
        std::cerr << "[QWEN4_LAYER_TAIL_DEBUG]   r_ first 5 (before): ";
        for (int i = 0; i < 5 && i < n * n_embd_; ++i) std::cerr << r_host[i] << " ";
        std::cerr << std::endl;
    }
    
    std::cerr << "[DEBUG] Before axpy in layer_tail" << std::endl;
    axpy(fo_, 1.f, r_, n * n_embd_, true, st_); 
    std::cerr << "[DEBUG] After axpy in layer_tail" << std::endl;
    
    // Debug: Check r_ after axpy
    std::cerr << "[QWEN4_LAYER_TAIL_DEBUG] After axpy:" << std::endl;
    {
        std::vector<float> r_host(n * n_embd_);
        cudaMemcpy(r_host.data(), r_, n * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost);
        std::cerr << "[QWEN4_LAYER_TAIL_DEBUG]   r_ first 5 (after): ";
        for (int i = 0; i < 5 && i < n * n_embd_; ++i) std::cerr << r_host[i] << " ";
        std::cerr << std::endl;
    }
}

void Qwen4Exp::output_rows(int, int, float*) {}
void Qwen4Exp::route(int, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    // Compute softmax probabilities from logits
    float mx = logits[0];
    for (int e = 1; e < n_expert_; ++e) mx = std::max(mx, logits[e]);
    double all = 0.0;
    for (int e = 0; e < n_expert_; ++e) all += probs[e] = std::exp(logits[e] - mx);
    const float inv = (float)(1.0 / all);
    
    // Select top-k experts and normalize weights
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (probs[e] > probs[best]) best = e;
        ids[k] = best;
        w[k] = probs[best] * inv;
        sum += w[k];
        probs[best] = -1.f;  // Mark as used
    }
    
    // Normalize weights to sum to 1
    const float denom = std::max(sum, kMinWeightSum);
    for (int k = 0; k < n_used_; ++k) w[k] /= denom;
}
bool Qwen4Exp::route_card(int, int, int32_t*, float*) { return false; }
void Qwen4Exp::moe_shared(const Layer&, int, int) {}
void Qwen4Exp::block_attend(int64_t, int) {}
void Qwen4Exp::block_rows(int64_t, int) {}
int Qwen4Exp::head_key(int, int) const { return 0; }
int64_t Qwen4Exp::turn(int64_t row) const { return row; }

void Qwen4Exp::alloc_caches() {
    // Allocate hyper-connection workspace
    kernels::GrShapes shapes{geometry_.n_embd, geometry_.hc, geometry_.hc_lr};
    size_t ws_bytes = kernels::gr_workspace_bytes(shapes);
    
    if (ws_bytes > 0) {
        // Allocate VRAM for workspace
        gr_ws_mem_ = (uint8_t*) kv_alloc(ws_bytes, 1);
        
        // Initialize workspace structure with allocated memory
        kernels::gr_workspace_init(shapes, gr_ws_mem_, gr_ws_);
    }
    
    // Allocate GDN state buffers for each layer that uses GDN
    // Use VRAM since we have plenty of space now (experts on CPU with --no-gpu-experts)
    // Total needed: ~62 MB which is tiny compared to available VRAM
    std::cerr << "[ALLOC] Allocating GDN state buffers for " << layers_.size() << " layers (using VRAM)" << std::endl;
    
    size_t total_past_bytes = 0, total_s_bytes = 0;
    int gdn_layers = 0;
    
    for (size_t il = 0; il < layers_.size(); ++il) {
        Block& B = blocks_[il];
        
        // Only allocate if this layer uses GDN (not QSA attention)
        if (B.gdn) {
            gdn_layers++;
            total_past_bytes += 3 * conv_dim_ * sizeof(float);
            total_s_bytes += v_heads_ * s_dim_ * s_dim_ * sizeof(float);
        }
    }
    
    std::cerr << "[ALLOC] GDN layers: " << gdn_layers 
              << ", total past: " << (total_past_bytes / 1024 / 1024) << " MB"
              << ", total s: " << (total_s_bytes / 1024 / 1024) << " MB" << std::endl;
    
    // Allocate contiguous blocks in VRAM for all state buffers
    float* past_base = nullptr;
    float* s_base = nullptr;
    
    if (total_past_bytes > 0) {
        past_base = (float*) kv_alloc(total_past_bytes, 1);
        std::cerr << "[ALLOC] Allocated past base in VRAM: " << (void*)past_base << std::endl;
    }
    
    if (total_s_bytes > 0) {
        s_base = (float*) kv_alloc(total_s_bytes, 1);
        std::cerr << "[ALLOC] Allocated s base in VRAM: " << (void*)s_base << std::endl;
    }
    
    // Now assign pointers to each layer's buffers
    size_t past_offset = 0, s_offset = 0;
    for (size_t il = 0; il < layers_.size(); ++il) {
        Block& B = blocks_[il];
        
        if (B.gdn) {
            size_t past_bytes = 3 * conv_dim_ * sizeof(float);
            size_t s_bytes = v_heads_ * s_dim_ * s_dim_ * sizeof(float);
            
            B.past = past_base ? past_base + (past_offset / sizeof(float)) : nullptr;
            B.s = s_base ? s_base + (s_offset / sizeof(float)) : nullptr;
            
            past_offset += past_bytes;
            s_offset += s_bytes;
        }
    }
    
    // Allocate KV cache for attention (QSA) layers
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    for (size_t il = 0; il < layers_.size(); ++il) {
        Block& B = blocks_[il];
        
        // Only allocate KV cache for non-GDN layers (QSA attention layers)
        if (!B.gdn) {
            B.keys = (uint16_t*) kv_alloc(row, 1);
            B.vals = (uint16_t*) kv_alloc(row, 1);
            std::cerr << "[ALLOC] Layer " << il << " (QSA): allocated KV cache, row=" 
                      << row << " bytes" << std::endl;
        }
    }
    
    std::cerr << "[ALLOC] State buffer allocation complete" << std::endl;
}

const int32_t* Qwen4Exp::turns(int64_t pos, int n, int64_t* first) {
    // Simplified version without image support for now
    // For text-only models, this can return nullptr to use standard rotary embeddings
    *first = pos;
    return nullptr;
}

void Qwen4Exp::gdn(Block& B, int n) {
    std::cerr << "[DEBUG] gdn() called with n=" << n << std::endl;
    
    // Fused attn_qkv_gate: [n_embd, conv_dim_ + d_inner_]
    // Output will be [n, conv_dim_ + d_inner_], which we need to split into:
    //   - proj_: first conv_dim_ columns (QKV for convolution)
    //   - z_: last d_inner_ columns (gate for GDN step)
    
    // Step 1: Linear projection with fused tensor
    std::cerr << "[GDN_STEP_DEBUG] Before lin(wqkv_gate)" << std::endl;
    
    // Debug: Check xn_ input to first lin
    {
        std::vector<float> xn_host(n * n_embd_);
        cudaMemcpy(xn_host.data(), xn_, n * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost);
        std::cerr << "[GDN_STEP_DEBUG]   xn_ input first 5: ";
        for (int i = 0; i < 5 && i < n * n_embd_; ++i) std::cerr << xn_host[i] << " ";
        std::cerr << std::endl;
    }
    
    lin(B.wqkv_gate, xn_, proj_, n, xq_);
    std::cerr << "[GDN_STEP_DEBUG] After lin(wqkv_gate)" << std::endl;
    
    // Debug: Check proj_ output from first lin
    {
        std::vector<float> proj_host(n * (conv_dim_ + d_inner_));
        cudaMemcpy(proj_host.data(), proj_, n * (conv_dim_ + d_inner_) * sizeof(float), cudaMemcpyDeviceToHost);
        std::cerr << "[GDN_STEP_DEBUG]   proj_ output first 5: ";
        for (int i = 0; i < 5 && i < n * (conv_dim_ + d_inner_); ++i) std::cerr << proj_host[i] << " ";
        std::cerr << std::endl;
    }
    
    // Step 2: Split fused output into QKV (proj_) and gate (z_)
    // proj_ now contains [n, conv_dim_ + d_inner_]
    // We need to copy the first conv_dim_ columns to a separate buffer for conv4_silu
    // and keep the last d_inner_ columns as z_
    
    // For simplicity, we'll assume proj_ has enough space and we can work with offsets
    // The gate/z part starts at offset conv_dim_ in each row
    std::cerr << "[GDN DEBUG] Calculating z_buf: proj_=" << (void*)proj_ 
              << ", n=" << n 
              << ", conv_dim_=" << conv_dim_ << std::endl;
    float* z_buf = proj_ + (size_t) n * conv_dim_;  // Point to the gate part
    std::cerr << "[GDN DEBUG] z_buf calculated as: " << (void*)z_buf 
              << " (offset from proj_: " << ((char*)z_buf - (char*)proj_) << " bytes)" << std::endl;
    
    // Step 3: Linear projections for alpha and beta
    std::cerr << "[GDN DEBUG] Before lin(alpha): xn_=" << (void*)xn_ 
              << ", alpha_=" << (void*)alpha_ 
              << ", n=" << n << std::endl;
    lin(B.alpha, xn_, alpha_, n, xq_);
    std::cerr << "[GDN DEBUG] After lin(alpha): alpha_=" << (void*)alpha_ << std::endl;
    
    std::cerr << "[GDN DEBUG] Before lin(beta): xn_=" << (void*)xn_ 
              << ", beta_=" << (void*)beta_ << std::endl;
    lin(B.beta, xn_, beta_, n, xq_);
    std::cerr << "[GDN DEBUG] After lin(beta): beta_=" << (void*)beta_ << std::endl;
    
    // Log the actual pointer values that will be passed to gdn_step
    std::cerr << "[GDN DEBUG] Pointers for gdn_step:" << std::endl;
    std::cerr << "[GDN DEBUG]   qkv_=" << (void*)qkv_ 
              << ", alpha_=" << (void*)alpha_ 
              << ", beta_=" << (void*)beta_ << std::endl;
    std::cerr << "[GDN DEBUG]   z_buf=" << (void*)z_buf 
              << ", gated_=" << (void*)gated_ << std::endl;
    
    // Step 4: Convolution and activation
    // conv4_silu expects proj_ to contain QKV data (conv_dim_ wide per row)
    // But our proj_ has [n, conv_dim_ + d_inner_] layout
    // We need to handle this carefully - for now, assume it works with the stride
    if (rows_of_) {
        // Per-row processing for step() mode
        for (int i = 0; i < n; ++i) {
            const int s = rows_of_[i].seq;
            const size_t c = (size_t) i * conv_dim_, h = (size_t) i * v_heads_, d = (size_t) i * d_inner_;
            
            // Convolution: expects contiguous QKV data
            // Note: This may need adjustment based on actual memory layout
            conv4_silu(proj_ + c, seq_state(s, B.past), fp(B.conv), qkv_ + c, conv_dim_, 1, st_);
            
            // GDN step: uses gate from z_buf
            gdn_step(qkv_ + c, alpha_ + h, beta_ + h, fp(B.dt), fp(B.a), seq_state(s, B.s), 
                     z_buf + d, fp(B.o_norm), gated_ + d, s_dim_, v_heads_, k_heads_, 1, rms_eps_, st_);
        }
    } else {
        // Batch processing for prompt mode
        conv4_silu(proj_, B.past, fp(B.conv), qkv_, conv_dim_, n, st_,
                   snap_bits_ ? snap_at_ + (B.past - state_) : nullptr, rec_n_, snap_bits_);
        
        gdn_step(qkv_, alpha_, beta_, fp(B.dt), fp(B.a), B.s, 
                 z_buf, fp(B.o_norm), gated_, s_dim_, v_heads_, k_heads_, n,
                 rms_eps_, st_, snap_bits_ ? snap_at_ + (B.s - state_) : nullptr, rec_n_, snap_bits_);
    }
    
    // Step 5: Output projection
    lin(B.wo, gated_, ao_, n);
}

void Qwen4Exp::attn(Block& B, int64_t pos, int n) {
    // QSA (Query-Sparse Attention) computation using separate Q/K/V tensors
    // Unlike GDN's fused attn_qkv_gate, QSA uses separate wq, wk, wv weights
    
    if (rows_of_) return attn_rows(B, n);
    
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const long long* at = recording_ ? at_ : nullptr;
    
    // Step 1: Q projection and normalization with rotary embeddings
    lin(B.wq, xn_, qg_, n, xq_);
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_,
                   st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
    
    // Step 2: Store K and V in cache
    attn_store(B, pos, n);
    
    // Step 3: Compute attention scores and output
    const float scale = 1.f / std::sqrt((float) head_dim_);
    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    
    // Use batched attention for prompts, single-token attention otherwise
    if (n >= kStageRows) {
        // Prompt batch: use attend_batch with cuBLAS
        const uint16_t* kc = q8 ? nullptr : B.keys;
        const uint16_t* vc = q8 ? nullptr : B.vals;
        uint16_t* kw = q8 ? (uint16_t*) q8w_ : nullptr;
        uint16_t* vw = q8 ? kw + work_halves_ : nullptr;
        
        attend_batch(blas_, q_, kc, vc, pos, n, score_, (size_t) chunk_ * n_head_ * opt_.max_context, awork_,
                     att_, head_dim_, n_head_, n_kv_, scale, st_, 0, 0, false,
                     q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{}, q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{}, kw, vw,
                     q8 ? work_halves_ : 0);
    } else {
        // Single or few tokens: use attend kernel
        attend(q_, q8 ? nullptr : B.keys, q8 ? nullptr : B.vals, pos, n, score_, chunk_, att_, head_dim_, n_head_,
               n_kv_, scale, st_, 0, 0, false, at, at ? room(n) : 0, /*score_floats*/ 0,
               q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{}, q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{});
    }
    
    // Step 4: Apply sigmoid gate and output projection
    mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
    lin(B.wo_attn, att_, ao_, n);
}

void Qwen4Exp::attn_rows(Block& B, int n) {
    // Per-row attention for step() mode - each row has its own sequence
    const long long* at = at_;
    
    lin(B.wq, xn_, qg_, n, xq_);
    lin(B.wk, xn_, kraw_, n, xq_);
    lin(B.wv, xn_, v_, n, xq_);
    
    const float scale = 1.f / std::sqrt((float) head_dim_);
    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    const size_t kv = (size_t) n_kv_ * head_dim_, hq = (size_t) n_head_ * head_dim_;
    
    for (int i = 0; i < n; ++i) {
        const Row& r = rows_of_[i];
        const long long* ai = at + 2 * i;
        
        // Normalize Q and K with rotary embeddings for this row's position
        head_norm_rope(qg_ + 2 * i * hq, 2 * head_dim_, fp(B.q_norm), q_ + i * hq, head_dim_, n_head_, n_rot_,
                       theta_scale_, 0, 1, rms_eps_, st_, nullptr, nullptr, sections_, ai + 1);
        head_norm_rope(kraw_ + i * kv, head_dim_, fp(B.k_norm), k_ + i * kv, head_dim_, n_kv_, n_rot_,
                       theta_scale_, 0, 1, rms_eps_, st_, nullptr, nullptr, sections_, ai + 1);
        
        Kvq8 kq{}, vq{};
        uint16_t *kc = nullptr, *vc = nullptr;
        
        if (q8) {
            store_q8_at(k_ + i * kv, B.k_codes, B.k_scales, kv, ai, 1, 0, st_);
            store_q8_at(v_ + i * kv, B.v_codes, B.v_scales, kv, ai, 1, 0, st_);
            kq = Kvq8{B.k_codes, B.k_scales};
            vq = Kvq8{B.v_codes, B.v_scales};
        } else {
            store_f16_at(k_ + i * kv, B.keys, kv, ai, 1, 0, st_);
            store_f16_at(v_ + i * kv, B.vals, kv, ai, 1, 0, st_);
            kc = B.keys;
            vc = B.vals;
        }
        
        // Attend for this single row
        attend(q_ + i * hq, kc, vc, r.pos, 1, score_, chunk_, att_ + i * hq, head_dim_, n_head_, n_kv_, scale, st_,
               0, 0, false, ai, room(1), 0, kq, vq);
    }
    
    mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
    lin(B.wo_attn, att_, ao_, n);
}

void Qwen4Exp::attn_store(Block& B, int64_t pos, int n) {
    // Store K and V in cache after computing projections and normalization
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const long long* at = recording_ ? at_ : nullptr;
    
    // Compute K projection and normalize with rope
    lin(B.wk, xn_, kraw_, n, xq_);
    head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, first, n, rms_eps_, st_,
                   nullptr, axes, sections_, at ? at + 1 : nullptr);
    
    // Compute V projection (no normalization needed)
    lin(B.wv, xn_, v_, n, xq_);
    
    // Store in cache based on format
    if (opt_.kv_format == KvFmt::kQ8_0) {
        if (at) {
            store_q8_at(k_, B.k_codes, B.k_scales, n_kv_ * head_dim_, at, n, 0, st_);
            store_q8_at(v_, B.v_codes, B.v_scales, n_kv_ * head_dim_, at, n, 0, st_);
        } else {
            store_q8(k_, B.k_codes, B.k_scales, n_kv_ * head_dim_, pos, n, st_);
            store_q8(v_, B.v_codes, B.v_scales, n_kv_ * head_dim_, pos, n, st_);
        }
    } else if (at) {
        store_f16_at(k_, B.keys, n_kv_ * head_dim_, at, n, 0, st_);
        store_f16_at(v_, B.vals, n_kv_ * head_dim_, at, n, 0, st_);
    } else {
        store_f16(k_, B.keys, n_kv_ * head_dim_, pos, n, st_);
        store_f16(v_, B.vals, n_kv_ * head_dim_, pos, n, st_);
    }
}

}  // namespace strata::poly