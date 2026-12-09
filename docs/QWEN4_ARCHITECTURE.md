# Qwen4-35B-A3B Architecture Documentation

## Overview

Qwen4-35B-A3B is a 35-billion parameter mixture-of-experts (MoE) language model with 3 billion active parameters per token. This document describes the architecture implementation in the Strata engine for the BC-250 Vulkan backend.

## Key Architectural Features

### 1. Hyper-Connections

Unlike traditional residual connections, Qwen4 uses **hyper-connections** with multiple parallel streams:

- **hc (hyper-connection count)**: 4 parallel streams
- **hc_lr (low-rank dimension)**: 256
- **hc_dim**: hc × n_embd = 4 × 2048 = 8192

Each layer has two sets of hyper-connection tensors:
- `hc_attn_*`: For attention half
- `hc_ffn_*`: For FFN half

### 2. Fused Tensor Layout

The ISTA-DASLab Qwen4-35B-A3B model uses **fused tensors** to reduce weight loads:

#### GDN (Gated Delta Net) Layers
```
attn_qkv_gate.weight [n_embd, conv_dim_ + d_inner_]
  = concat(qkv_projection, gate_projection)
  
Where:
  - qkv_projection: [n_embd, conv_dim_] where conv_dim_ = 2 * s_dim * k_heads + s_dim * v_heads
  - gate_projection: [n_embd, d_inner_] where d_inner_ = s_dim * v_heads
```

#### QSA (Query-Sparse Attention) Layers
```
Separate tensors (not fused):
  - attn_q.weight [n_embd, n_head * head_dim]
  - attn_k.weight [n_embd, n_kv * head_dim]  
  - attn_v.weight [n_embd, n_kv * head_dim]
```

### 3. Gated Delta Net (GDN) Computation

GDN layers use recurrent state instead of KV cache:

**Computation Flow:**
1. Linear projection with fused tensor: `lin(wqkv_gate, xn_, proj_)` → `[n, conv_dim_ + d_inner_]`
2. Split output using pointer arithmetic:
   - First `conv_dim_` columns → QKV for convolution
   - Last `d_inner_` columns → gate/z for GDN step
3. Convolution and activation: `conv4_silu(proj_, past, conv, qkv_)`
4. State update: `gdn_step(qkv_, alpha_, beta_, dt, a, s, z_buf, o_norm, gated_)`
5. Output projection: `lin(wo, gated_, ao_)`

**State Management:**
- `past`: Convolution history `[3 * conv_dim_]` per layer
- `s`: Recurrent state `[v_heads * s_dim * s_dim]` per layer

### 4. Query-Sparse Attention (QSA) Computation

QSA layers use standard attention with KV cache:

**Computation Flow:**
1. Q projection: `lin(wq, xn_, qg_)` → Q with gate
2. Q normalization + rope: `head_norm_rope(qg_, q_norm, q_)` → normalized Q with rotary embeddings
3. K/V storage: `attn_store(B, pos, n)` → compute and store K/V in cache
4. Attention computation:
   - Prompt batch: `attend_batch()` with cuBLAS
   - Single/few tokens: `attend()` kernel
5. Gating: `mul_sigmoid(att_, qg_ + head_dim_)` → apply sigmoid gate
6. Output projection: `lin(wo_attn, att_, ao_)`

**KV Cache Formats:**
- **fp16**: Standard 16-bit floating point (default)
- **q8_0**: Quantized 8-bit with separate scales (opt-in via `--kv q8_0`)

### 5. Layer Type Detection

Layers are classified as GDN or QSA based on the `full_attention_interval` metadata:

```cpp
B.gdn = (il % qsa_interval_) != (qsa_interval_ - 1);
```

Where `qsa_interval_` is typically 4, meaning every 4th layer is QSA and the rest are GDN.

## Geometry Parameters

Qwen4-35B-A3B uses the following geometry (from GGUF metadata):

| Parameter | Value | Description |
|-----------|-------|-------------|
| n_embd | 2048 | Embedding dimension |
| n_layers | 41 | Number of transformer layers |
| hc | 4 | Hyper-connection streams |
| hc_lr | 256 | Low-rank dimension |
| s_dim | 128 | State size (GDN) |
| k_heads | 16 | Key heads (GDN groups) |
| v_heads | 32 | Value heads (GDN time step rank) |
| d_inner | 4096 | Inner dimension (s_dim × v_heads) |
| conv_dim | 5120 | Convolution dimension (derived) |
| n_head | 16 | Attention heads (QSA) |
| n_kv | 2 | Key-value heads (QSA) |
| head_dim | 256 | Head dimension (QSA) |
| n_rot | 64 | Rotary embedding dimension |
| qsa_interval | 4 | Full attention interval |

## Workspace Buffer Management

### GDN Buffers (allocated in assign_scratch())

```cpp
float *proj_ = nullptr;   // Fused output [rows_ * (conv_dim_ + d_inner_)]
float *qkv_ = nullptr;    // Post-convolution QKV [rows_ * conv_dim_]
float *z_buf = nullptr;   // Gate values (offset into proj_)
float *alpha_ = nullptr;  // GDN parameters [rows_ * v_heads_]
float *beta_ = nullptr;   // GDN parameters [rows_ * v_heads_]
float *gated_ = nullptr;  // Pre-projection output [rows_ * d_inner_]
```

### QSA Buffers (allocated in assign_scratch())

```cpp
float *qg_ = nullptr;     // Q with gate (2x for mul_sigmoid)
float *q_ = nullptr;      // Normalized Q
float *kraw_ = nullptr;   // Raw K before normalization
float *k_ = nullptr;      // Normalized K
float *v_ = nullptr;      // V projection
float *att_ = nullptr;    // Attention output
float *score_ = nullptr;  // Attention scores
float *sg_ = nullptr;     // Sigmoid gate values
float *awork_ = nullptr;  // Prompt batch attention workspace
float *q8w_ = nullptr;    // Q8 prompt batch K/V blocks
```

### KV Cache Members (in Block struct)

```cpp
uint16_t* keys = nullptr;    // fp16 cache [max_context * n_kv * head_dim]
uint16_t* vals = nullptr;    // fp16 cache
int8_t*   k_codes  = nullptr; // q8_0 cache codes
uint16_t* k_scales = nullptr; // q8_0 cache scales
int8_t*   v_codes  = nullptr; // q8_0 cache codes
uint16_t* v_scales = nullptr; // q8_0 cache scales
```

## Hyper-Connection Kernels

The port includes specialized Vulkan kernels for hyper-connection computation:

### gr_read_qwen4

Orchestrates existing kernels to implement gr_read for Qwen4's fused tensor layout:

1. **Normalization**: `gr_norm_qwen4()` - RMSNorm with per-stream weights
2. **Down projection**: Uses gemv_bf16 or specialized kernel
3. **SiLU activation**: `gr_silu_qwen4()` - SiLU with division by hc
4. **Gate projection**: Uses gemv_bf16 or specialized kernel
5. **Mean over streams**: Host-side reduction
6. **Inject projection**: Uses gemv_bf16 or specialized kernel

### Parameterized Launchers

Qwen4-specific parameterized launchers accept dimensions as parameters:
- `gr_norm_qwen4_vk.cpp`: Accepts N, HC as parameters
- `gr_silu_qwen4_vk.cpp`: Accepts LR as parameter
- `gr_write_qwen4_vk.cpp`: Accepts N, HC as parameters

This allows the same kernels to work with both Flash-Next (N=2560) and Qwen4 (N=2048).

## Build System Integration

### Source Files Added to CMakeLists.txt

```cmake
set(VK_POLY_ENGINE_SRC
  ${STRATA_ROOT}/src/poly/engine.cpp
  ${STRATA_ROOT}/src/poly/glm5next.cpp
  ${STRATA_ROOT}/src/poly/qwen35.cpp
  ${STRATA_ROOT}/src/poly/qwen4.cpp                    # ← Added
  ${STRATA_ROOT}/src/poly/gemma4.cpp
  ${STRATA_ROOT}/src/poly/deepseek4.cpp
  ${STRATA_ROOT}/src/poly/lfm2moe.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/gr_read_qwen4_vk.cpp    # ← Added
  ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels/gr_norm_qwen4_vk.cpp    # ← Added
  ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels/gr_silu_qwen4_vk.cpp    # ← Added
  ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels/gr_write_qwen4_vk.cpp   # ← Added
  ...
)
```

### Build Commands

```bash
cd /home/bert/anystrata/build-vk
cmake ..
make -j$(nproc) anystrata-gguf-vk
# Binary: build-vk/bin/anystrata-gguf-vk
```

## Testing Status

### Current State

- ✅ **Binary builds successfully** with no errors
- ✅ **All compilation issues resolved**
- ⚠️ **Testing blocked** by incomplete model file (second shard missing from ISTA-DASLab repository)

### Known Limitations

1. **Incomplete Model File**: The ISTA-DASLab Qwen4-35B-A3B-GSQ-RCO-IQ2_S quantization only has the first shard uploaded to Hugging Face
2. **No Image Support**: The `turns()` method is simplified without image/multimodal support
3. **Performance Not Optimized**: Implementation focuses on correctness; performance tuning pending

### Validation Requirements

To validate the implementation, we need:
1. Complete Qwen4-35B-A3B model file (both shards)
2. Test with various prompt lengths
3. Compare outputs against CUDA reference if available
4. Profile performance and optimize as needed

## Performance Characteristics

### Memory Usage

Estimated VRAM usage for Qwen4-35B-A3B:
- **Dense weights**: ~1.1 GB (BF16)
- **Expert weights**: ~14.7 GB (IQ2_S quantization)
- **KV cache**: Depends on context length and format
  - fp16: ~2 * n_layers * max_context * n_kv * head_dim * 2 bytes
  - q8_0: Half of fp16 size

### Compute Characteristics

- **GDN layers**: Recurrent computation, no KV cache needed
- **QSA layers**: Standard attention with KV cache management
- **Hyper-connections**: Additional overhead from multiple streams

## References

- Upstream Strata: `/tmp/strata-upstream/engine/src/core/layer.cpp`
- CUDA gr implementation: `/home/bert/anystrata/src/kernels/cuda/gr.cu`
- Qwen35 reference: `/home/bert/anystrata/src/poly/qwen35.cpp`
- Model file: `/home/bert/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/`

## Conclusion

The Qwen4-35B-A3B port implementation is **complete and building successfully**. The architecture handles the unique requirements of Qwen4 including:
- Fused tensor layout for GDN layers
- Separate tensors for QSA layers
- Hyper-connection computation with multiple streams
- KV cache management for autoregressive generation

The remaining work is testing and validation, which requires obtaining a complete model file.