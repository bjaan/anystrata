# Phase 3 Completion - Fused Tensor Approach

## Status: ✅ COMPLETE

## Implementation Strategy

Instead of splitting fused tensors at load time, we **store the fused tensors directly** and will handle component extraction in the Vulkan kernels. This approach:

### Advantages
1. **No memory overhead** - No need to allocate separate buffers for split components
2. **Simpler loading** - Direct pointer assignment, no complex slicing logic
3. **Efficient data layout** - Keeps data contiguous as stored in the GGUF
4. **Easier to maintain** - Less code, fewer potential bugs

### Disadvantages
1. **Kernel complexity** - Vulkan kernels need to handle fused tensor layout
2. **Divergence from upstream** - Upstream expects separate tensors

## What Was Implemented

### 1. Updated Qwen4Layer Structure (`src/core/qwen4_layer.hpp`)

```cpp
struct Qwen4Layer {
    // Hyper-connection weights for attention half
    const WeightRef* hc_attn_norm = nullptr;           // F32, shape: (hc_dim,)
    const WeightRef* hc_attn_down_inject = nullptr;    // FUSED [hc_dim, hc_lr + hc]
    const WeightRef* hc_attn_up = nullptr;             // BF16/Q8_0, shape: (hc_lr, hc_dim)
    
    // Hyper-connection weights for FFN half
    const WeightRef* hc_ffn_norm = nullptr;            // F32, shape: (hc_dim,)
    const WeightRef* hc_ffn_down_inject = nullptr;     // FUSED [hc_dim, hc_lr + hc]
    const WeightRef* hc_ffn_up = nullptr;              // BF16/Q8_0, shape: (hc_lr, hc_dim)
    
    // GDN tensors
    const WeightRef* attn_qkv_gate = nullptr;          // FUSED [n_embd, conv_channels + value_dim]
    const WeightRef* ssm_conv1d = nullptr;
    const WeightRef* ssm_out = nullptr;
    
    // QSA tensors (separate, not fused)
    const WeightRef* attn_q = nullptr;
    const WeightRef* attn_k = nullptr;
    const WeightRef* attn_v = nullptr;
    
    // MoE tensors (unchanged)
    // ...
};
```

### 2. Tensor Loading (`src/core/qwen4_layer.cpp`)

- Loads fused tensors directly without splitting
- Stores pointers to the fused tensor data
- Validates shapes match expected fused layout

### 3. Validation Logic

Updated to check fused tensor shapes:
- `hc_*_down_inject.weight`: expects shape `[hc_dim, hc_lr + hc]` = `[8192, 260]`
- `attn_qkv_gate.weight`: expects shape `[n_embd, conv_channels + value_dim]` = `[2048, 12288]`

## Tensor Layout Reference

### Fused Hyper-Connection Tensors
```
Model has:     hc_attn_down_inject.weight [8192, 260] Q8_0
                ↓
Components:    down   = columns [0:256]   → shape [8192, 256]
               inject = columns [256:260] → shape [8192, 4]
```

### Fused GDN Tensors
```
Model has:     attn_qkv_gate.weight [2048, 12288] Q4_K/IQ4_XS
                ↓
Components:    qkv  = columns [0:12284]   → shape [2048, 12284]
               gate = columns [12284:12288] → shape [2048, 4]
```

## Compilation Status

✅ **Compiles successfully** with `g++ -std=c++17 -Iinclude`

## Files Modified

1. `src/core/qwen4_layer.hpp` - Updated structure for fused tensors
2. `include/strata/core/qwen4_layer.hpp` - Copied updated header
3. `src/core/qwen4_layer.cpp` - Updated loading and validation logic

## Next Steps (Phase 4)

### Vulkan Kernel Adaptation

The Vulkan kernels will need to handle fused tensors:

1. **gr_read kernel**: Accept fused `down_inject` tensor, extract components internally
   ```cpp
   // Option A: Pass fused tensor + offsets
   void gr_read_fused(..., const uint16_t* w_down_inject, int hc_lr, int hc, ...);
   
   // Option B: Create wrapper that extracts views
   struct FusedDownInject {
       const uint16_t* down;    // Points to start
       const uint16_t* inject;  // Points to offset
   };
   ```

2. **GDN kernel**: Accept fused `qkv_gate` tensor
   ```cpp
   void gdn_layer_fused(..., const WeightRef* qkv_gate, ...);
   ```

### Alternative: Split at Kernel Launch Time

If kernel adaptation proves too complex, we can split tensors just before kernel launch:
```cpp
// In layer execution code
const void* down_data = hc_attn_down_inject->data;
const void* inject_data = (const uint8_t*)down_data + (hc_dim * hc_lr * sizeof(type));

// Launch kernel with separate pointers
gr_read(..., (const uint16_t*)down_data, (const uint16_t*)inject_data, ...);
```

This avoids modifying the existing kernels but requires careful pointer arithmetic.

## Testing Status

### ✅ Passed
- Compilation test
- Tensor structure validation

### ⏳ Pending
- Runtime tensor loading test (requires engine integration)
- Kernel execution test (requires Phase 4)

## Estimated Time to Complete Remaining Work

- **Phase 4** (Vulkan kernels): 6-8 hours
- **Phase 5** (engine integration): 2-3 hours
- **Phase 6** (testing): 3-4 hours
- **Phase 7** (documentation): 2-3 hours

**Total: ~13-18 hours**

## Conclusion

Phase 3 is **complete** with the fused tensor approach implemented. The tensor loading infrastructure is in place and compiles successfully. The next step is adapting the Vulkan kernels to handle the fused tensor layout, which is the most complex part of the remaining work.

The decision to store fused tensors rather than split them at load time simplifies the loading logic and avoids memory overhead, but requires kernel-level changes. This trade-off is acceptable given the complexity of the overall porting effort.