# Qwen4 NaN Bug - ROOT CAUSE FOUND! 🎯🎯🎯

## The Actual Bug

**We're passing Q8_0 quantized weights to a kernel that expects BF16!**

### Evidence

1. **Fused tensor type**: Q8_0 (from check script output)
   ```
   blk.0.hc_attn_down_inject.weight  shape=[8192, 260]  type=Q8_0
   ```

2. **Upload behavior with kAnyMat**: When `want == kAnyMat` and the type is supported by `native_mmvq`, the upload function sets `as_is = true` and copies data **directly without dequantization** (line 1153 in engine.cpp):
   ```cpp
   const bool as_is = !fix && (... || (want == kAnyMat && kernels::native_mmvq_supported((int) t->type)));
   // ...
   if (as_is) {
       h2d(d.p, home(*t).data(*t), bytes);  // Direct copy, NO dequantization!
       return d;
   }
   ```

3. **Q8_0 IS supported**: The Vulkan `native_mmvq` function supports type 8 (Q8_0), so `as_is = true` for our fused tensor.

4. **Kernel expects BF16**: Our `gr_down_qwen4.comp` kernel reads weights as BF16:
   ```glsl
   float bf16_to_f32(uint h) {
       return uintBitsToFloat(h << 16u);
   }
   // ...
   acc += activation_f32(xq[i]) * bf16_bits_to_f32(row[i]);
   ```

### The Mismatch

- **Data on device**: Q8_0 quantized (34 bytes per 32-element block)
- **Kernel expects**: BF16 (2 bytes per element)
- **Result**: Kernel interprets Q8_0 bytes as BF16 → garbage values → NaN!

## Why CUDA Works

The CUDA path likely either:
1. Dequantizes before passing to kernels, OR
2. Uses different kernels that understand Q8_0 format, OR  
3. Has separate handling for quantized hyper-connection weights

## The Fix

We need to ensure the fused tensor is **dequantized to BF16** before being passed to `gr_read_qwen4`. There are several approaches:

### Option 1: Force Dequantization in Upload
Change the `want` parameter from `kAnyMat` to `kF32` or `kBF16` when loading the fused tensor:

```cpp
// In src/poly/qwen4.cpp, change:
B.hc_attn_down_inject = mat("hc_attn_down_inject.weight", 
                             geometry_.hc * n_embd_, geometry_.hc_lr + geometry_.hc);

// To explicitly request dequantization:
B.hc_attn_down_inject = upload(tensor(il, "hc_attn_down_inject.weight"), 
                                blk(il, "hc_attn_down_inject.weight"),
                                geometry_.hc * n_embd_, geometry_.hc_lr + geometry_.hc, 
                                kBF16);  // Force BF16 dequantization
```

### Option 2: Dequantize in gr_read_qwen4
Add dequantization logic inside `gr_read_qwen4_vk.cpp` before using the weights.

### Option 3: Use Q8_0-Aware Kernels
Modify `gr_down_qwen4.comp` to handle Q8_0 quantized input directly (more complex).

## Recommended Fix: Option 1

Option 1 is simplest and most aligned with how other tensors are handled. We just need to ensure the fused tensor is dequantized to BF16 during load.

## Implementation Steps

1. Modify `src/poly/qwen4.cpp` to use explicit dequantization for fused tensors
2. Rebuild and test
3. Verify NaN issue is resolved
4. Check performance impact (dequantization adds overhead but should be acceptable for these small tensors)

## Additional Notes

This also explains why:
- The raw GGUF file is clean (it's Q8_0, not corrupted)
- Our device-side scan found "NaN" (we were reading Q8_0 bytes as BF16)
- CUDA works (it handles the quantization correctly somewhere in its path)

The split logic itself IS correct - we just need the right data format!