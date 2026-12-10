# Qwen4 Fused Tensor Split Fix

## The Bug

**Location**: `vulkan/src/poly/kernels/gr_read_qwen4_vk.cpp`, line 96

```cpp
const uint16_t* w_inject = w_down + (hc_dim * s.hc_lr);  // WRONG!
```

This assumes the fused `[hc_dim, hc_lr + hc]` tensor is stored in **row-major** order, but GGUF stores tensors in **column-major** (ne0-fast) order.

## The Reality

From the check script output:
```
blk.0.hc_attn_down_inject.weight  shape=[8192, 260]  type=Q5_K
```

Where:
- `8192 = hc_dim = hc * n_embd = 4 * 2048` (first dimension, fastest in memory)
- `260 = hc_lr + hc = 256 + 4` (second dimension)

In GGUF's column-major layout, the memory is laid out as:
```
For each column j in [0, 260):
    For each row i in [0, 8192):
        data[j * 8192 + i] = tensor[i, j]
```

So the **down** projection (first 256 columns) occupies:
- Bytes `[0, 256 * 8192)` in memory

And the **inject** projection (last 4 columns) occupies:
- Bytes `[256 * 8192, 260 * 8192)` in memory

## The Fix

The offset to the inject section should be `hc_lr * hc_dim`, NOT `hc_dim * hc_lr`... wait, those are the same!

Actually, let me reconsider. The issue is more subtle:

### What the CUDA code does

Looking at `src/kernels/cuda/gr.cu`, the CUDA `gr_read` function takes **separate** pointers:
```cpp
void gr_read(const float* R, const float* w_norm, 
             const uint16_t* w_down,      // Separate down pointer
             const uint16_t* w_up,        // Separate up pointer  
             const uint16_t* w_inject,    // Separate inject pointer
             ...)
```

But Qwen4's `layer_head` passes the **fused** tensor:
```cpp
kernels::gr_read_qwen4(r_, 
                       static_cast<const float*>(B.hc_attn_norm.p), 
                       static_cast<const uint16_t*>(B.hc_attn_down_inject.p),  // FUSED!
                       static_cast<const uint16_t*>(B.hc_attn_up.p),
                       ...)
```

### The real question

How does the **loader** dequantize the fused tensor? Does it:
1. Dequantize into a contiguous `[hc_dim, hc_lr + hc]` row-major buffer? OR
2. Preserve the GGUF column-major layout?

If (1), then our split `w_down + hc_dim * hc_lr` is correct.
If (2), then we need to split differently.

## Investigation Needed

Check how `mat()` loads the tensor in `src/poly/qwen4.cpp`:

```cpp
B.hc_attn_down_inject = mat("hc_attn_down_inject.weight", 
                             geometry_.hc * n_embd_, geometry_.hc_lr + geometry_.hc);
```

The `mat()` function's behavior determines whether our split is correct or not.

## Next Steps

1. Trace the `mat()` function to see how it dequantizes and lays out the data
2. Compare with how CUDA handles the same fused tensor
3. Fix the split logic based on findings

## Temporary Workaround

If we can't determine the layout quickly, we could:
- Load down and inject as **separate tensors** (if they exist separately in the GGUF)
- Or add explicit dequantization with known layout

But first, let's understand what `mat()` does.