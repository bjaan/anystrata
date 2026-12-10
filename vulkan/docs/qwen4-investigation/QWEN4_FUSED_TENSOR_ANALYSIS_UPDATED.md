# Qwen4 Fused Tensor Analysis - Updated Understanding

## Key Finding from upload() Function

The `upload()` function in `src/poly/engine.cpp` (line 1094) dequantizes tensors and has this shape check:

```cpp
const uint64_t rest = t->elements() / std::max<uint64_t>(t->shape[0], 1);
if ((int64_t) t->shape[0] != n_in || (int64_t) rest != n_out)
    throw std::runtime_error(...);
```

For the fused tensor `hc_attn_down_inject.weight` with GGUF shape `[8192, 260]`:
- `t->shape[0] = 8192` (hc_dim)  
- `t->elements() = 8192 * 260 = 2,129,920`
- `rest = 2,129,920 / 8192 = 260` (hc_lr + hc)

The function is called as:
```cpp
B.hc_attn_down_inject = mat("hc_attn_down_inject.weight", 
                             geometry_.hc * n_embd_,    // n_in = 8192
                             geometry_.hc_lr + geometry_.hc);  // n_out = 260
```

So it expects the dequantized tensor to be `[8192, 260]` in **row-major** order.

## What This Means

If `upload()` dequantizes into row-major `[n_in, n_out]` = `[8192, 260]`, then:
- Memory layout: `data[row * 260 + col]` for row in [0, 8192), col in [0, 260)
- **Down projection** (first 256 columns): columns [0, 256)
- **Inject projection** (last 4 columns): columns [256, 260)

To split this in row-major format:
- `w_down` starts at offset 0
- `w_inject` starts at offset... **this is tricky!**

In row-major `[8192, 260]`, the inject columns are NOT contiguous! They're interleaved with the down columns every 260 elements.

## The Real Bug

Our current split assumes:
```cpp
const uint16_t* w_inject = w_down + (hc_dim * s.hc_lr);  // Offset by hc_dim * hc_lr
```

This would be correct if the tensor were stored as `[hc_lr + hc, hc_dim]` in row-major (i.e., transposed), where:
- First 256 rows are down
- Last 4 rows are inject
- Each row is 8192 elements long

But the actual layout is `[8192, 260]` row-major, which means we CAN'T simply split by pointer arithmetic!

## Two Possible Solutions

### Solution 1: Transpose During Load
Modify the loader to transpose the tensor during dequantization, storing it as `[260, 8192]` instead of `[8192, 260]`. Then our split would work.

### Solution 2: Strided Access in Kernel  
Modify `gr_down_qwen4` and `gr_inject_qwen4` to use strided access patterns that account for the interleaved layout.

## Next Steps

1. Verify what layout `upload()` actually produces (check if it transposes or not)
2. Compare with how CUDA handles this (CUDA takes separate pointers, so maybe Qwen4 should too?)
3. Implement the fix based on findings

## Alternative: Check if Separate Tensors Exist

Maybe the GGUF file has separate `hc_attn_down.weight` and `hc_attn_inject.weight` tensors that we should load instead of the fused one?