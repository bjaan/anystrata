# Qwen4 Fused Tensor - Complete Understanding & Fix Strategy

## Confirmed Facts

1. **GGUF Layout**: The fused tensor `hc_*_down_inject.weight` has shape `[8192, 260]` in the GGUF file
   - 8192 = hc_dim = hc * n_embd = 4 * 2048
   - 260 = hc_lr + hc = 256 + 4

2. **CUDA Approach**: The CUDA path also stores the fused tensor and lets kernels handle extraction:
   ```cpp
   // Store the fused tensor - kernels will handle extracting components
   hc_attn_down_inject = down_inject;
   ```

3. **Upload Function**: The `upload()` function dequantizes with shape check expecting `[n_in, n_out]` = `[8192, 260]`

## The Core Question

**What layout does `upload()` produce after dequantization?**

Option A: Row-major `[8192, 260]` - data[row * 260 + col]
Option B: Column-major preserved - data[col * 8192 + row]  
Option C: Transposed to `[260, 8192]` row-major

## Our Current Split Logic

```cpp
const uint16_t* w_down = w_down_inject;
const uint16_t* w_inject = w_down + (hc_dim * s.hc_lr);  // + 8192 * 256
```

This assumes:
- Down projection occupies first `hc_dim * hc_lr` elements
- Inject projection occupies next `hc_dim * hc` elements
- Total: `hc_dim * (hc_lr + hc)` = `8192 * 260` ✓

This would be correct if the tensor is stored as `[hc_lr + hc, hc_dim]` in row-major (transposed from GGUF shape).

## Investigation Needed

Add debug output to check the actual memory layout after upload:

```cpp
// In gr_read_qwen4_vk.cpp, after receiving w_down_inject:
std::cerr << "[GR_READ_QWEN4] Fused tensor pointer: " << (void*)w_down_inject << std::endl;
std::cerr << "[GR_READ_QWEN4] Expected size: " << (hc_dim * (s.hc_lr + s.hc)) << " elements" << std::endl;

// Check first few values to infer layout
const uint16_t* data = w_down_inject;
std::cerr << "[GR_READ_QWEN4] First 10 BF16 values: ";
for (int i = 0; i < 10; ++i) {
    std::cerr << std::hex << data[i] << " ";
}
std::cerr << std::dec << std::endl;
```

Then compare with what we'd expect for each layout option.

## Alternative Approach: Check CUDA Kernel Implementation

Look at how CUDA's `gr_down_kernel` and related kernels index into the weights. If they use strided access patterns, that tells us the expected layout.

## Recommended Next Steps

1. **Add layout detection debug output** (as above)
2. **Check CUDA kernel indexing patterns** in `src/kernels/cuda/gr.cu`
3. **Determine correct split offset** based on findings
4. **Fix the split logic** in `gr_read_qwen4_vk.cpp`
5. **Test and verify** NaN issue is resolved

## Temporary Workaround Idea

If we can't determine the layout quickly, we could:
- Load the tensor as-is (fused)
- Pass it directly to kernels that know how to handle the fused layout
- Modify `gr_down_qwen4` and `gr_inject_qwen4` to accept the fused pointer and extract internally

But this requires understanding the exact layout first.