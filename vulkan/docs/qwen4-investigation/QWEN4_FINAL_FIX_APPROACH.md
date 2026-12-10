# Qwen4 Fix - Final Approach: Modify Kernel for F32 Input

## Decision

Given that:
1. Our `kF32` fix successfully dequantizes Q8_0 → F32 ✓
2. CUDA kernel expects BF16, but we can't easily get BF16 from the upload API
3. The tensors are small (~4MB in F32 vs ~2MB in BF16)
4. Performance impact of F32 vs BF16 is minimal for these operations

**We'll modify the Vulkan kernel to accept F32 weights instead of BF16.**

## Implementation Plan

### Step 1: Update gr_down_qwen4.comp
Change from reading BF16 to reading F32:

```glsl
// Before (BF16):
layout(std430, binding = 1) readonly buffer WDOWN { uint v[]; } bwd;
float bf16_to_f32(uint h) { return uintBitsToFloat(h << 16u); }
acc += activation_f32(xq[i]) * bf16_bits_to_f32(row[i]);

// After (F32):
layout(std430, binding = 1) readonly buffer WDOWN { float v[]; } bwd;
acc += activation_f32(xq[i]) * bwd.v[row_offset + i];
```

### Step 2: Update gr_inject_qwen4.comp similarly
Same change for the inject projection kernel.

### Step 3: Rebuild and Test
Verify that:
- No more NaN in output
- Routing scores are valid
- Inference completes without crashing

## Alternative Considered

We could add explicit BF16 conversion in `gr_read_qwen4_vk.cpp`:
```cpp
// Copy F32 to host, convert to BF16, copy back to device
std::vector<float> f32_data(total_elements);
cudaMemcpy(f32_data.data(), w_down_inject, total_bytes, cudaMemcpyDeviceToHost);
std::vector<uint16_t> bf16_data(total_elements);
// Convert...
cudaMemcpy(bf16_data.data(), ..., cudaMemcpyHostToDevice);
```

But this adds complexity and an extra round-trip. Modifying the kernel is cleaner.

## Next Steps

1. Modify `vulkan/src/poly/kernels/gr_down_qwen4.comp` for F32 input
2. Modify `vulkan/src/poly/kernels/gr_inject_qwen4.comp` similarly  
3. Rebuild Vulkan shaders
4. Test end-to-end inference
5. Verify NaN issue is resolved

This approach trades a small amount of memory bandwidth for much simpler code and avoids the BF16 conversion complexity entirely.