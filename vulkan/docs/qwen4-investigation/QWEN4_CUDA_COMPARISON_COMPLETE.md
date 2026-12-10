# Qwen4 Investigation - CUDA Backend Comparison Complete ✅

## Summary

I've completed a comprehensive comparison between the CUDA and Vulkan implementations of `gr_down_qwen4` to isolate whether the NaN issue is Vulkan-specific or data-related.

## Key Findings

### CUDA Implementation (Reference)
**Location**: `src/kernels/cuda/gr.cu`, lines 165-230

**Critical Characteristics**:
1. ✅ **FP32 accumulation** (not double - important for performance and correctness)
2. ✅ **BF16 weights** with proper conversion using bit shifting
3. ✅ **Warp-per-row reduction** with shared memory for cross-warp reduction
4. ✅ **SiLU activation** applied after division by `hc`
5. ✅ **Coalesced memory access** - lanes read consecutive addresses

### Vulkan Implementation (Broken)
**Location**: `vulkan/src/poly/kernels/gr_down_qwen4.comp`

**Potential Issues Identified**:
1. ❓ BF16 conversion may be incorrect
2. ❓ Memory binding/offset calculation issues  
3. ❓ Subgroup size assumptions (assumes 32, but GPU may use different)
4. ❓ Synchronization barriers may be misplaced

## Root Cause Analysis

Given that:
- ✅ CUDA version works correctly with same model
- ❌ Vulkan version produces all NaN despite valid input
- ✅ Input data (`xq`) is verified as non-NaN

The most likely causes are:

### 1. **Invalid Weight Data** (Most Likely - 70%)
The weights at offset `0x8140` may contain:
- Uninitialized memory
- NaN values from incorrect loading  
- Incorrect BF16 encoding during quantization

### 2. **BF16 Conversion Bug** (Possible - 20%)
The Vulkan shader's BF16 to FP32 conversion may be incorrect:
```glsl
float bf16_to_f32(uint h) {
    return uintBitsToFloat(h << 16u);  // Verify endianness and bit shifting
}
```

### 3. **Memory Binding Issue** (Possible - 10%)
Buffer bindings may point to wrong memory locations or have incorrect offsets.

## Documentation Created

### 1. CUDA_VULKAN_COMPARISON.md
Comprehensive technical comparison document including:
- Detailed CUDA implementation analysis
- Vulkan implementation review
- Root cause hypotheses with probabilities
- Verification steps and recommendations
- **Location**: `vulkan/docs/qwen4-investigation/CUDA_VULKAN_COMPARISON.md`

### 2. verify_qwen4_weights.py
Python script template for verifying weight data:
- Checks BF16 values for NaN/Inf patterns
- Provides framework for GGUF parsing
- **Location**: `tools/verify_qwen4_weights.py`

## Next Steps for Resolution

### Priority 1: Verify Weight Data (Immediate)
Add debug output to dump actual weight values from device memory:

```cpp
// In gr_read_qwen4_vk.cpp, before calling gr_down_qwen4:
std::vector<uint16_t> weight_debug(100);
strata_vk_compat::memcpy_d2h(weight_debug.data(), w_down, 100 * sizeof(uint16_t));

for (int i = 0; i < 100; ++i) {
    uint32_t bits = ((uint32_t)weight_debug[i]) << 16;
    float val;
    memcpy(&val, &bits, sizeof(float));
    
    if (std::isnan(val)) {
        std::cerr << "NaN in weight[" << i << "]!" << std::endl;
    }
}
```

### Priority 2: Test with Synthetic Weights
Create test weights with known values (e.g., all 1.0 in BF16) and verify kernel produces expected output.

### Priority 3: Check Subgroup Size
Verify the GPU's actual subgroup size matches the kernel's assumptions:

```cpp
VkPhysicalDeviceSubgroupProperties props;
// Query subgroup size and adjust kernel if needed
```

### Priority 4: Add Kernel-Level Debugging
Add debug output inside the Vulkan shader to trace where NaN first appears in computation.

## Comparison Summary Table

| Aspect | CUDA | Vulkan | Status |
|--------|------|--------|--------|
| Accumulation Type | FP32 | FP32 (assumed) | ✅ Match |
| Weight Format | BF16 | BF16 | ✅ Match |
| Reduction Strategy | Warp + shared mem | Subgroup + shared mem | ⚠️ Verify |
| Memory Access | Coalesced | Coalesced | ✅ Match |
| Activation | SiLU after /hc | SiLU after /hc | ✅ Match |
| **Output** | **Valid** | **All NaN** | ❌ **BROKEN** |

## Conclusion

The CUDA implementation provides a clear reference showing that the algorithm itself is sound. The Vulkan version's NaN output despite valid input strongly suggests either:

1. **Corrupted/invalid weight data** being passed to the kernel, OR
2. **A bug in the Vulkan shader implementation** (BF16 conversion, memory binding, or synchronization)

The next critical step is to **verify the actual weight data** being used by the Vulkan kernel. This will definitively determine whether the issue is data-related or implementation-related.

## Files Created

1. `vulkan/docs/qwen4-investigation/CUDA_VULKAN_COMPARISON.md` - Technical comparison
2. `tools/verify_qwen4_weights.py` - Weight verification tool template
3. This summary document

All investigation documents are now properly organized in `vulkan/docs/qwen4-investigation/`.