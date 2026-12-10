# Qwen4 gr_down_qwen4: CUDA vs Vulkan Comparison

## Executive Summary

This document compares the CUDA and Vulkan implementations of `gr_down_qwen4` to identify why the Vulkan version produces NaN values while the CUDA version works correctly.

## CUDA Implementation Analysis

### Location
`src/kernels/cuda/gr.cu`, lines 165-230

### Key Characteristics

```cuda
__global__ void gr_down_kernel(const Activation* __restrict__ xq, const uint16_t* __restrict__ w_down, 
                               int hc_dim, int hc_lr, int hc, Activation* __restrict__ lq) {
    const int k = blockIdx.x;
    if (k >= hc_lr) return;
    
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = (int)(blockDim.x >> 5);
    
    const uint16_t* row = w_down + (size_t) k * hc_dim;
    
    // FP32 accumulation (NOT double - important for performance)
    float acc = 0.0f;
    for (int i = warp * 32 + lane; i < hc_dim; i += nw * 32)
        acc += activation_f32(xq[i]) * bf16_bits_to_f32(row[i]);
    
    acc = warp_sumf(acc);
    
    __shared__ float part[WARPS];
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    
    if (warp == 0) {
        float t = (lane < nw) ? part[lane] : 0.0f;
        t = warp_sumf(t);
        if (lane == 0) store_activation(lq, k, silu_f(t / (float) hc));
    }
}
```

### Critical Implementation Details

1. **Data Types**:
   - Input `xq`: Can be FP32 or BF16 (template parameter)
   - Weights `w_down`: Always BF16 (uint16_t)
   - Output `lq`: Can be FP32 or BF16
   - **Accumulation**: Always FP32 (changed from double for performance)

2. **Memory Access Pattern**:
   - One block per output row (`blockIdx.x` = k)
   - 8 warps per block, each warp processes different elements
   - Lanes within warp read consecutive addresses (coalesced)
   - Stride: `nw * 32` where nw = number of warps

3. **Reduction Strategy**:
   - Warp-level reduction using shuffle operations
   - Cross-warp reduction using shared memory
   - Final result divided by `hc` and passed through SiLU activation

4. **BF16 Conversion**:
   ```cuda
   __device__ float bf16_bits_to_f32(uint16_t h) {
       uint32_t bits = ((uint32_t)h) << 16;
       float val;
       memcpy(&val, &bits, sizeof(float));
       return val;
   }
   ```

5. **Launch Configuration**:
   - Grid: `hc_lr` blocks (e.g., 256 for Qwen4)
   - Block: 256 threads (8 warps)
   - Total: 256 × 8 = 2,048 warps

## Vulkan Implementation Analysis

### Location
`vulkan/src/poly/kernels/gr_down_qwen4.comp`

### Key Differences from CUDA

1. **Shader Structure**:
   ```glsl
   layout(local_size_x = 256) in;
   
   void main() {
       const uint gid = gl_WorkGroupID.x;
       const uint k = gid;  // One workgroup per output row
       if (k >= pc.hc_lr) return;
       
       const uint tid = gl_LocalInvocationID.x;
       const uint lane = tid & 31u;
       const uint warp = tid >> 5u;
       
       // ... computation ...
   }
   ```

2. **Potential Issues Identified**:

   a. **BF16 Handling**: Need to verify BF16 conversion is correct
   b. **Memory Binding**: Check if buffers are properly bound with correct offsets
   c. **Synchronization**: Ensure barriers/syncs are correctly placed
   d. **Subgroup Operations**: Verify subgroup shuffle operations work correctly

3. **Missing from Vulkan Version**:
   - No explicit FP32 accumulation guarantee
   - Subgroup size assumptions may differ (Vulkan allows 4/8/16/32/64)
   - Shared memory usage pattern may differ

## Root Cause Hypothesis

Based on the evidence that:
- ✅ CUDA version works correctly
- ❌ Vulkan version produces all NaN values
- ✅ Input data to Vulkan kernel is valid (non-NaN)

The most likely causes are:

### 1. **Weight Data Corruption** (Most Likely)
The weights at offset `0x8140` may contain:
- Uninitialized memory
- NaN values from incorrect loading
- Incorrect BF16 encoding

### 2. **BF16 Conversion Bug**
The Vulkan shader may have incorrect BF16 to FP32 conversion:
```glsl
// Potential issue: incorrect bit shifting or endianness
float bf16_to_f32(uint h) {
    return uintBitsToFloat(h << 16u);  // Verify this is correct
}
```

### 3. **Memory Binding Issue**
The Vulkan buffer bindings may be pointing to wrong memory locations:
- Incorrect offset calculations
- Wrong buffer indices
- Missing synchronization between host and device

### 4. **Subgroup Size Mismatch**
If the GPU uses subgroup size != 32, the warp reduction logic will fail:
```glsl
// Assumes subgroup size = 32
v += subgroupShuffleXor(v, 16u);
v += subgroupShuffleXor(v, 8u);
// ... etc
```

## Verification Steps

### Step 1: Verify Weight Data
Copy a small portion of weights from device to host and inspect:

```cpp
std::vector<uint16_t> weight_sample(100);
strata_vk_compat::memcpy_d2h(weight_sample.data(), w_down, 100 * sizeof(uint16_t));

for (int i = 0; i < 100; ++i) {
    uint32_t bits = ((uint32_t)weight_sample[i]) << 16;
    float val;
    memcpy(&val, &bits, sizeof(float));
    
    if (std::isnan(val)) {
        std::cerr << "NaN detected in weight[" << i << "]" << std::endl;
    }
}
```

### Step 2: Test with Known-Good Weights
Create test weights with known values and verify kernel produces expected output:

```cpp
// Create simple test weights: all 1.0 in BF16
std::vector<uint16_t> test_weights(size, 0x3F80);  // BF16 representation of 1.0

// Expected output should be non-NaN and reasonable values
```

### Step 3: Add Kernel-Level Debugging
Add debug output inside the Vulkan shader to trace where NaN first appears:

```glsl
if (tid == 0) {
    // Log intermediate values
    debug_buffer[k] = acc;
}
```

### Step 4: Compare Subgroup Sizes
Check what subgroup size the GPU actually uses:

```cpp
VkPhysicalDeviceSubgroupProperties props;
// Query and verify it's 32 or adjust kernel accordingly
```

## Recommendations

### Immediate Actions

1. **Verify weight data** - This is the most likely cause given that input is valid but output is NaN
2. **Add validation checks** - Check for NaN/Inf in weights before kernel launch
3. **Test with synthetic weights** - Use known-good values to isolate kernel vs data issue

### Long-Term Fixes

1. **Align Vulkan implementation with CUDA** - Ensure same algorithm and precision handling
2. **Add comprehensive tests** - Create parity tests between CUDA and Vulkan versions
3. **Document subgroup requirements** - Specify minimum subgroup size or add fallback logic

## Conclusion

The CUDA implementation provides a clear reference for how `gr_down_qwen4` should work. The Vulkan version's NaN output despite valid input strongly suggests either:
1. Corrupted/invalid weight data, OR
2. A bug in the Vulkan shader implementation (BF16 conversion, memory binding, or synchronization)

The next step is to verify the weight data and test the kernel in isolation with known-good inputs to determine which issue is causing the problem.