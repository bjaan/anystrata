# Phase 4 Status - Blocked on Kernel Adaptation

## Current Situation

We've discovered that while Vulkan kernels exist for most of the gr_read operations, **they are hardcoded for Flash-Next's geometry** (n_embd=2560, hc_lr=320, hc=4) and won't work for Qwen4-35B-A3B (n_embd=2048, hc_lr=256, hc=4).

### Existing Vulkan Kernels

✅ **gr_norm.comp** - RMSNorm per stream
- Hardcoded: N=2560, HC=4
- Needs: Parameterization for Qwen4's dimensions

✅ **gr_silu.comp** - SiLU activation  
- Hardcoded: LR=320, HC=4
- Needs: Parameterization for hc_lr=256

✅ **gr_write.comp** - Write back to residual
- Hardcoded: N=2560, HC=4
- Needs: Parameterization

✅ **gemv_bf16.comp** - BF16 GEMV
- Generic (takes dimensions as parameters)
- ✅ Can be reused as-is

### The Problem

The existing kernels have hardcoded constants:
```glsl
// gr_silu.comp
constexpr int64_t LR = 320;  // Flash-Next's low-rank width
constexpr int64_t HC = 4;    // hyper-connection streams
```

Qwen4-35B-A3B uses different values:
- n_embd: 2048 (vs 2560)
- hc_lr: 256 (vs 320)
- hc: 4 (same)

## Options

### Option A: Parameterize Existing Kernels (RECOMMENDED)

Modify the existing `.comp` files to accept dimensions as push constants instead of hardcoding them.

**Changes needed:**
1. Update `gr_norm.comp` to take N, HC as parameters
2. Update `gr_silu.comp` to take LR, HC as parameters  
3. Update `gr_write.comp` to take N, HC as parameters
4. Update corresponding `_vk.cpp` launchers

**Estimated time:** 3-4 hours

**Advantages:**
- Reuses existing, tested shader logic
- Makes kernels reusable for future models
- Clean separation of concerns

**Disadvantages:**
- Requires modifying existing files
- Need to test that Flash-Next still works

### Option B: Create Qwen4-Specific Kernels

Create new `.comp` files with Qwen4's dimensions hardcoded.

**Files to create:**
- `gr_norm_qwen4.comp`
- `gr_silu_qwen4.comp`  
- `gr_write_qwen4.comp`

**Estimated time:** 2-3 hours (copy-paste-modify)

**Advantages:**
- Doesn't touch existing code
- Faster to implement

**Disadvantages:**
- Code duplication
- Harder to maintain
- Doesn't scale to other models

### Option C: Hybrid Approach

Keep existing kernels for Flash-Next, create new ones for Qwen4, use runtime dispatch.

**Estimated time:** 4-5 hours

## Recommendation: Option A (Parameterize)

Option A is the cleanest long-term solution. The changes are straightforward:

### Example: gr_silu.comp

**Before:**
```glsl
layout(push_constant) uniform PC { uint T; uint pad_; } pc;
constexpr int64_t LR = 320;
constexpr int64_t HC = 4;
```

**After:**
```glsl
layout(push_constant) uniform PC { 
    uint T; 
    uint LR;  // Parameterized
    uint HC;  // Parameterized
    uint pad_; 
} pc;
```

### Example: gr_silu_vk.cpp launcher

**Before:**
```cpp
constexpr int64_t LR = 320;
const int64_t n = T * LR;
```

**After:**
```cpp
// LR comes from geometry or parameter
const int64_t LR = /* from caller */;
const int64_t n = T * LR;
```

## Implementation Plan

1. **Update gr_norm.comp** (1 hour)
   - Add N, HC to push constants
   - Update launcher to pass values

2. **Update gr_silu.comp** (1 hour)
   - Add LR, HC to push constants
   - Update launcher to pass values

3. **Update gr_write.comp** (1 hour)
   - Add N, HC to push constants
   - Update launcher to pass values

4. **Test with Flash-Next** (30 min)
   - Verify existing models still work
   - Run parity tests

5. **Test with Qwen4** (30 min)
   - Verify new dimensions work
   - Integrate with gr_read_qwen4

**Total: ~4 hours**

## Current gr_read_qwen4_vk.cpp Status

The orchestration logic is written but won't compile/link because:
1. `gr_silu` signature mismatch (expects hardcoded LR=320)
2. `gemv_bf16` signature needs verification
3. Missing intermediate FP32 buffer for lq

## Next Steps

1. Decide on approach (A, B, or C)
2. Implement kernel parameterization
3. Fix gr_read_qwen4_vk.cpp to use correct signatures
4. Test end-to-end

## Alternative: Defer Phase 4

Given the complexity discovered, we could:
1. Complete Phases 5-7 with a simpler test model first
2. Return to Phase 4 after validating the overall architecture
3. Use Qwen3.6 (which already works) to validate the integration

This would let us make progress on other parts while the kernel adaptation is planned more carefully.