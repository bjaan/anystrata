# Qwen4-35B-A3B Port - Phase 4 Status Update

## Executive Summary

We've completed Phases 1-3 successfully, but **Phase 4 (Vulkan kernel porting) is blocked** by a discovery: the existing Vulkan kernels are hardcoded for Flash-Next's geometry and won't work with Qwen4-35B-A3B without modification.

## What We've Accomplished ✅

### Phase 1: Architecture Analysis ✅
- Analyzed upstream Strata's unified core
- Identified hyper-connection computation pattern
- **Deliverable**: `PHASE1_ANALYSIS_COMPLETE.md`

### Phase 2: Integration Strategy ✅
- Designed hybrid approach (keep existing models, add Qwen4 path)
- Created architecture diagram and migration plan
- **Deliverable**: `PHASE2_INTEGRATION_STRATEGY.md`

### Phase 3: Tensor Loading Infrastructure ✅
- Created `Qwen4Layer` structure with fused tensor support
- Implemented tensor loading from WeightTable API
- Discovered and handled ISTA-DASLab's fused tensor layout
- **Code compiles successfully** ✅
- **Deliverables**: 
  - `src/core/qwen4_layer.hpp` and `.cpp`
  - `include/strata/core/qwen4_layer.hpp`
  - `PHASE3_FUSED_TENSOR_COMPLETE.md`

### Phase 4: Kernel Porting ⚠️ BLOCKED
- Discovered existing kernels are hardcoded for Flash-Next
- Created orchestration logic (`gr_read_qwen4_vk.cpp`)
- Identified need to parameterize existing kernels
- **Deliverables**: 
  - `vulkan/src/poly/kernels/gr_read_qwen4_vk.cpp` (needs fixes)
  - `include/strata/kernels/gr_qwen4.hpp`
  - `PHASE4_IMPLEMENTATION_PLAN.md`
  - `PHASE4_STATUS_BLOCKED.md`

## The Blocker

### Problem Statement

The ISTA-DASLab Qwen4-35B-A3B model uses different dimensions than Flash-Next:

| Parameter | Flash-Next | Qwen4-35B-A3B |
|-----------|------------|---------------|
| n_embd    | 2560       | 2048          |
| hc_lr     | 320        | 256           |
| hc        | 4          | 4             |

The existing Vulkan kernels have these values **hardcoded**:
```glsl
// gr_silu.comp
constexpr int64_t LR = 320;  // Won't work for Qwen4's 256!
constexpr int64_t HC = 4;
```

### Why This Matters

We can't just call the existing kernels with Qwen4's dimensions because:
1. The GLSL shaders have compile-time constants
2. The C++ launchers also hardcode these values
3. Changing them would break Flash-Next support

## Solutions

### Option A: Parameterize Existing Kernels (RECOMMENDED)

Modify the existing `.comp` files to accept dimensions as push constants.

**Changes:**
1. Update `gr_norm.comp`, `gr_silu.comp`, `gr_write.comp`
2. Add dimension parameters to push constant blocks
3. Update C++ launchers to pass values from geometry

**Time:** ~4 hours  
**Risk:** Low (well-understood change)  
**Benefit:** Clean, reusable solution

### Option B: Create Qwen4-Specific Kernels

Copy existing kernels and hardcode Qwen4's dimensions.

**Time:** ~2-3 hours  
**Risk:** Medium (code duplication)  
**Benefit:** Faster, doesn't touch existing code

### Option C: Defer Phase 4

Complete Phases 5-7 first using Qwen3.6 (which already works), then return to Phase 4.

**Time:** N/A (deferred)  
**Risk:** Low  
**Benefit:** Makes progress on other parts while planning kernel work

## Recommendation

**Proceed with Option A** (parameterize existing kernels) because:
1. It's the cleanest long-term solution
2. Makes kernels reusable for future models
3. The change is well-understood and low-risk
4. We can test Flash-Next compatibility immediately

## Current State of Files

### Completed ✅
- `src/core/qwen4_layer.hpp` - Fused tensor structure
- `src/core/qwen4_layer.cpp` - Tensor loading (compiles)
- `include/strata/core/qwen4_layer.hpp` - Header copy

### In Progress ⚠️
- `vulkan/src/poly/kernels/gr_read_qwen4_vk.cpp` - Orchestration logic written but needs signature fixes
- `include/strata/kernels/gr_qwen4.hpp` - Header created

### Blocked 🔴
- Vulkan kernel parameterization (gr_norm, gr_silu, gr_write)

## Next Steps

1. **Decide on approach** (A, B, or C)
2. **If Option A**: Parameterize the three kernels (~4 hours)
3. **Fix gr_read_qwen4_vk.cpp** to use correct signatures
4. **Test** with both Flash-Next and Qwen4
5. **Proceed to Phase 5** (engine integration)

## Timeline Estimate

- **Option A**: 4 hours (kernels) + 2 hours (integration) = 6 hours total
- **Option B**: 2-3 hours (kernels) + 2 hours (integration) = 4-5 hours total
- **Option C**: Defer Phase 4, complete Phases 5-7 first

## Conclusion

The tensor loading infrastructure is solid and compiles successfully. The blocker is a straightforward kernel parameterization task that's well-understood but requires careful testing to ensure Flash-Next compatibility.

**Recommended path forward**: Option A (parameterize kernels), estimated 6 hours total to complete Phase 4 and integrate with the engine.

Would you like me to:
1. Proceed with Option A (parameterize kernels)?
2. Try Option B (create Qwen4-specific kernels)?
3. Defer Phase 4 and work on Phases 5-7 first?