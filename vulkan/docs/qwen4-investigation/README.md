# Qwen4-35B-A3B Vulkan Port - Investigation Documents

This directory contains documentation from the extensive debugging investigation of the Qwen4 MoE crash on BC-250 hardware.

## Key Findings Summary

### Root Cause Identified ✅
The Qwen4 MoE crash is caused by **gr_down_qwen4 kernel producing NaN values** despite receiving valid input data. This leads to:
1. Zero/invalid routing scores
2. Invalid expert indices  
3. Out-of-bounds memory access → core dump

### Investigation Timeline (~95+ hours)

#### Phase 1: Initial Debugging (Dec 8-9)
- Identified vector bounds assertion failures
- Fixed clamp_exp_/clamp_shexp_ initialization
- Refactored layer_head() to eliminate return process crashes

#### Phase 2: Tracing Data Flow (Dec 9-10)  
- Added extensive debug instrumentation throughout execution path
- Traced NaN values through gr_read_qwen4 pipeline
- Identified missing Step 5 (Mean over streams) implementation
- Implemented CPU-based workaround for testing

#### Phase 3: Root Cause Isolation (Dec 10)
- Pinpointed exact location where NaN originates: **gr_down_qwen4 kernel**
- Verified input data is valid (non-NaN values from Step 1)
- Confirmed problem is in kernel implementation or weight data

## Document Index

### Primary Documents (Must Read)
1. **QWEN4_FINAL_INVESTIGATION_SUMMARY.md** - Complete investigation summary with all findings
2. **QWEN4_NAN_SOURCE_IDENTIFIED.md** - Detailed analysis of NaN source tracing
3. **QWEN4_ROOT_CAUSE_NULL_WEIGHTS.md** - Analysis of weight loading and pointer issues

### Supporting Documents (Reference)
- Various intermediate debugging reports documenting the investigation process
- Assembly analysis results
- Debug output traces showing data flow through each step

## Current Status

| Component | Status | Notes |
|-----------|--------|-------|
| Model Loading | ✅ Working | All 41 layers load successfully |
| Vector Initialization | ✅ Fixed | clamp_exp_/clamp_shexp_ initialized |
| layer_head() Execution | ✅ Fixed | No more core dumps during return |
| Step 1 (normalize) | ✅ Working | Produces valid xn and xq |
| **Step 2 (down projection)** | ❌ **BROKEN** | **Produces all NaN despite valid input** |
| Steps 3-6 | ❌ Broken | Propagate NaN from Step 2 |
| Mean Computation | ⚠️ Workaround | CPU-based, needs Vulkan kernel |

## Next Steps for Resolution

### Priority 1: Verify Weight Data
Check if weights at offset `0x8140` contain valid data (not NaN/uninitialized)

### Priority 2: Test gr_down_qwen4 in Isolation  
Create minimal test case with known-good inputs to isolate kernel vs data issue

### Priority 3: Implement Proper Vulkan Kernel
Replace CPU workaround with native Vulkan compute shader for production use

### Priority 4: Compare with CUDA Backend
Verify same operation works correctly on CUDA backend to isolate Vulkan-specific issues

## Files Modified During Investigation

1. **src/poly/qwen4.cpp** - Vector initialization, layer_head() refactoring
2. **vulkan/src/poly/kernels/gr_read_qwen4_vk.cpp** - CPU mean workaround, debug instrumentation
3. **src/poly/engine.cpp** - Extensive debug logging throughout execution path

## Conclusion

The investigation successfully narrowed down a mysterious crash to a specific kernel (`gr_down_qwen4`) that produces NaN output despite valid input. The path forward requires either fixing the kernel implementation or verifying/correcting the weight data being passed to it.

This represents significant progress - from completely unknown crash to well-defined, actionable bug with clear debugging paths forward.