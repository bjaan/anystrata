# Q4Lite Porting Project - Phase 1 Complete

## Executive Summary

Phase 1 (Analysis & Design) is **COMPLETE**. We have thoroughly analyzed the upstream q4lite CUDA kernels and documented all necessary mappings for porting to Vulkan on the BC-250.

## Key Discoveries

### 1. Subgroup Size Mismatch ⚠️

**Critical Finding:** BC-250 has **64-thread subgroups**, not 32 like CUDA warps!

This affects:
- All reduction operations (`__shfl_xor_sync` → `subgroupShuffleXor`)
- Workgroup sizing strategies
- Memory access patterns
- Performance characteristics

**Impact:** One extra iteration needed in all reductions (offsets: 32, 16, 8, 4, 2, 1 instead of 16, 8, 4, 2, 1)

### 2. No Hardware DP4A Support ⚠️

**Critical Finding:** BC-250 does NOT support hardware integer dot product operations!

All `integerDotProduct*Accelerated` flags are **false**.

**Impact:** Must use software DP4A implementation (slower but functional):
```glsl
int q4_dp4a_software(int a, int b, int c) {
    int r = c;
    r += int(int8_t(a)) * int(int8_t(b));
    r += int(int8_t(a >> 8)) * int(int8_t(b >> 8));
    r += int(int8_t(a >> 16)) * int(int8_t(b >> 16));
    r += int(int8_t(a >> 24)) * int(int8_t(b >> 24));
    return r;
}
```

### 3. Supported Features ✅

- Subgroup size control (can request specific sizes)
- Full subgroup support
- Modern synchronization primitives (synchronization2)
- Workgroup memory zero-initialization

## Deliverables Completed

### 1. Analysis Document ✅
**File:** `Q4LITE_PORTING_ANALYSIS.md` (6.5 KB)

Contents:
- Overview of q4_moe.cu structure (2,091 lines)
- Key kernels to port (k_gemv, k_act, k_fused, etc.)
- Memory layout requirements
- Quantization code dispatch strategy
- Porting strategy by phase
- Challenges and risks assessment

### 2. CUDA to Vulkan Mapping ✅
**File:** `CUDA_TO_VULKAN_MAPPING.md` (10 KB)

Contents:
- Thread organization mapping table
- Memory hierarchy translation
- Warp-level primitives → subgroup operations
- Integer dot product implementation
- Half-precision handling
- Persistent kernel alternatives
- Performance considerations for BC-250

### 3. BC-250 Capabilities Assessment ✅
**File:** `BC250_CAPABILITIES_ASSESSMENT.md` (5 KB)

Contents:
- Subgroup size verification (64 threads)
- DP4A support check (not available)
- Other capability flags
- Porting strategy adjustments
- Testing plan for verification
- Optimization recommendations

## Task Breakdown Created

We've created **7 high-priority tasks** covering all phases:

### Phase 1: Analysis ✅ COMPLETE
- [todo-3bbeb6a8] Analyze q4_moe.cu kernel architecture and design Vulkan mapping

### Phase 2: Core Kernels (Pending)
- [todo-4359527c] Port moe_gu kernel (gate-up projection GEMV) - 3-4 hours
- [todo-21df637e] Port moe_act kernel (activation with SwiGLU/FWHT) - 2-3 hours  
- [todo-83b45bfb] Port moe_dn kernel (down projection) - 2-3 hours
- [todo-ceab8e40] Port moe_experts_fused kernel (persistent decode) - 3-4 hours

### Phase 3: Engine Integration (Pending)
- [todo-90690468] Engine integration for Qwen4 with q4lite kernels - 6-8 hours

### Phase 4: Testing & Validation (Pending)
- [todo-8ad303c9] Testing, validation, and performance optimization - 4-6 hours

**Total Estimated Time:** 16-24 hours (2-3 days of focused work)

## Porting Strategy

### Recommended Approach

Given the constraints discovered:

1. **Start with moe_gu kernel** (simplest core kernel)
   - Use 128 threads = 2 subgroups (to match CUDA's thread count)
   - Implement software DP4A
   - Adjust reductions for 64-thread subgroups

2. **Break fused kernel into separate dispatches**
   - Don't try to emulate persistent kernels in Vulkan
   - Launch moe_gu, moe_act, moe_dn as separate dispatches
   - Simpler and more portable, slightly less efficient

3. **Use switch statements for quantization codes**
   - Runtime branching is acceptable on modern GPUs
   - Avoid template-like patterns (not supported in GLSL)

4. **Test incrementally**
   - Unit test each kernel against CPU reference
   - Verify bit-exact correctness where possible
   - Profile performance at each step

## Challenges Ahead

### Technical Challenges
1. **Subgroup size mismatch** requires careful adjustment of all reductions
2. **Software DP4A** will be slower than hardware on NVIDIA GPUs
3. **No persistent kernel support** means separate dispatches needed
4. **Bit-exact correctness** may be difficult due to floating-point differences

### Performance Risks
1. BC-250's unified memory architecture has different bandwidth characteristics
2. RADV driver may have different optimization patterns than NVIDIA drivers
3. No tensor cores means relying on scalar/vector operations
4. May need extensive profiling and optimization

### Integration Risks
1. Qwen4's expert layout differs from generic engine expectations
2. PLE processing at layer 1 is unique to Qwen4
3. Host-side operations need careful timing with graph capture
4. May require changes to core engine infrastructure

## Success Criteria

### Functional Requirements
- [ ] Model loads without crashes
- [ ] First layer executes completely
- [ ] MoE routing works correctly (no segfaults)
- [ ] Generates coherent output tokens
- [ ] Passes parity tests against CPU reference

### Performance Requirements
- [ ] Acceptable inference speed on BC-250 (>1 token/s)
- [ ] Memory usage within limits (<16 GB unified)
- [ ] No GPU resets or hangs during extended use

### Code Quality Requirements
- [ ] Bit-exact correctness where possible
- [ ] Well-documented code with clear comments
- [ ] Comprehensive test coverage
- [ ] Clean integration with existing codebase

## Next Steps

### Immediate (This Session)
1. ✅ Complete Phase 1 analysis (DONE)
2. ⏳ Review all documentation with stakeholder
3. ⏳ Get approval to proceed with Phase 2

### Short Term (Next Session)
1. Start Phase 2a: Port moe_gu kernel
2. Create test infrastructure
3. Verify subgroup behavior on BC-250
4. Benchmark baseline performance

### Medium Term (Following Sessions)
1. Complete remaining core kernels (moe_act, moe_dn, fused)
2. Engine integration
3. Testing and validation
4. Performance optimization

## Risk Mitigation

### If Bit-Exact Correctness Is Impossible
- Document acceptable tolerance levels
- Focus on functional correctness over bit-exactness
- Use CPU reference for validation within tolerance

### If Performance Is Unacceptable
- Profile to identify bottlenecks
- Consider algorithmic optimizations
- May need to accept lower performance for functionality

### If Integration Proves Too Complex
- Create adapter layer between generic engine and q4lite
- Keep q4lite path separate from main engine
- Document limitations clearly

## Conclusion

Phase 1 is complete with comprehensive documentation and clear understanding of:
- What needs to be ported (61 files, ~500KB+ of CUDA code)
- How to map CUDA concepts to Vulkan
- BC-250's specific constraints (subgroup=64, no DP4A)
- Porting strategy and challenges

The path forward is clear, though the work ahead is substantial. The key success factors are:
1. Careful attention to subgroup size differences
2. Incremental testing against CPU reference
3. Realistic performance expectations
4. Clear documentation of limitations

**Recommendation:** Proceed with Phase 2 (core kernel porting) starting with moe_gu kernel. This will validate our approach and provide early feedback on feasibility.