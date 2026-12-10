# Phase 2: Integration Strategy Design

## Current State Analysis

### What We Have ✅

1. **Header declarations**: `include/strata/kernels/gr.hpp` with `gr_read`, `gr_write`, `GrShapes`, `GrWorkspace`
2. **CUDA implementations**: `src/kernels/cuda/gr.cu` (500 lines) with full `gr_read` and `gr_write`
3. **Vulkan partial implementations**: 
   - `vulkan/src/pack/kernels/gr_write_vk.cpp` ✅
   - `vulkan/src/pack/kernels/gr_mix_vk.cpp` ✅
   - `vulkan/src/pack/kernels/gr_norm_vk.cpp` ✅
   - **MISSING**: `gr_read` Vulkan implementation ❌

### What's Missing ❌

1. **Vulkan gr_read kernel** - The main hyper-connection read operation
2. **Qwen4Exp engine class** - To handle the new tensor layout
3. **Tensor loading logic** - To load hc_attn_*, hc_ffn_* tensors

## Integration Strategy: Hybrid Approach (Option B)

### Rationale

**Keep existing src/poly/ for Qwen3.6 and other models, add new path for qwen4exp:**

- **Lower risk**: Doesn't break existing working models
- **Incremental**: Can test qwen4exp independently
- **Faster**: Doesn't require refactoring entire codebase
- **Maintainable**: Clear separation between old and new architectures

### Architecture Diagram

```
src/poly/engine.cpp (dispatch)
    ├── Qwen35 (existing, for qwen35moe)
    ├── Gemma4 (existing)
    ├── DeepSeek4 (existing)
    ├── Glm5Next (existing)
    ├── Lfm2Moe (existing)
    └── Qwen4Exp (NEW, for qwen4exp) ← ADD THIS
            ↓
        src/core/qwen4_layer.cpp (NEW)
            ↓
        Vulkan kernels:
            ├── gr_read.comp (NEW - port from CUDA)
            ├── gr_write.comp (EXISTS)
            ├── gdn_*.comp (EXISTS)
            └── qsa_*.comp (EXISTS)
```

## Implementation Plan

### Phase 3: Port Tensor Loading Logic (4-6 hours)

**Files to create/modify:**

1. **NEW**: `src/core/qwen4_layer.hpp`
   - Define `Qwen4Layer` struct with hc_* tensor pointers
   - Define `Qwen4BlockBuffers` for workspace

2. **NEW**: `src/core/qwen4_layer.cpp`
   - Port tensor loading from upstream layer.cpp lines 1550-1610
   - Implement `load_qwen4_layer()` function
   - Handle hc_attn_*, hc_ffn_* tensor names

3. **MODIFY**: `src/poly/engine.cpp`
   - Add `Qwen4Exp` class declaration
   - Update dispatch to create Qwen4Exp for qwen4exp models

### Phase 4: Port Hyper-Connection Computation (6-8 hours)

**Files to create:**

1. **NEW**: `vulkan/src/poly/kernels/gr_read.comp`
   - Port from `src/kernels/cuda/gr.cu` gr_read_kernel
   - Adapt for Vulkan compute shader model
   - Handle BF16 weights, FP32 activations

2. **NEW**: `vulkan/src/poly/kernels/gr_read_vk.cpp`
   - Vulkan launcher for gr_read
   - Bind workspace buffers
   - Set up push constants

3. **MODIFY**: `vulkan/CMakeLists.txt`
   - Add gr_read.comp to build
   - Add gr_read_vk.cpp to sources

### Phase 5: Update Engine Dispatch (2-3 hours)

**Files to modify:**

1. **NEW**: `src/poly/qwen4.hpp`
   - Define `Qwen4Exp` class inheriting from `Engine`
   - Override `load_layer()` to use qwen4_layer logic

2. **NEW**: `src/poly/qwen4.cpp`
   - Implement Qwen4Exp methods
   - Call gr_read/gr_write in layer execution

3. **MODIFY**: `src/poly/engine.cpp`
   - Add: `if (name == "qwen4exp") return std::make_unique<Qwen4Exp>();`

### Phase 6: Test on BC-250 (3-4 hours)

**Test plan:**

1. Load Qwen4-35B-A3B model
2. Verify tensor loading succeeds
3. Run simple inference
4. Check output coherence
5. Monitor memory usage

## Risk Assessment

### High Risk Items 🔴

1. **Vulkan gr_read porting** - Complex kernel with BF16 handling
   - Mitigation: Start with simple test case, validate against CUDA output
   
2. **Memory layout differences** - Upstream uses different arena structure
   - Mitigation: Carefully map workspace allocations

3. **BF16 precision** - Need to ensure correct rounding
   - Mitigation: Use existing BF16 utilities from our codebase

### Medium Risk Items 🟡

1. **Tensor name mismatches** - Other tensors may differ too
   - Mitigation: Log all tensor names during load, compare with model

2. **Performance** - Vulkan kernels may be slower than CUDA
   - Mitigation: Profile after correctness is achieved

### Low Risk Items 🟢

1. **Existing model breakage** - Hybrid approach isolates changes
   - Mitigation: Run existing parity tests after each change

2. **Build system** - Adding new files is straightforward
   - Mitigation: Test build incrementally

## Success Criteria

1. ✅ Qwen4-35B-A3B loads without errors
2. ✅ All hc_* tensors are loaded correctly
3. ✅ gr_read produces correct output (validated against CUDA)
4. ✅ Model generates coherent tokens
5. ✅ Existing models (Qwen3.6, etc.) still work
6. ✅ All parity tests pass

## Timeline

- **Phase 3**: 4-6 hours (tensor loading)
- **Phase 4**: 6-8 hours (Vulkan gr_read kernel) ← MOST COMPLEX
- **Phase 5**: 2-3 hours (engine dispatch)
- **Phase 6**: 3-4 hours (testing)
- **Phase 7**: 2-3 hours (documentation)

**Total: ~20-26 hours (2-3 days)**

## Next Immediate Steps

1. Create `src/core/qwen4_layer.hpp` with tensor structure definitions
2. Port tensor loading logic from upstream
3. Test tensor loading in isolation before moving to kernels
4. Start Vulkan gr_read kernel porting

## References

- Upstream layer.cpp: `/tmp/strata-upstream/engine/src/core/layer.cpp` lines 1550-1610
- CUDA gr.cu: `/home/bert/anystrata/src/kernels/cuda/gr.cu`
- Header: `/home/bert/anystrata/include/strata/kernels/gr.hpp`
- Analysis doc: `/home/bert/anystrata/PHASE1_ANALYSIS_COMPLETE.md`