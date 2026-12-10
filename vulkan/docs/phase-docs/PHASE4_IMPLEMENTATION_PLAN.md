# Phase 4 Implementation Plan - Reusing Existing Kernels

## Strategy: Compose from Existing Vulkan Kernels

Instead of writing new GEMV kernels from scratch, we can **compose** the gr_read operation using existing Vulkan kernels:

### Available Building Blocks ✅

1. **gr_norm.comp** - RMSNorm per stream (already ported)
2. **gemv_bf16.comp** - BF16 weight × FP32 activation GEMV (already ported)
3. **gr_silu.comp** - SiLU activation (already ported)
4. **gr_write.comp** - Write back to residual (already ported)

### What's Missing

1. **Mean over streams** - Simple elementwise operation
2. **Inject projection** - Can use gemv_bf16 with different dimensions
3. **Orchestration logic** - Sequence the kernels correctly

## Implementation Approach

### Option A: Host-Side Orchestration (RECOMMENDED)

Create a new launcher function `gr_read_qwen4()` that:
1. Calls `gr_norm` to normalize residual streams
2. Calls `gemv_bf16` for down projection: `[hc_dim, hc_lr] × [hc_dim] → [hc_lr]`
3. Calls `gr_silu` to apply SiLU activation
4. Calls `gemv_bf16` for up projection: `[hc_dim, hc_lr] × [hc_lr] → [hc_dim]` (gated)
5. Computes mean over streams (new simple kernel or host loop)
6. Calls `gemv_bf16` for inject projection: `[hc, hc_dim] × [hc_dim] → [hc]`

**Advantages:**
- Reuses existing, tested kernels
- No new GLSL shaders needed
- Easier to debug and validate
- Matches CUDA's multi-kernel approach

**Disadvantages:**
- Multiple kernel launches (but CUDA does this too)
- Slightly more host-side code

### Option B: Single Fused Kernel

Write a new `gr_read_fused.comp` that does everything in one shader.

**Advantages:**
- Single kernel launch
- Potentially better performance

**Disadvantages:**
- Complex GLSL code
- Harder to debug
- Diverges from CUDA structure
- Estimated 6-8 hours of work

## Recommended: Option A (Host-Side Orchestration)

### Files to Create

1. **`vulkan/src/poly/kernels/gr_read_qwen4_vk.cpp`**
   - Host-side launcher that orchestrates the kernels
   - Handles fused tensor layout (down_inject)
   - Manages workspace buffers

2. **`vulkan/src/poly/kernels/gr_mean.comp`** (optional)
   - Simple mean-over-streams kernel
   - Or do it on host if performance is acceptable

### Pseudo-Code

```cpp
void gr_read_qwen4(const float* R, const WeightRef* w_norm, 
                   const WeightRef* w_down_inject, const WeightRef* w_up,
                   float eps, const GrShapes& s, GrWorkspace& ws,
                   float* mixed, float* inject, void* stream) {
    
    // Extract down and inject from fused tensor
    const uint16_t* w_down = (const uint16_t*)w_down_inject->data;
    const uint16_t* w_inject = w_down + (s.hc_dim * s.hc_lr);  // Offset by hc_lr columns
    
    // 1. Normalize: R [hc, n_embd] -> xn [hc, n_embd], xq [hc, n_embd] bf16
    gr_norm(R, w_norm->data, ws.xn, ws.xq, eps, s.hc, s.n_embd, stream);
    
    // 2. Down projection: w_down [hc_dim, hc_lr] × xn [hc_dim] -> lo [hc_lr]
    gemv_bf16(ws.xq, w_down, ws.lo, s.hc_dim, s.hc_lr, 1, stream);
    
    // 3. SiLU activation: lo [hc_lr] -> lq [hc_lr] bf16
    gr_silu(ws.lo, ws.lq, s.hc_lr, stream);
    
    // 4. Up projection (gated): w_up [hc_dim, hc_lr] × lq [hc_lr] -> gated [hc_dim]
    gemv_bf16(ws.lq, w_up->data, ws.gated, s.hc_lr, s.hc_dim, 1, stream);
    
    // 5. Mean over streams: gated [hc, n_embd] -> mixed [n_embd]
    gr_mean(ws.gated, mixed, s.n_embd, s.hc, stream);
    
    // 6. Inject projection: w_inject [hc, hc_dim] × xn [hc_dim] -> inject [hc]
    gemv_bf16(ws.xq, w_inject, inject, s.hc_dim, s.hc, 1, stream);
}
```

## Fused Tensor Handling

The key challenge is handling the fused `down_inject` tensor:
- Shape: `[hc_dim, hc_lr + hc]` = `[8192, 260]`
- down: first `hc_lr` columns = `[8192, 256]`
- inject: last `hc` columns = `[8192, 4]`

**Solution:** Pass offset pointers to gemv_bf16:
```cpp
const uint16_t* w_down = (const uint16_t*)w_down_inject->data;
const uint16_t* w_inject = w_down + (s.hc_dim * s.hc_lr);  // Skip hc_lr columns
```

This works because the tensor is row-major and we're slicing along columns.

## Estimated Time

- **Option A (orchestration)**: 2-3 hours
- **Testing and validation**: 1-2 hours
- **Total**: 3-5 hours

vs Option B (fused kernel): 6-8 hours

## Next Steps

1. Create `gr_read_qwen4_vk.cpp` with orchestration logic
2. Test tensor loading with actual model
3. Validate against CUDA reference (if available)
4. Profile performance on BC-250

## Risks

### Low Risk 🟢
- Reusing existing kernels reduces bug surface
- Host-side orchestration is straightforward

### Medium Risk 🟡
- Performance: multiple kernel launches may be slower than fused
- Mitigation: profile and optimize if needed

### High Risk 🔴
- None identified

## Conclusion

**Option A is recommended** because it:
- Reuses tested infrastructure
- Requires minimal new code
- Can be implemented quickly (3-5 hours vs 6-8 hours)
- Matches CUDA's multi-kernel approach
- Is easier to debug and validate

The fused tensor layout can be handled with simple pointer arithmetic, avoiding the need for new GLSL shaders.