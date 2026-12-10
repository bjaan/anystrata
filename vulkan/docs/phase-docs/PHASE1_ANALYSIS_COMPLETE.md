# Upstream Architecture Analysis - Phase 1 Complete

## Key Findings

### 1. Tensor Loading Pattern (line 1554 in layer.cpp)

The upstream uses **dynamic tensor name construction**:

```cpp
const char* pre[2] = {"hc_attn_", "hc_ffn_"};
for (int h = 0; h < 2; ++h) {
    const std::string a = std::string(pre[h]) + "norm.weight";
    const std::string d = std::string(pre[h]) + "down.weight";
    const std::string u = std::string(pre[h]) + "up.weight";
    const std::string i = std::string(pre[h]) + "inject.weight";
    
    w_norm[h] = v.get(a.c_str());
    w_down[h] = v.get(d.c_str());
    w_up[h] = v.get(u.c_str());
    w_inject[h] = v.get(i.c_str());
}
```

This loads:
- `hc_attn_norm.weight`, `hc_attn_down.weight`, `hc_attn_up.weight`, `hc_attn_inject.weight`
- `hc_ffn_norm.weight`, `hc_ffn_down.weight`, `hc_ffn_up.weight`, `hc_ffn_inject.weight`

### 2. Hyper-Connection Computation

The upstream uses two key kernels:

**gr_read** (gated residual read):
```cpp
void gr_read(const float* R, const float* w_norm, const uint16_t* w_down, const uint16_t* w_up,
             const uint16_t* w_inject, float eps, const GrShapes& s, const GrWorkspace& ws, 
             float* mixed, float* inject, void* stream);
```

**gr_write** (gated residual write):
```cpp
void gr_write(const float* R, const float* block_out, const float* inject, const GrShapes& s, 
              float* R_out, void* stream);
```

### 3. Layer Execution Flow

From lines 1550-1610, the layer execution is:

1. **Load GR tensors** (hc_attn_*, hc_ffn_*)
2. **Stage 0**: `gr_read` for attention half → produces `mixed` and `inject`
3. **Stage 1**: Run QSA or GDN layer using `mixed` as input → produces `block_out`
4. **Stage 2**: `gr_write` to combine `R + block_out * gate(inject)`
5. **Stage 3**: `gr_read` for FFN half → produces new `mixed` and `inject`
6. **Stage 4**: Run MoE routing and shared expert

### 4. Weight Types

From line 1565:
```cpp
if (w_down[h]->kind != WeightKind::Bf16InF32 || w_up[h]->kind != WeightKind::Bf16InF32 ||
    w_inject[h]->kind != WeightKind::Bf16InF32 || w_norm[h]->kind != WeightKind::F32) {
    err = "has the wrong engine forms (norm must be F32, the other three bf16)";
}
```

- `w_norm`: F32
- `w_down`, `w_up`, `w_inject`: Bf16InF32 (stored as BF16, loaded as F32)

### 5. Workspace Management

The upstream uses `GrWorkspace` for intermediate buffers:
```cpp
struct GrWorkspace {
    float* xn = nullptr;      // hc*n_embd floats
    uint16_t* xq = nullptr;   // hc*n_embd uint16 (bf16)
    uint16_t* lq = nullptr;   // hc_lr uint16 (bf16)
    float* gated = nullptr;   // hc*n_embd floats
    float* lo = nullptr;      // hc_lr floats
    size_t bytes = 0;
};
```

## Integration Strategy (Phase 2 Preview)

### Option B: Hybrid Approach (RECOMMENDED)

**Keep existing src/poly/ for Qwen3.6 and other models, add new path for qwen4exp:**

1. **Create src/core/qwen4_layer.cpp** - Port the hyper-connection logic
2. **Create src/core/qwen4_engine.cpp** - New engine class for qwen4exp
3. **Update src/poly/engine.cpp** - Dispatch qwen4exp to new engine
4. **Port gr_read/gr_write kernels** - Adapt for Vulkan backend

### Files to Port from Upstream:

1. `engine/src/core/layer.cpp` lines 1550-1610 → `src/core/qwen4_layer.cpp`
2. `engine/include/strata/kernels/gr.hpp` → `include/strata/kernels/gr.hpp`
3. CUDA implementations of gr_read/gr_write → Vulkan compute shaders

### Challenges:

1. **Vulkan backend adaptation**: Upstream uses CUDA, we need Vulkan shaders
2. **Memory management**: Need to integrate with our arena allocator
3. **BF16 handling**: Need to ensure BF16 tensors are handled correctly

## Next Steps

1. ✅ Phase 1 complete - Architecture analyzed
2. → Phase 2 - Design detailed integration strategy
3. → Phase 3 - Port tensor loading logic
4. → Phase 4 - Port hyper-connection computation
5. → Phase 5 - Update engine dispatch
6. → Phase 6 - Test on BC-250
7. → Phase 7 - Documentation

## Estimated Timeline

- Phase 2: 1-2 hours
- Phase 3: 4-6 hours
- Phase 4: 6-8 hours (most complex - Vulkan shader porting)
- Phase 5: 2-3 hours
- Phase 6: 3-4 hours
- Phase 7: 2-3 hours

**Total: ~20-26 hours (2-3 days of focused work)**