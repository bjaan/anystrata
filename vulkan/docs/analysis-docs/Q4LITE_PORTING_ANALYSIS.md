# Q4Lite CUDA to Vulkan Porting Analysis

## Overview
This document analyzes the upstream Strata q4lite CUDA kernels that need to be ported to Vulkan for Qwen4-35B-A3B support on BC-250.

## Key Files to Port

### Primary: q4_moe.cu (2,091 lines)
Contains all MoE (Mixture of Experts) kernels:

#### Core Kernels (Must Port First)
1. **k_gemv** (line 245) - Gate-up projection GEMV
   - Launch bounds: 128 threads
   - Computes: `gu[p][r] = W_gu(row r) . act[token(p)]`
   - Uses warp-level reduction with xor butterfly

2. **k_act** (line 278) - Activation function
   - Applies SwiGLU/FWHT-128 activation
   - Handles clamping limits for different model variants

3. **k_fused** (line 314) - Fused persistent kernel for decode
   - Launch bounds: 256 threads
   - Single kernel doing all three stages (gu + act + dn)
   - For single token decode (top_k == 8)

4. **moe_gu, moe_act, moe_dn** (lines 1277-1299) - Host launchers
   - Wrapper functions that launch the kernels above

5. **moe_experts_fused** (line 1301) - Fused kernel launcher
   - Persistent kernel for efficient single-token decode

#### Supporting Kernels (Port as Needed)
6. **k_route** (line 420) - Expert routing/sorting
7. **k_grouped** (line 451) - Grouped expert processing for prefill
8. **k_quant_q8** (line 1146) - Q8_1 quantization
9. **k_fwht128** (line 1155) - FWHT-128 transform

### Secondary Files (If Needed Later)
- q4_attn.cu - Attention kernels
- q4_gdn.cu - GDN (Gated Delta Net) kernels
- q4_engine.cu - Engine integration code

## CUDA to Vulkan Mapping

### Thread Organization
- **CUDA**: warps (32 threads), blocks, grid
- **Vulkan**: subgroups (typically 32 or 64), workgroups, dispatch

### Memory Hierarchy
- **CUDA**: __shared__, registers, global memory
- **Vulkan**: shared memory (workgroup storage buffer), push constants, storage buffers

### Synchronization
- **CUDA**: __syncthreads(), warp shuffles (__shfl_xor_sync)
- **Vulkan**: barrier(), subgroupShuffleXor()

### Key CUDA Features Used
1. **Warp-level primitives**: __shfl_xor_sync for reductions
2. **Shared memory**: For intermediate results
3. **DP4A instructions**: Integer dot product (q4_dp4a)
4. **Half-precision**: __half, cuda_fp16.h
5. **Persistent kernels**: For fused decode path

## Memory Layout Requirements

### ExpertDesc Structure
```cpp
struct ExpertDesc {
    uint64_t off;        // Offset relative to sec4
    uint8_t gu_code;     // Gate-up quantization code (1-8)
    uint8_t dn_code;     // Down quantization code (1-8)
    uint64_t dn_off;     // Down projection offset
    uint32_t body_bytes; // Total expert size
};
```

### Slab Layout (16 KiB aligned)
```
fp16 S_xd[I]           | Scale factors
W_gu [2I, D]           | Gate rows 0..I-1, then up rows
at dn_off: W_dn [D, I] | Down projection weights
```

### Quantization Codes
- Code 1: S1.5
- Code 2: S2_K
- Code 3: S3_K
- Code 4: S4_K
- Code 5: S5_K
- Code 6: S6_K
- Code 7: S2_E8P (special E8P codebook)
- Code 8: S8_K

## Porting Strategy

### Phase 1: Analysis & Design (4-6 hours)
1. ✅ Study q4_moe.cu structure (DONE - this document)
2. Map CUDA concepts to Vulkan equivalents
3. Design buffer layouts for Vulkan
4. Plan subgroup usage patterns
5. Document memory access patterns

### Phase 2: Core Kernels (8-12 hours)
Priority order:
1. **moe_gu** → Vulkan compute shader
   - Implement warp reduction using subgroupShuffleXor
   - Handle quantization code dispatch
   - Test with simple inputs

2. **moe_act** → Vulkan compute shader
   - Implement SwiGLU activation
   - Add FWHT-128 if needed
   - Handle clamping limits

3. **moe_dn** → Vulkan compute shader
   - Similar to moe_gu but for down projection
   - Output accumulation with weights

4. **moe_experts_fused** → Single persistent kernel
   - Combine all three stages
   - Use workgroup shared memory efficiently
   - Handle counter-based synchronization

### Phase 3: Engine Integration (6-8 hours)
1. Adapt expert loading for Qwen4's layout
2. Implement PLE processing at layer 1
3. Add host-side hash/gather before graph capture
4. Integrate with existing engine infrastructure
5. Update Layer structure for Qwen4-specific fields

### Phase 4: Testing & Validation (4-6 hours)
1. Unit tests for each kernel
2. Parity tests against CPU reference (q4_moe_cpu.hpp)
3. Integration tests with actual Qwen4 model
4. Performance profiling on BC-250
5. End-to-end inference validation

## Challenges & Risks

### Technical Challenges
1. **Warp reductions**: CUDA's __shfl_xor_sync maps to Vulkan's subgroupShuffleXor, but subgroup sizes may differ (32 vs 64)
2. **DP4A instructions**: Need to check if BC-250 supports integer dot product extension
3. **Shared memory management**: Different synchronization model than CUDA
4. **Persistent kernels**: More complex in Vulkan without CUDA's graph support
5. **Bit-exact correctness**: Floating-point operations may differ slightly

### Performance Risks
1. BC-250's RADV driver may have different performance characteristics
2. Subgroup size mismatch could impact reduction efficiency
3. Memory bandwidth limitations on unified memory architecture
4. Lack of tensor cores (unlike NVIDIA GPUs)

### Integration Risks
1. Qwen4's expert layout differs from generic engine expectations
2. May require changes to core engine infrastructure
3. PLE processing at layer 1 is unique to Qwen4
4. Host-side operations need careful timing with graph capture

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

1. Create detailed task breakdown in task list
2. Start with moe_gu kernel port (simplest core kernel)
3. Set up testing infrastructure early
4. Document progress and blockers daily
5. Regular commits to track changes

## References

- Upstream source: /tmp/strata-upstream/engine/src/q4lite/
- Header file: q4_moe.hpp (API documentation)
- CPU reference: q4_moe_cpu.hpp (for parity testing)
- Related kernels: ling32_dev.cuh (shared utilities)