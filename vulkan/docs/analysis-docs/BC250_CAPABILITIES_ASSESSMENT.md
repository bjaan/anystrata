# BC-250 Capabilities Assessment

## Critical Findings

### 1. Subgroup Size: 64 (NOT 32!)

**CUDA:** Warps are always 32 threads  
**BC-250:** Subgroups are **64 threads**

This is a **major difference** that affects:
- Warp reduction patterns (`__shfl_xor_sync`)
- Workgroup sizing
- Memory access patterns
- Performance characteristics

#### Impact on Reductions

**CUDA warp_sum (32 threads):**
```cpp
for (int o = 16; o >= 1; o >>= 1) 
    v += __shfl_xor_sync(kFull, v, o);
// Offsets: 16, 8, 4, 2, 1
```

**Vulkan subgroup_sum (64 threads):**
```glsl
v += subgroupShuffleXor(v, 32u);
v += subgroupShuffleXor(v, 16u);
v += subgroupShuffleXor(v, 8u);
v += subgroupShuffleXor(v, 4u);
v += subgroupShuffleXor(v, 2u);
v += subgroupShuffleXor(v, 1u);
// Offsets: 32, 16, 8, 4, 2, 1 (one more iteration!)
```

### 2. No Hardware DP4A Support

**All flags are false:**
- `integerDotProduct8BitUnsignedAccelerated = false`
- `integerDotProduct8BitSignedAccelerated = false`
- `integerDotProduct4x8BitPackedUnsignedAccelerated = false`
- etc.

**Implication:** Must use software DP4A implementation:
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

This will be **slower** than hardware DP4A on NVIDIA GPUs, but still acceptable for BC-250's unified memory architecture.

### 3. Other Capabilities

**Supported:**
- ✅ `subgroupSizeControl = true` (can request specific subgroup sizes)
- ✅ `computeFullSubgroups = true` (full subgroups supported)
- ✅ `synchronization2 = true` (modern synchronization primitives)
- ✅ `shaderZeroInitializeWorkgroupMemory = true`

**Not checked yet:**
- ❓ FP16 support (may need manual conversion)
- ❓ Workgroup storage buffers (Vulkan 1.2+ feature)
- ❓ Memory alignment requirements

## Porting Strategy Adjustments

### 1. Subgroup-Aware Reductions

All reduction operations must account for 64-thread subgroups:

```glsl
// Detect subgroup size at runtime or compile time
#ifdef SUBGROUP_SIZE_64
    // Use 6 iterations for 64-thread subgroups
    v += subgroupShuffleXor(v, 32u);
    v += subgroupShuffleXor(v, 16u);
    // ... etc
#else
    // Use 5 iterations for 32-thread subgroups  
    v += subgroupShuffleXor(v, 16u);
    v += subgroupShuffleXor(v, 8u);
    // ... etc
#endif
```

**Better approach:** Query subgroup size and use dynamic loop:
```glsl
uint subgroup_size = subgroupSize();
for (uint o = subgroup_size / 2; o >= 1; o /= 2) {
    v += subgroupShuffleXor(v, o);
}
```

### 2. Workgroup Sizing

**CUDA k_gemv:** 128 threads = 4 warps  
**Vulkan equivalent:** Need to decide:
- Option A: 128 threads = 2 subgroups (64 each)
- Option B: 64 threads = 1 subgroup
- Option C: 256 threads = 4 subgroups

**Recommendation:** Start with **Option A (128 threads)** to match CUDA's thread count, but be aware it's now 2 subgroups instead of 4 warps.

### 3. Software DP4A Performance

Software DP4A will be slower than hardware, but:
- BC-250 has good integer ALU performance
- Unified memory means no PCIe bottleneck
- May need to optimize other parts to compensate

**Optimization ideas:**
- Unroll loops more aggressively
- Use vector operations where possible
- Profile to find bottlenecks

### 4. Memory Alignment

BC-250 likely prefers:
- 16-byte aligned accesses (standard for GPUs)
- Coalesced memory access patterns
- Avoiding bank conflicts in shared memory

## Testing Plan

### Phase 1: Verify Subgroup Behavior

Create simple test shader:
```glsl
layout(local_size_x = 64) in;
shared int s_data[64];

void main() {
    uint tid = gl_LocalInvocationID.x;
    s_data[tid] = int(tid);
    barrier();
    
    // Test subgroup shuffle
    int val = s_data[tid];
    for (uint i = 1; i < 64; i *= 2) {
        val += subgroupShuffleXor(val, i);
    }
    
    // Verify result
    if (tid == 0) {
        // Expected: sum of 0..63 = 2016
        assert(val == 2016);
    }
}
```

### Phase 2: Test Software DP4A

Compare software DP4A against known results:
```glsl
// Test case: a=0x01020304, b=0x05060708
// Expected: sum of byte products
int result = q4_dp4a_software(0x01020304, 0x05060708, 0);
```

### Phase 3: Performance Baseline

Measure baseline performance before optimization:
- Simple GEMV operation
- Measure tokens/second
- Compare against CPU reference

## Next Steps

1. ✅ Check BC-250 capabilities (DONE - subgroup=64, no DP4A)
2. ⏳ Update CUDA to Vulkan mapping with these findings
3. ⏳ Create test shaders to verify subgroup behavior
4. ⏳ Start porting moe_gu kernel with 64-thread subgroups
5. ⏳ Benchmark and optimize

## References

- BC-250 specs: AMD GFX1013 (RDNA2 architecture)
- Vulkan subgroup operations: https://registry.khronos.org/vulkan/specs/latest/html/vkspec.html#subgroup
- RDNA2 ISA guide: Check AMD documentation for integer operation performance