# CUDA to Vulkan Mapping for Q4Lite MoE Kernels

## Overview
This document maps CUDA concepts used in q4_moe.cu to their Vulkan equivalents for porting the MoE kernels to the BC-250.

## Thread Organization

### CUDA → Vulkan Mapping

| CUDA Concept | Vulkan Equivalent | Notes |
|--------------|-------------------|-------|
| `threadIdx.x` | `gl_LocalInvocationID.x` | Thread within workgroup |
| `blockIdx.x/y/z` | `gl_WorkGroupID.x/y/z` | Workgroup index |
| `blockDim.x` | `gl_WorkGroupSize.x` | Workgroup size (set in shader) |
| Warp (32 threads) | Subgroup (typically 32 or 64) | May differ on BC-250 |
| `__syncthreads()` | `barrier()` | Sync within workgroup |
| Grid launch | Dispatch | `(groups_x, groups_y, groups_z)` |

### Kernel Launch Parameters

**CUDA k_gemv:**
```cpp
k_gemv<<<dim3(blocks_x, P), 128>>>(...)
// blocks_x = (rows + 4*kRB - 1) / (4*kRB)
// P = number of pairs (N * top_k)
// Block size: 128 threads = 4 warps
```

**Vulkan equivalent:**
```glsl
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
// Dispatch: (blocks_x, P, 1)
```

## Memory Hierarchy

### Shared Memory

**CUDA:**
```cpp
__shared__ __align__(16) uint32_t s_tab[512];
__shared__ __align__(16) float act_s[1024];
```

**Vulkan:**
```glsl
// Use workgroup storage buffer or shared memory
layout(shared) buffer SharedTab { uint v[512]; } s_tab;
layout(shared) buffer SharedAct { float v[1024]; } act_s;
```

**Note:** Vulkan doesn't have explicit `__shared__` keyword. Use:
- Workgroup storage buffers (Vulkan 1.2+)
- Or allocate separate buffers and use barriers

### Global Memory

**CUDA:**
```cpp
const uint8_t* __restrict__ sec4
const ExpertDesc* __restrict__ desc
float* __restrict__ out
```

**Vulkan:**
```glsl
layout(std430, binding = 0) readonly buffer Sec4 { uint v[]; } sec4;
layout(std430, binding = 1) readonly buffer Desc { ExpertDesc d[]; } desc;
layout(std430, binding = 2) writeonly buffer Out { float v[]; } out;
```

## Warp-Level Primitives

### Reduction Operations

**CUDA:**
```cpp
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o >= 1; o >>= 1) 
        v += __shfl_xor_sync(kFull, v, o);
    return v;
}
```

**Vulkan:**
```glsl
float warp_sum(float v) {
    v += subgroupShuffleXor(v, 16u);
    v += subgroupShuffleXor(v, 8u);
    v += subgroupShuffleXor(v, 4u);
    v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 1u);
    return v;
}
```

**Important:** Check BC-250's subgroup size! If it's 64 instead of 32, the reduction pattern changes.

### Subgroup Size Detection

**CUDA:** Always 32 threads per warp (fixed)

**Vulkan:** Query via `VkPhysicalDeviceSubgroupProperties`:
```cpp
VkPhysicalDeviceSubgroupProperties sg_props;
sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
// ... query device properties
uint32_t subgroup_size = sg_props.subgroupSize;  // Could be 32 or 64
```

**BC-250 (GFX1013):** Likely 32 or 64 - need to verify!

## Integer Dot Product (DP4A)

### CUDA Implementation

**With hardware support (sm_61+):**
```cpp
__device__ __forceinline__ int q4_dp4a(int a, int b, int c) {
    return __dp4a(a, b, c);  // Hardware instruction
}
```

**Without hardware support:**
```cpp
__device__ __forceinline__ int q4_dp4a(int a, int b, int c) {
    int r = c;
    r += static_cast<int>(static_cast<int8_t>(a)) * static_cast<int>(static_cast<int8_t>(b));
    r += static_cast<int>(static_cast<int8_t>(a >> 8)) * static_cast<int>(static_cast<int8_t>(b >> 8));
    r += static_cast<int>(static_cast<int8_t>(a >> 16)) * static_cast<int>(static_cast<int8_t>(b >> 16));
    r += static_cast<int>(static_cast<int8_t>(a >> 24)) * static_cast<int>(static_cast<int8_t>(b >> 24));
    return r;
}
```

### Vulkan Implementation

**Check for VK_EXT_shader_integer_dot_product extension:**
```glsl
#extension GL_EXT_shader_integer_dot_product : require

int q4_dp4a(int a, int b, int c) {
    return dot(a, b, c);  // If extension supported
}
```

**Fallback (software implementation):**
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

**BC-250 Support:** Need to check if `VK_EXT_shader_integer_dot_product` is available. If not, use software fallback.

## Half-Precision (FP16)

### CUDA
```cpp
#include <cuda_fp16.h>
__half h = __float2half(f);
float f = __half2float(h);
```

### Vulkan
```glsl
// Use float16 packing/unpacking
uint16_t packFloat16(float f) {
    // Manual conversion or use extensions
}

float unpackFloat16(uint16_t h) {
    // Manual conversion or use extensions
}
```

**Note:** Vulkan has limited FP16 support. May need manual bit manipulation or extensions like `VK_KHR_shader_float16_int8`.

## Persistent Kernels (Fused Decode)

### CUDA k_fused Pattern

The fused kernel uses:
1. **Persistent grid**: Blocks stay resident and pull work from a queue
2. **Counter-based synchronization**: Experts wait for gate/up completion before down projection
3. **Shared memory staging**: Activation vector built in shared memory

**CUDA:**
```cpp
__global__ void k_fused(...) {
    __shared__ float act_s[1024];
    __shared__ int s_unit;
    
    // Pull work units from queue
    while ((unit = atomicAdd(&queue_head, 1)) < total_units) {
        // Process unit...
        // Wait for dependencies using counters
        while (ld_volatile_int(&ctr[e]) < expected) {}
    }
}
```

### Vulkan Equivalent

Vulkan doesn't have native persistent kernel support like CUDA graphs. Options:

1. **Multiple dispatches**: Launch separate kernels for each stage
2. **Workgroup-level coordination**: Use barriers and shared memory within a single dispatch
3. **Compute queue with atomics**: Emulate persistent behavior (complex, may not be efficient)

**Recommended approach:** Break fused kernel into 3 separate dispatches:
- Dispatch 1: moe_gu (gate-up projection)
- Dispatch 2: moe_act (activation)  
- Dispatch 3: moe_dn (down projection)

This is simpler and more portable, though potentially less efficient than fused kernel.

## Memory Layout Considerations

### ExpertDesc Structure

**CUDA:**
```cpp
struct ExpertDesc {
    uint64_t off;        // Offset relative to sec4
    uint8_t gu_code;     // Gate-up quantization code (1-8)
    uint8_t dn_code;     // Down quantization code (1-8)
    uint64_t dn_off;     // Down projection offset
    uint32_t body_bytes; // Total expert size
};
```

**Vulkan:** Same structure, but ensure proper alignment:
```glsl
struct ExpertDesc {
    uint off_low;   // Lower 32 bits of offset
    uint off_high;  // Upper 32 bits of offset
    uint gu_code;
    uint dn_code;
    uint dn_off_low;
    uint dn_off_high;
    uint body_bytes;
};
```

**Note:** Vulkan GLSL doesn't have native 64-bit integers in all implementations. May need to split into two 32-bit values.

### Slab Layout (16 KiB aligned)

```
Offset 0:           fp16 S_xd[I]           // Scale factors
Offset I*2:         W_gu [2I, D]           // Gate rows 0..I-1, then up rows
Offset dn_off:      W_dn [D, I]            // Down projection weights
```

**Alignment requirement:** All slabs must be 16 KiB aligned for optimal performance.

## Quantization Code Dispatch

### CUDA Template Dispatch

```cpp
template <class F>
__device__ __forceinline__ void dispatch_code(int code, F&& f) {
    switch (code) {
    case 1: f(std::integral_constant<int, 1>()); break;
    case 2: f(std::integral_constant<int, 2>()); break;
    // ... cases 3-8
    }
}
```

### Vulkan Equivalent

Vulkan GLSL doesn't support templates. Options:

1. **Switch statement with runtime branching:**
```glsl
if (code == 1) {
    process_code_1(...);
} else if (code == 2) {
    process_code_2(...);
} // ... etc
```

2. **Function pointers (limited support):**
Not recommended due to performance overhead.

3. **Separate shaders per code:**
Create 8 different shader variants, select at launch time. Most efficient but increases binary size.

**Recommended:** Use switch statement with runtime branching. Modern GPUs handle this well with uniform control flow.

## Performance Considerations

### BC-250 Specific Issues

1. **Unified memory architecture**: No dedicated VRAM, so memory bandwidth is shared with CPU
2. **Subgroup size**: May be 32 or 64 (need to verify)
3. **No tensor cores**: Unlike NVIDIA GPUs, must rely on scalar/vector operations
4. **RADV driver**: AMD's open-source Vulkan driver may have different performance characteristics

### Optimization Strategies

1. **Minimize memory transfers**: Keep data in shared memory as long as possible
2. **Use subgroup operations**: Leverage subgroupShuffleXor for reductions
3. **Avoid branch divergence**: Ensure all threads in subgroup take same path
4. **Coalesce memory accesses**: Align accesses to 16-byte boundaries where possible

## Testing Strategy

### Parity Testing Against CPU Reference

The upstream provides `q4_moe_cpu.hpp` as a reference implementation. Use this for:
1. Unit testing individual kernels
2. Verifying bit-exact correctness (where possible)
3. Debugging numerical issues

### Test Cases

1. **Simple inputs**: Small matrices with known outputs
2. **Edge cases**: Boundary conditions (empty experts, max indices)
3. **All quantization codes**: Test codes 1-8 individually
4. **Full pipeline**: End-to-end MoE computation

## Next Steps

1. ✅ Analyze q4_moe.cu structure (DONE)
2. ✅ Create CUDA to Vulkan mapping (THIS DOCUMENT)
3. ⏳ Verify BC-250 capabilities (subgroup size, DP4A support)
4. ⏳ Design buffer layouts for Vulkan
5. ⏳ Start porting moe_gu kernel (simplest core kernel)

## References

- Upstream source: `/tmp/strata-upstream/engine/src/q4lite/q4_moe.cu`
- Vulkan spec: https://registry.khronos.org/vulkan/specs/latest/html/vkspec.html
- GLSL language: https://registry.khronos.org/OpenGL/specs/gl/GLSLangSpec.4.60.html
- BC-250 documentation: Check AMD ROCm docs for GFX1013 capabilities