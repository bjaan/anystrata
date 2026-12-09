# Qwen4-35B-A3B Vulkan Debugging Guide

## Current Status Summary

✅ **SOLVED**: Shader validation issues (SPIR-V version mismatch)  
✅ **WORKING**: Tensor loading, hyper-connections execute successfully  
❌ **REMAINING**: GPUVM fault during D2H copy in MoE routing path  

## What You Have Installed

You already have all the necessary debugging tools:

- ✅ `vulkan-tools` - vulkaninfo for device information
- ✅ `vulkan-validation-layers` - Khronos validation layer  
- ✅ `glslang` - GLSL shader compiler/validator
- ✅ `spirv-tools` - spirv-val, spirv-dis for SPIR-V debugging
- ✅ `vulkan-radeon` - RADV driver for AMD GPUs

**No additional packages needed!** Everything is ready to go.

## How to Debug the Current Issue

### Step 1: Run with Full Validation

```bash
cd /home/bert/anystrata

# Enable all validation layers and capture detailed output
env STRATA_VK_VALIDATION=1 \
    VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
    ./build-vk/bin/anystrata-gguf-vk \
    --model models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-patched.gguf \
    --tokens 1,2,3 --max-new 5 2>&1 | tee /tmp/qwen4_full_debug.log
```

### Step 2: Analyze Validation Errors

Look for these specific patterns in the log:

```bash
# Find all validation errors
grep "Validation Error" /tmp/qwen4_full_debug.log

# Find GPUVM faults with context
grep -B 5 -A 5 "GPUVM fault" /tmp/qwen4_full_debug.log

# Find buffer/descriptor issues
grep -E "VkDescriptorBufferInfo|offset.*buffer size" /tmp/qwen4_full_debug.log
```

### Step 3: Check Buffer Allocation

Add logging to see how `rl_` is allocated:

```cpp
// In src/poly/engine.cpp, find where rl_ is allocated
// Add before allocation:
std::cerr << "[ALLOC DEBUG] Allocating rl_: " << n_expert_ * sizeof(float) << " bytes" << std::endl;

// After allocation:
std::cerr << "[ALLOC DEBUG] rl_ allocated at: " << (void*)rl_ 
          << ", offset: " << strata_vk_compat::off(rl_) << std::endl;
```

### Step 4: Debug copy_d2h Function

Add detailed logging inside `vulkan/src/runtime/vk_runtime.cpp`:

```cpp
void copy_d2h(void* dst, const void* src, uint64_t bytes, void*) {
    std::cerr << "[COPY_D2H DEBUG] Entry:" << std::endl;
    std::cerr << "[COPY_D2H DEBUG]   dst=" << dst << std::endl;
    std::cerr << "[COPY_D2H DEBUG]   src=" << src << " (as uint64: " 
              << (uint64_t)(uintptr_t)src << ")" << std::endl;
    std::cerr << "[COPY_D2H DEBUG]   bytes=" << bytes << std::endl;
    
    // ... existing code ...
    
    std::cerr << "[COPY_D2H DEBUG] About to call piece_direct with at=" 
              << (uint64_t)(uintptr_t)src << std::endl;
    
    if (void* d = piece_direct(at, bytes)) {
        std::cerr << "[COPY_D2H DEBUG]   piece_direct returned: " << d << std::endl;
        // ... rest of function
    } else {
        std::cerr << "[COPY_D2H DEBUG]   piece_direct returned NULL - using staged path" 
                  << std::endl;
    }
}
```

### Step 5: Validate Individual Shaders (If Needed)

If you need to validate specific shaders:

```bash
# Extract shader from binary (requires custom tool or disassembly)
# Then validate:
spirv-val shader.spv --target-env vulkan1.3

# Disassemble to see what's inside:
spirv-dis shader.spv > shader.asm
```

## Common Validation Error Patterns

### Pattern 1: Invalid Buffer Offset
```
Validation Error: [ VUID-VkDescriptorBufferInfo-offset-00340 ]
offset (X) is greater than or equal to buffer size (Y)
```
**Meaning**: Trying to access memory beyond allocated buffer  
**Fix**: Check buffer allocation sizes and offset calculations

### Pattern 2: GPUVM Fault
```
radv: GPUVM fault detected at address 0xXXXXXXXXXXXX.
PERMISSION_FAULTS: 3
```
**Meaning**: GPU tried to access invalid/unmapped memory  
**Fix**: Verify buffer is properly allocated and mapped

### Pattern 3: Descriptor Set Issues
```
Validation Error: [ VUID-VkWriteDescriptorSet-pBufferInfo-00721 ]
```
**Meaning**: Buffer info in descriptor set is invalid  
**Fix**: Check descriptor set creation and buffer binding

## Advanced Debugging Techniques

### Using RenderDoc (Optional)

If you want visual debugging:

```bash
# Install RenderDoc
sudo pacman -S renderdoc

# Run application under RenderDoc
renderdocapp ./build-vk/bin/anystrata-gguf-vk [args]
```

This provides:
- Visual pipeline state inspection
- Shader debugging with breakpoints  
- Memory buffer visualization
- API call tracing

### Custom Validation Hooks

Add hooks to catch specific errors early:

```cpp
// In vk_runtime.cpp, add validation before operations
void validate_buffer_access(const void* ptr, uint64_t size) {
    uint64_t offset = strata_vk_compat::off(ptr);
    uint64_t arena_used = strata::vk::Arena::instance().used();
    
    if (offset + size > arena_used) {
        throw std::runtime_error("Buffer access out of bounds: offset=" 
                                + std::to_string(offset) + ", size=" 
                                + std::to_string(size));
    }
}
```

## Next Debugging Steps for Current Issue

Based on our analysis, focus on:

1. **Check rl_ buffer allocation** - Is it properly sized and mapped?
2. **Verify descriptor setup** - Are bindings correct for D2H copy?
3. **Test with smaller data** - Does the issue occur with smaller n_expert?
4. **Try alternative copy path** - Use staged copies instead of direct

## Quick Reference Commands

```bash
# Full debug run
env STRATA_VK_VALIDATION=1 ./build-vk/bin/anystrata-gguf-vk [args] 2>&1 | tee debug.log

# Check Vulkan devices
vulkaninfo --summary

# Validate SPIR-V (if you have .spv files)
spirv-val shader.spv --target-env vulkan1.3

# Disassemble SPIR-V
spirv-dis shader.spv > shader.asm

# Check validation layer status
vulkaninfo | grep -A 10 "Layers:"
```

## Summary

You have everything you need for professional Vulkan debugging installed on your system. The key is to:

1. Run with full validation enabled
2. Add targeted logging at critical points  
3. Analyze validation error messages carefully
4. Focus on the buffer allocation and descriptor setup for rl_

The debugging infrastructure is ready - now it's just a matter of systematic investigation!