# Quick Debugging Reference Card

## ✅ You Have Everything Installed - No Additional Packages Needed!

### Essential Tools (Already Installed)
- `vulkaninfo` - Device information
- `spirv-val` - SPIR-V validation  
- `spirv-dis` - SPIR-V disassembly
- `glslangValidator` - GLSL validation
- Khronos validation layers

## 🚀 Quick Debug Run

```bash
cd /home/bert/anystrata
env STRATA_VK_VALIDATION=1 ./build-vk/bin/anystrata-gguf-vk \
  --model models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-patched.gguf \
  --tokens 1,2,3 --max-new 5 2>&1 | tee /tmp/debug.log
```

## 🔍 Find Key Errors

```bash
# All validation errors
grep "Validation Error" /tmp/debug.log

# GPUVM faults with context  
grep -B 5 -A 5 "GPUVM fault" /tmp/debug.log

# Buffer/descriptor issues
grep -E "VkDescriptorBufferInfo|offset.*buffer" /tmp/debug.log
```

## 🎯 Current Issue Focus

**Problem**: D2H copy fails in moe_router() → copy2()  
**Location**: After hyper-connections work, during router logits transfer  
**Likely cause**: Buffer allocation or descriptor setup issue for rl_ region

### Next Debugging Steps:
1. Add logging to rl_ buffer allocation in engine.cpp
2. Add logging inside vk::copy_d2h() in vk_runtime.cpp  
3. Check if piece_direct() returns valid pointer
4. Verify descriptor set bindings are correct

## 📋 Common Commands

```bash
# Check Vulkan setup
vulkaninfo --summary

# Validate shader (if you extract .spv files)
spirv-val shader.spv --target-env vulkan1.3

# Disassemble shader for inspection
spirv-dis shader.spv > shader.asm

# Full debug with all layers
env VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
    STRATA_VK_VALIDATION=1 ./your_app [args]
```

## 🎯 Success Criteria

✅ Shader validation errors GONE (fixed with VK_API_VERSION_1_3)  
✅ Hyper-connections execute successfully  
❌ D2H copy still fails - THIS IS WHAT TO DEBUG NEXT

The infrastructure is ready - focus on the buffer allocation and descriptor setup for the MoE router logits!