#!/bin/bash
# Vulkan Debugging Setup for Qwen4-35B-A3B on BC-250
# This script sets up proper Vulkan debugging infrastructure

set -e

echo "=== Vulkan Debugging Setup ==="
echo

# Check required tools
echo "Checking required tools..."
MISSING_TOOLS=()

for tool in vulkaninfo spirv-val spirv-dis glslangValidator; do
    if ! command -v $tool &> /dev/null; then
        MISSING_TOOLS+=("$tool")
    fi
done

if [ ${#MISSING_TOOLS[@]} -gt 0 ]; then
    echo "ERROR: Missing required tools: ${MISSING_TOOLS[*]}"
    echo "Install with: sudo pacman -S vulkan-tools glslang spirv-tools"
    exit 1
fi

echo "✓ All required tools found"
echo

# Check validation layers
echo "Checking Vulkan validation layers..."
if [ ! -f /usr/lib/libVkLayer_khronos_validation.so ]; then
    echo "ERROR: Khronos validation layer not found"
    echo "Install with: sudo pacman -S vulkan-validation-layers"
    exit 1
fi

echo "✓ Validation layers available"
echo

# Set environment variables for debugging
export VK_LAYER_PATH=/usr/lib
export VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
export STRATA_VK_VALIDATION=1

echo "=== Environment Variables Set ==="
echo "VK_LAYER_PATH=$VK_LAYER_PATH"
echo "VK_INSTANCE_LAYERS=$VK_INSTANCE_LAYERS"
echo "STRATA_VK_VALIDATION=$STRATA_VK_VALIDATION"
echo

# Test basic Vulkan functionality
echo "Testing Vulkan device detection..."
if vulkaninfo --summary 2>/dev/null | grep -q "GPU id"; then
    echo "✓ Vulkan device detected"
else
    echo "WARNING: Could not detect Vulkan device"
fi
echo

# Create debug output directory
DEBUG_DIR="/tmp/qwen4_vulkan_debug_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$DEBUG_DIR"
echo "Debug output directory: $DEBUG_DIR"
echo

cat << EOF
=== Debugging Setup Complete ===

To run with full Vulkan debugging:

1. Build the project:
   cd /home/bert/anystrata/build-vk
   make -j\$(nproc) anystrata-gguf-vk

2. Run with validation enabled:
   cd /home/bert/anystrata
   env STRATA_VK_VALIDATION=1 ./build-vk/bin/anystrata-gguf-vk \\
     --model models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-patched.gguf \\
     --tokens 1,2,3 --max-new 5 2>&1 | tee $DEBUG_DIR/debug.log

3. Analyze the log for validation errors:
   grep -E "Validation Error|GPUVM fault" $DEBUG_DIR/debug.log

4. For SPIR-V shader debugging, extract and validate shaders:
   # Shaders are embedded in binary, but you can dump them if needed
   # Use spirv-val to validate individual .spv files if available

=== Additional Debugging Tools ===

- vulkaninfo: Show Vulkan device information
- spirv-val: Validate SPIR-V binaries  
- spirv-dis: Disassemble SPIR-V to text
- glslangValidator: Validate GLSL shaders before compilation

=== Next Steps for Qwen4 Debugging ===

The current issue is in copy2() D2H transfer. To debug further:

1. Add more detailed logging inside vk::copy_d2h()
2. Check buffer allocation for rl_ region
3. Verify descriptor set bindings are correct
4. Consider using RenderDoc or similar GPU debugger if available

EOF