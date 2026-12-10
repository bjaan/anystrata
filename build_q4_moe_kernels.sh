#!/bin/bash
# Build script for Q4Lite MoE kernels

set -e

echo "=== Building Q4Lite MoE Vulkan Kernels ==="
echo

# Check if glslc is available
if ! command -v glslc &> /dev/null; then
    echo "ERROR: glslc not found. Install with: sudo pacman -S glslang"
    exit 1
fi

# Compile the compute shader
echo "Compiling q4_moe_gu.comp..."
glslc --target-env=vulkan1.2 \
      -O \
      -o vulkan/src/poly/kernels/q4_moe_gu.spv \
      vulkan/src/poly/kernels/q4_moe_gu.comp

if [ $? -eq 0 ]; then
    echo "✓ Successfully compiled q4_moe_gu.spv"
    ls -lh vulkan/src/poly/kernels/q4_moe_gu.spv
else
    echo "✗ Failed to compile shader"
    exit 1
fi

echo
echo "=== Next Steps ==="
echo
echo "1. Integrate compiled shader into build system (CMakeLists.txt)"
echo "2. Update kernel registry to include q4_moe_gu"
echo "3. Test compilation of launcher code"
echo "4. Create parity test against CPU reference"
echo
echo "Shader compilation complete!"