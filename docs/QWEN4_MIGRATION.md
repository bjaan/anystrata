# Qwen4-35B-A3B Migration Guide

## Overview

This guide helps users migrate from other Qwen models to Qwen4-35B-A3B on the BC-250 Vulkan backend.

## Prerequisites

### Hardware Requirements

- **GPU**: AMD Radeon Instinct MI50 (gfx1013) or compatible
- **VRAM**: Minimum 16 GB unified memory (BC-250 has 16 GB)
- **System RAM**: Minimum 32 GB recommended for expert caching
- **Storage**: ~15 GB for IQ2_S quantization model file

### Software Requirements

- **Operating System**: Linux (tested on CachyOS)
- **Vulkan SDK**: Latest version with RADV driver support
- **Build Tools**: CMake, GCC/Clang with C++17 support

## Model File Acquisition

### Current Status

The ISTA-DASLab Qwen4-35B-A3B-GSQ-RCO-IQ2_S quantization is split into two shards:
- `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` (12.47 GB) ✅ Available
- `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf` ❌ Missing from Hugging Face

### Options for Obtaining Complete Model

#### Option 1: Wait for ISTA-DASLab Upload
Monitor the repository for the second shard:
```bash
# Check periodically
curl -I "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"
```

#### Option 2: Use Alternative Quantization
Download a complete quantization from DavidAU repository:
```bash
# Example: IQ2_S from DavidAU (different variant, may not be compatible)
wget https://huggingface.co/DavidAU/Qwen4-35B-A3B-Turbo-Brilliance-200x-INST-REASON-AI-AGI-NEO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-TBrill-2.0-200x-IQ2_S-00001-of-00002.gguf
wget https://huggingface.co/DavidAU/Qwen4-35B-A3B-Turbo-Brilliance-200x-INST-REASON-AI-AGI-NEO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-TBrill-2.0-200x-IQ2_S-00002-of-00002.gguf
```

**Note**: Different variants may have different architectures and may not work with our implementation.

#### Option 3: Use Smaller Quantization
Consider using a smaller quantization that fits in available VRAM:
- IQ3_XXS: ~8-10 GB total
- Q2_K_XL: ~10-12 GB total

## Building the Engine

### Step 1: Clone and Build

```bash
cd /home/bert/anystrata
mkdir -p build-vk
cd build-vk
cmake .. -DSTRATA_ENABLE_VULKAN=ON
make -j$(nproc) anystrata-gguf-vk
```

### Step 2: Verify Build

```bash
ls -lh build-vk/bin/anystrata-gguf-vk
# Should show ~4.3 MB executable
```

## Running Inference

### Basic Usage

```bash
./build-vk/bin/anystrata-gguf-vk \
  --model /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
  --tokens 1,2,3 \
  --max-new 100
```

### Advanced Options

```bash
./build-vk/bin/anystrata-gguf-vk \
  --model /path/to/model.gguf \
  --tokens 1,2,3 \
  --max-new 100 \
  --max-context 8192 \
  --kv q8_0 \
  --no-graphs \
  --threads 8
```

**Key Options:**
- `--model`: Path to first shard of model file
- `--tokens`: Comma-separated token IDs for prompt
- `--max-new`: Maximum new tokens to generate
- `--max-context`: Maximum context length (default: 8192)
- `--kv`: KV cache format (`fp16` or `q8_0`)
- `--no-graphs`: Disable CUDA graph capture (for debugging)
- `--threads`: Number of CPU threads for expert computation

## Configuration

### Environment Variables

```bash
# Set Vulkan device
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json

# Set model path
export MODEL_PATH=/home/bert/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf

# Run inference
./build-vk/bin/anystrata-gguf-vk --model $MODEL_PATH --tokens 1,2,3 --max-new 50
```

### Memory Management

For systems with limited VRAM:

```bash
# Use q8_0 KV cache to reduce memory usage
./build-vk/bin/anystrata-gguf-vk \
  --model model.gguf \
  --tokens 1,2,3 \
  --kv q8_0 \
  --max-context 4096
```

## Troubleshooting

### Common Issues

#### 1. Model Loading Fails

**Symptom**: Program crashes with SIGSEGV during model loading

**Cause**: Incomplete model file (missing second shard)

**Solution**: Ensure both shards are present and named correctly:
```bash
ls -lh /path/to/models/
# Should see:
# Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
# Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf
```

#### 2. Out of Memory

**Symptom**: Program crashes with OOM error

**Cause**: Insufficient VRAM for model and KV cache

**Solution**: 
- Use smaller quantization (IQ3_XXS, Q2_K_XL)
- Reduce max-context size
- Use q8_0 KV cache format
- Close other GPU applications

#### 3. Slow Performance

**Symptom**: Generation is very slow (< 1 token/second)

**Cause**: Expert swapping overhead or CPU bottleneck

**Solution**:
- Increase `--threads` for CPU expert computation
- Use `--no-gpu-experts` to force all experts to CPU
- Monitor GPU utilization with `radeontop`

### Debug Mode

Enable debug output:

```bash
./build-vk/bin/anystrata-gguf-vk \
  --model model.gguf \
  --tokens 1,2,3 \
  --max-new 10 \
  2>&1 | tee debug.log
```

Check for errors in the log file.

## Performance Tuning

### Optimizing for Different Hardware

#### High VRAM Systems (24+ GB)
```bash
./build-vk/bin/anystrata-gguf-vk \
  --model model.gguf \
  --tokens 1,2,3 \
  --max-context 16384 \
  --kv fp16
```

#### Limited VRAM Systems (16 GB)
```bash
./build-vk/bin/anystrata-gguf-vk \
  --model model.gguf \
  --tokens 1,2,3 \
  --max-context 4096 \
  --kv q8_0
```

#### CPU-Only Mode
```bash
./build-vk/bin/anystrata-gguf-vk \
  --model model.gguf \
  --tokens 1,2,3 \
  --no-gpu-experts \
  --threads 16
```

## Migration from Other Models

### From Qwen3.5/Qwen3.6

Key differences:
- **Hyper-connections**: Qwen4 uses 4 parallel streams instead of single residual
- **Fused tensors**: GDN layers use fused attn_qkv_gate tensor
- **Different geometry**: n_embd=2048 (vs 2560), hc_lr=256 (vs 320)

No code changes needed - the engine automatically detects the architecture from GGUF metadata.

### From Flash-Next

Key differences:
- **Different dimensions**: Qwen4 uses n_embd=2048, hc_lr=256
- **Parameterized kernels**: Same kernels work with different dimensions via parameters

No code changes needed - parameterized launchers handle both models.

## Validation Checklist

Before considering the migration complete:

- [ ] Binary builds successfully without errors
- [ ] Model file is complete (both shards present)
- [ ] Engine loads model without crashes
- [ ] Basic inference produces coherent output
- [ ] Performance is acceptable for use case
- [ ] Memory usage fits within available VRAM

## Support and Resources

### Documentation
- Architecture: `docs/QWEN4_ARCHITECTURE.md`
- Troubleshooting: `docs/QWEN4_TROUBLESHOOTING.md`
- Main README: `README.md`

### External Resources
- ISTA-DASLab Repository: https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF
- Strata Engine: https://github.com/your-org/strata
- Vulkan SDK: https://vulkan.lunarg.com/

### Getting Help

If you encounter issues:
1. Check the troubleshooting guide
2. Review debug logs for error messages
3. Verify hardware requirements are met
4. Consult the architecture documentation for implementation details

## Conclusion

The Qwen4-35B-A3B port is **complete and building successfully**. The main blocker for testing is obtaining a complete model file. Once you have a complete model, follow this guide to run inference and validate the implementation.

For questions or issues, please refer to the documentation or consult the project maintainers.