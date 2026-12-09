# Qwen4-35B-A3B Troubleshooting Guide

## Common Issues and Solutions

### 1. Model Loading Failures

#### Issue: Program Crashes with SIGSEGV During Loading

**Symptoms:**
```
Segmentation fault (core dumped)
Exit code: 139
```

**Cause:** Incomplete model file - second shard missing or corrupted

**Diagnosis:**
```bash
# Check if both shards exist
ls -lh /path/to/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/

# Expected output:
# Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf  (12.47 GB)
# Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf  (~20 GB)
```

**Solution:**
1. Verify both shards are present and have correct sizes
2. Re-download missing shard from source
3. Ensure naming convention matches: `*-00001-of-00002.gguf` and `*-00002-of-00002.gguf`

#### Issue: "the GGUF has no qwen4exp.hyper_connection.count"

**Symptoms:**
```
strata-poly: the GGUF has no qwen4exp.qwen4exp.hyper_connection.count
```

**Cause:** Incorrect metadata key lookup (double prefix)

**Solution:** This was fixed in the implementation. Ensure you're using the latest build:
```bash
cd /home/bert/anystrata/build-vk
make -j$(nproc) anystrata-gguf-vk
```

### 2. Memory Issues

#### Issue: Out of Memory (OOM) Error

**Symptoms:**
```
std::bad_alloc
Killed
```

**Cause:** Insufficient VRAM for model and KV cache

**Diagnosis:**
```bash
# Check available VRAM
radeontop -d - -l 1

# Or check system memory
free -h
```

**Solutions:**

1. **Use smaller quantization:**
   ```bash
   # IQ3_XXS is smaller than IQ2_S
   ./build-vk/bin/anystrata-gguf-vk --model model-iq3xxs.gguf ...
   ```

2. **Reduce context length:**
   ```bash
   ./build-vk/bin/anystrata-gguf-vk \
     --model model.gguf \
     --max-context 4096 \
     ...
   ```

3. **Use q8_0 KV cache:**
   ```bash
   ./build-vk/bin/anystrata-gguf-vk \
     --model model.gguf \
     --kv q8_0 \
     ...
   ```

4. **Force CPU expert computation:**
   ```bash
   ./build-vk/bin/anystrata-gguf-vk \
     --model model.gguf \
     --no-gpu-experts \
     --threads 16 \
     ...
   ```

#### Issue: VRAM Fragmentation

**Symptoms:** Intermittent OOM errors even with sufficient total VRAM

**Cause:** Memory fragmentation from repeated allocations

**Solution:** Restart the application to reset memory allocator state.

### 3. Performance Issues

#### Issue: Slow Generation (< 1 token/second)

**Symptoms:** Very slow inference speed

**Diagnosis:**
```bash
# Monitor GPU utilization in another terminal
radeontop

# Check CPU usage
top -p $(pgrep anystrata-gguf-vk)
```

**Solutions:**

1. **Increase CPU threads for experts:**
   ```bash
   ./build-vk/bin/anystrata-gguf-vk \
     --model model.gguf \
     --threads 16 \
     ...
   ```

2. **Disable CUDA graphs (debugging):**
   ```bash
   ./build-vk/bin/anystrata-gguf-vk \
     --model model.gguf \
     --no-graphs \
     ...
   ```

3. **Check for thermal throttling:**
   ```bash
   watch -n 1 "cat /sys/class/drm/card0/device/hwmon/hwmon*/temp1_input"
   ```

4. **Verify GPU driver is up to date:**
   ```bash
   vulkaninfo --summary | grep driverInfo
   ```

#### Issue: High Latency on First Token

**Symptoms:** Long delay before first token appears

**Cause:** Model loading and initialization overhead

**Explanation:** This is normal behavior. The first token includes:
- Model file reading from disk
- Tensor upload to VRAM
- Workspace buffer allocation
- Initial computation setup

Subsequent tokens should be faster as everything is already loaded.

### 4. Build Issues

#### Issue: Compilation Errors

**Symptoms:**
```
error: 'xxx' was not declared in this scope
```

**Cause:** Missing includes or outdated code

**Solution:**
```bash
cd /home/bert/anystrata
git pull  # Update to latest code
cd build-vk
cmake ..
make -j$(nproc) anystrata-gguf-vk
```

#### Issue: Linker Errors

**Symptoms:**
```
undefined reference to `strata::kernels::gr_read_qwen4'
```

**Cause:** Source files not added to CMakeLists.txt

**Solution:** Verify CMakeLists.txt includes all Qwen4 source files:
```cmake
set(VK_POLY_ENGINE_SRC
  ...
  ${STRATA_ROOT}/src/poly/qwen4.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/poly/kernels/gr_read_qwen4_vk.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels/gr_norm_qwen4_vk.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels/gr_silu_qwen4_vk.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/pack/kernels/gr_write_qwen4_vk.cpp
  ...
)
```

Then rebuild:
```bash
cd build-vk
cmake ..
make -j$(nproc) anystrata-gguf-vk
```

### 5. Runtime Errors

#### Issue: "the GGUF has no qwen4exp.full_attention_interval"

**Cause:** Incorrect metadata key path

**Solution:** This was fixed in the implementation. The correct key is `full_attention_interval` (not `attention.full_attention_interval`). Ensure you're using the latest build.

#### Issue: Incorrect Output or Garbage Text

**Symptoms:** Model generates nonsense or random characters

**Possible Causes:**
1. Incomplete model file
2. Wrong quantization format
3. Memory corruption
4. Bug in implementation

**Diagnosis:**
```bash
# Run with debug output
./build-vk/bin/anystrata-gguf-vk \
  --model model.gguf \
  --tokens 1,2,3 \
  --max-new 10 \
  2>&1 | tee debug.log

# Check for errors in log
grep -i error debug.log
```

**Solutions:**
1. Verify model file integrity (checksums if available)
2. Try different quantization
3. Run with `--no-graphs` to rule out graph capture issues
4. Report bug with debug log attached

### 6. Vulkan-Specific Issues

#### Issue: Vulkan Device Not Found

**Symptoms:**
```
ERROR: vkCreateInstance: VK_ERROR_INCOMPATIBLE_DRIVER
```

**Cause:** Vulkan SDK not installed or RADV driver not available

**Solution:**
```bash
# Install Vulkan SDK and RADV driver
sudo pacman -S vulkan-radeon vulkan-headers vulkan-tools  # Arch Linux
# Or equivalent for your distribution

# Verify installation
vulkaninfo --summary
```

#### Issue: GPU Not Detected

**Symptoms:** Engine falls back to CPU or fails to initialize

**Diagnosis:**
```bash
# List available Vulkan devices
vulkaninfo | grep deviceName

# Should show "AMD Radeon Instinct MI50" or similar
```

**Solution:**
1. Ensure AMDGPU driver is loaded: `lsmod | grep amdgpu`
2. Check GPU is visible: `lspci | grep VGA`
3. Verify permissions: user in `video` group

### 7. Debugging Techniques

#### Enable Verbose Logging

```bash
./build-vk/bin/anystrata-gguf-vk \
  --model model.gguf \
  --tokens 1,2,3 \
  --max-new 10 \
  2>&1 | tee verbose.log
```

#### Use GDB for Crash Analysis

```bash
gdb --args ./build-vk/bin/anystrata-gguf-vk \
  --model model.gguf \
  --tokens 1,2,3 \
  --max-new 10

# In GDB:
(gdb) run
# When crash occurs:
(gdb) bt  # Backtrace
(gdb) quit
```

#### Monitor GPU Memory

```bash
# In separate terminal
watch -n 1 "radeontop -d - -l 1 | grep vram"
```

#### Check Tensor Loading

Add debug prints to `load_layer()` in `src/poly/qwen4.cpp`:
```cpp
void Qwen4Exp::load_layer(int il) {
    std::cerr << "Loading layer " << il << std::endl;
    // ... rest of function
}
```

Rebuild and run to see which layer causes issues.

## Getting Help

### Before Reporting Issues

1. **Check this troubleshooting guide** for common solutions
2. **Review debug logs** for error messages
3. **Verify hardware requirements** are met
4. **Test with known working configuration** if possible

### Information to Include in Bug Reports

When reporting issues, include:

1. **System information:**
   ```bash
   uname -a
   vulkaninfo --summary
   free -h
   ```

2. **Build information:**
   ```bash
   cd /home/bert/anystrata
   git log --oneline -1
   ```

3. **Command used:**
   ```bash
   # Exact command line arguments
   ```

4. **Error output:**
   ```bash
   # Full error message or crash dump
   ```

5. **Model file information:**
   ```bash
   ls -lh /path/to/model/files/
   sha256sum /path/to/model/files/*.gguf  # If checksums available
   ```

### Resources

- **Architecture Documentation:** `docs/QWEN4_ARCHITECTURE.md`
- **Migration Guide:** `docs/QWEN4_MIGRATION.md`
- **Main README:** `README.md`
- **Vulkan Documentation:** https://vulkan.lunarg.com/doc/
- **RADV Driver:** https://docs.mesa3d.org/drivers/radv.html

## Known Limitations

1. **Incomplete Model File**: ISTA-DASLab repository missing second shard
2. **No Image Support**: Multimodal features not implemented
3. **Performance Not Optimized**: Focus on correctness; tuning pending
4. **Single GPU Only**: Multi-GPU support not implemented

These limitations are documented and expected for the current implementation state.

## Conclusion

Most issues can be resolved by:
1. Ensuring complete model files
2. Verifying hardware requirements
3. Using appropriate memory settings
4. Checking debug logs for specific errors

If you continue to experience issues after trying these solutions, please report them with the detailed information requested above.