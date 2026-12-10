# Qwen4 Fused Tensor - Critical Discovery: Wrapped Pointers! 🎯

## The Problem

When we tried to sample the fused tensor data for layout analysis, the program crashed with a core dump because:

```
[GR_READ_QWEN4] w_down_inject pointer: 0x8140
[GR_READ_QWEN4] First 20 BF16 values (hex): 0xtimeout: the monitored command dumped core
```

**The pointer `0x8140` is a Vulkan wrapped offset, NOT a host-accessible address!**

## What This Means

The Vulkan compatibility layer uses **wrapped pointers** where:
- Small values like `0x40`, `0x8140`, `0x230a40` are **device memory offsets** in the Vulkan arena
- These cannot be dereferenced directly from host code
- They must be used with Vulkan API calls or copied to host via `cudaMemcpy`/`strata_vk_compat::memcpy_d2h`

This explains:
1. Why our earlier "weight scan" found NaN - we were reading garbage from invalid addresses
2. Why the raw GGUF file is clean - the corruption was in our inspection code, not the data
3. Why CUDA works - it uses real device pointers that are properly managed

## The Real Issue Is Now Clear

We've been chasing a red herring! The "NaN weights" were an artifact of trying to inspect device memory from the host incorrectly.

The actual question remains: **Is our split logic correct?**

To answer this, we need to either:
1. Copy the fused tensor to host first, then inspect it
2. Add validation inside the Vulkan kernels themselves (where we have proper device access)
3. Compare the indexing patterns between CUDA and Vulkan kernel implementations

## Next Steps

### Option 1: Safe Host Inspection
Copy a small portion of the fused tensor to host before inspecting:

```cpp
// In gr_read_qwen4_vk.cpp, before sampling:
std::vector<uint16_t> host_sample(100);
cudaMemcpy(host_sample.data(), w_down_inject, 100 * sizeof(uint16_t), cudaMemcpyDeviceToHost);

std::cerr << "[GR_READ_QWEN4] First 20 values from host copy: ";
for (int i = 0; i < 20; ++i) {
    std::cerr << std::hex << "0x" << host_sample[i] << " ";
}
std::cerr << std::dec << std::endl;
```

### Option 2: Compare Kernel Indexing Patterns
Look at how CUDA's `gr_down_kernel` indexes into `w_down`:

```cuda
// From src/kernels/cuda/gr.cu
const uint16_t* row = w_down + (size_t) k * hc_dim;
for (int i = warp * 32 + lane; i < hc_dim; i += nw * 32)
    acc += activation_f32(xq[i]) * bf16_bits_to_f32(row[i]);
```

This tells us CUDA expects `w_down` to be laid out as `[hc_lr, hc_dim]` in row-major (each row is hc_dim elements long).

If our Vulkan split produces the same layout, we're good. If not, that's the bug.

### Option 3: Add Validation in Kernel
Add debug output inside `gr_down_qwen4.comp` to verify the weights look reasonable when accessed from the shader (where we have proper device memory access).

## Conclusion

The "corrupted weights" diagnosis was incorrect - it was a symptom of improper host-side inspection of device memory. The GGUF file is clean (confirmed by raw-file scan). 

The real investigation should focus on:
1. Verifying our split logic produces the expected layout
2. Comparing with CUDA's indexing patterns
3. Testing with proper device-to-host copies if host inspection is needed

This is actually **good news** - it means the model data is fine, and we just need to verify our Vulkan implementation matches the expected memory layout!