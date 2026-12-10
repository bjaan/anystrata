# Qwen4 Fix Implementation - Status Update

## What We Did

Modified `src/poly/qwen4.cpp` to force dequantization of fused tensors by changing from `mat()` (which uses `kAnyMat`) to direct `upload()` call with `kF32`:

```cpp
// Before:
B.hc_attn_down_inject = mat("hc_attn_down_inject.weight", ...);

// After:
B.hc_attn_down_inject = upload(down_inject_t, ..., kF32);
```

Applied the same fix to both attention and FFN down_inject tensors.

## Current Status

### ✅ What Works
- Code compiles successfully
- Pass 0 (sizing) completes without errors
- Pass 1 starts loading tensors

### ❌ What's Still Wrong
- Tensor type shows as `0` (F32) instead of BF16 after upload with `kF32`
- Program still crashes when trying to inspect device memory from host
- NaN issue in gr_down_qwen4 output likely persists

## Analysis

The type showing as `0` suggests one of:

1. **Dequantization isn't happening** - The `kF32` parameter might not trigger the expected dequant->BF16 conversion path
2. **Type field not updated** - The Dev struct's type field might not be set correctly after dequantization
3. **Different code path** - There might be a different upload path being taken that we're not seeing

## Next Steps

### Option 1: Add Debug Output to Upload Function
Add logging inside `Engine::upload()` to see which branch is being taken and what type is actually produced.

### Option 2: Check if kF32 Actually Produces BF16
Review the upload function logic more carefully to confirm that `kF32` with quantized input produces BF16 output.

### Option 3: Try Different Approach
Instead of relying on upload's dequantization, we could:
- Load as Q8_0 (as_is=true)
- Dequantize explicitly in gr_read_qwen4_vk.cpp before using
- Or modify the kernel to handle Q8_0 directly

## Conclusion

The fix attempt is on the right track (forcing dequantization), but there's still an issue with how the dequantization is being triggered or reported. Need to add more debug output to understand what's actually happening during upload.

The core insight remains valid: **we need BF16 data for the kernel, but we're getting either Q8_0 or F32 instead**.