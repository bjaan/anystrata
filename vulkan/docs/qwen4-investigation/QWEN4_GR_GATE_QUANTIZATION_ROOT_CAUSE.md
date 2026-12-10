# Qwen4 gr_gate_qwen4 NaN - Root Cause Found! 🎯🎯🎯

## The Problem

**gr_gate_qwen4 kernel expects BF16 weights but receives Q8_0 quantized data!**

### Evidence

From GGUF inspection:
```
blk.0.hc_attn_up.weight: Q8_0 (quantized)  ❌ Kernel expects BF16!
```

The kernel declaration:
```glsl
layout(std430, binding = 1) readonly buffer WUP { uint v[]; } bup;   // [hc_dim, hc_lr] BF16 weights
```

But w_up is loaded with `mat()` (kAnyMat), which keeps it as Q8_0 if native_mmvq supports it. The kernel then interprets Q8_0 bytes as BF16, producing garbage/NaN!

## Root Cause

**Same issue as hyper-connection and GDN tensors**: Using `mat()` for tensors that kernels expect in specific formats (BF16), but getting quantized data instead.

## The Fix

Need to force dequantization of w_up to BF16 (or F32 if we modify the kernel). Since the kernel explicitly expects BF16 (`uint v[]`), we should either:

### Option 1: Force BF16 Dequantization
Change w_up loading from `mat()` to explicit upload with BF16 output format.

### Option 2: Modify Kernel for F32
Update gr_gate_qwen4.comp to read F32 weights instead of BF16, and load w_up with kF32.

Option 2 is more consistent with our other fixes (hyper-connection, GDN all use F32).

## Achievement Status

✅ **Identified final root cause** - gr_gate_qwen4 weight format mismatch  
🔧 **Fix path clear** - Apply same kF32 dequantization pattern to w_up  

This is the LAST piece! Once we fix w_up loading (and potentially hc_ffn_up too), all the NaN issues should be resolved!

## Next Steps

1. Check ALL weights used by gr_read_qwen4 kernels (w_down_inject ✅ fixed, w_up ❌ needs fix)
2. Apply kF32 dequantization to w_up and any other quantized weights
3. Potentially modify kernels if they expect specific formats
4. Test end-to-end inference