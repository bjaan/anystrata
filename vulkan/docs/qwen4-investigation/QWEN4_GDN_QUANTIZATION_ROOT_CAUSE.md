# Qwen4 GDN NaN - Root Cause Found! 🎯🎯🎯

## The Problem

**GDN tensors are staying in quantized format instead of being dequantized!**

### Evidence

From GGUF file inspection:
```
blk.0.attn_qkv_gate.weight: IQ4_XS (quantized)  ❌
blk.0.ssm_beta_alpha.weight: BF16               ✅
blk.0.ssm_out.weight: Q5_K (quantized)          ❌
```

These are loaded with `mat()` which uses `kAnyMat`, and since IQ4_XS and Q5_K might be supported by native_mmvq, they stay quantized (`as_is=true`). But the GDN kernels expect dequantized F32/BF16 data!

## Root Cause

**Same issue as hyper-connection tensors**: Using `mat()` (kAnyMat) for tensors that need explicit dequantization.

The GDN computation calls:
```cpp
lin(B.wqkv_gate, xn_, proj_, n, xq_);  // wqkv_gate is IQ4_XS!
lin(B.alpha, xn_, alpha_, n, xq_);      // alpha might be OK (BF16)
lin(B.beta, xn_, beta_, n, xq_);        // beta = alpha (same tensor)
```

When `lin()` tries to use quantized weights with kernels expecting F32/BF16, it produces NaN.

## The Fix

Change GDN tensor loading from `mat()` to explicit `upload(..., kF32)` like we did for hyper-connection tensors:

```cpp
// Before:
B.wqkv_gate = mat("attn_qkv_gate.weight", n_embd_, conv_dim_ + d_inner_);

// After:
const TensorInfo* wqkv_t = tensor(il, "attn_qkv_gate.weight");
if (wqkv_t) {
    B.wqkv_gate = upload(wqkv_t, blk(il, "attn_qkv_gate.weight"),
                        n_embd_, conv_dim_ + d_inner_, kF32);
}
```

Apply the same fix to:
- `attn_qkv_gate.weight` (IQ4_XS → F32)
- `ssm_out.weight` (Q5_K → F32)
- Any other quantized GDN tensors

## Achievement Status

✅ **Hyper-connection F32 fix WORKING**  
❌ **GDN has same quantization issue** - now identified!  
🔧 **Fix is clear**: Apply same kF32 dequantization to GDN tensors  

This is the FINAL piece needed! Once we fix GDN tensor loading, Qwen4 inference should work end-to-end!

## Next Steps

1. Modify qwen4.cpp to use explicit upload with kF32 for GDN tensors
2. Rebuild and test
3. Verify NaN is eliminated throughout the pipeline
4. Test full inference completion