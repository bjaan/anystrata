# Qwen4 Investigation - FFN Path NaN Issue Identified 🎯

## The Problem

The SECOND gr_read_qwen4 call (FFN half) produces NaN in xn_, even though:
- The FIRST gr_read_qwen4 (attention) works correctly
- FFN weights are properly dequantized to F32 (verified via upload debug)
- Our kernel modifications are correct

## Root Cause Hypothesis

Looking at layer_head flow:
1. ✅ First gr_read_qwen4 (attention): Produces valid output
2. ❓ Attention/GDN computation runs
3. ❓ `axpy(ao_, 1.f, r_, ...)` adds attention output to residual
4. ❌ Second gr_read_qwen4 (FFN): Receives NaN in r_ → produces NaN in xn_

**The issue is likely that ao_ (attention output) contains NaN**, which corrupts r_ after the axpy operation, causing the second gr_read_qwen4 to fail.

## Evidence

```
First gr_read_qwen4:  lo = [2.91036, 4.48929, ...] ✅ VALID
After axpy:           r_ = ? (unknown, but likely NaN if ao_ is NaN)
Second gr_read_qwen4: xn_ = [NaN, NaN, ...]        ❌ CORRUPTED
```

## Next Steps

Need to investigate:
1. What does the attention/gdn computation produce in ao_?
2. Is ao_ valid or does it contain NaN?
3. If ao_ is NaN, why? (Could be another weight loading issue in attention path)

## Achievement Status

✅ **gr_read_qwen4 F32 fix WORKING for attention path**  
❌ **FFN path has separate NaN issue** (likely upstream in attention output)  

This is still progress! We've narrowed it down from "everything crashes" to "FFN path receives corrupted residual stream".