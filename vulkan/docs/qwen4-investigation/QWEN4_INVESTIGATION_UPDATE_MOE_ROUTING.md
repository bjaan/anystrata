# Qwen4 Investigation - Updated Understanding 🎯

## Critical Discovery

The crash is NOT in layer_tail or inter-layer data flow as I initially thought. Instead:

### What Actually Happens

1. ✅ **Layer 0's gr_read_qwen4 completes successfully** (we saw valid `lo` values)
2. ✅ **layer_head() for layer 0 completes successfully** 
3. ❌ **MoE routing produces NaN scores** → garbage expert indices → core dump

### The Real Issue

The NaN is appearing in the **MoE router scores**, not in the residual stream flowing between layers. This means:

- Our gr_read_qwen4 F32 fix IS working (layer 0 output is valid)
- But something AFTER gr_read_qwen4 and BEFORE/DURING MoE routing is producing NaN
- The crash happens during expert selection, not during layer transition

## Evidence

```
[QWEN4_LAYER_HEAD] Completed successfully for il=0     ✅ Layer head done!
[BATCHED_DEBUG] batched(): ... => false                 ✅ Not batched
[RUN_DEBUG] Calling moe() for il=0                      ✅ Starting MoE
[MOE_DEBUG] First few routing scores: -nan -nan ...    ❌ ROUTING SCORES ARE NaN!
[MOE_DEBUG] Processing expert k=0, ids[0]=-1945971777  ❌ Garbage index
timeout: the monitored command dumped core              ❌ CRASH!
```

## What This Means

The investigation path changed:
- ❌ NOT an inter-layer residual stream issue (layer_tail never reached)
- ✅ IS a MoE routing input issue (something corrupting router input)
- ✅ Our gr_read_qwen4 fix is still valid and working

## Next Steps

Need to investigate:
1. What feeds into the MoE router? (Should be xn_ or similar from gr_read_qwen4 output)
2. Is there a transformation between gr_read_qwen4 output and router input that introduces NaN?
3. Are there other operations happening between layer_head completion and moe() call?

## Achievement Status Update

✅ **gr_read_qwen4 F32 fix WORKING** - Layer 0 produces valid output  
✅ **layer_head() completes successfully** - No crash in attention/FFN computation  
❌ **MoE routing has NaN input** - Separate issue from gr_read_qwen4  

This is still progress! We've isolated the problem to a specific stage (MoE routing) rather than it being a mysterious end-to-end failure.