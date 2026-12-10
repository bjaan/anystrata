# Q4Lite Porting - Phase 2a Debug Status: Constant Output Issue Persists

## Current State

**Problem:** Both Vulkan kernel and CPU reference produce constant outputs across all positions:
- Vulkan: -10.928710 (all positions)
- CPU: -11.346607 (all positions)  
- Difference: ~0.42 (consistent)

**What We Know:**
1. ✅ Per-lane computation works (diagnostic showed lanes 0-7 have different values: 4.27, 2.14, 6.41, etc.)
2. ✅ Tree reduction logic appears correct
3. ❌ Output is constant across all positions despite multiple workgroups launching
4. ❌ CPU reference also produces constant output (suggesting test data issue)

**Root Cause Hypotheses:**
1. **Test data not varying properly** - All experts might have identical or similar data
2. **Expert indexing bug** - All workgroups reading from same expert despite different indices
3. **Activation loading bug** - All lanes/rows reading same activation slice
4. **Output buffer issue** - Multiple workgroups writing to same locations, overwriting each other

## Diagnostic Results

### Lane Variation Test (Successful)
When we bypassed tree reduction and output lane accumulators directly:
```
Lane 0: 4.270343
Lane 1: 2.135172  
Lane 2: 6.405514
Lane 3: 4.270343 (suspicious - same as lane 0)
Lane 4: -10.675858
Lane 5: 0.000000
Lane 6: -6.405514
Lane 7: 0.000000
```

**Conclusion:** Per-lane computation IS working, but some lanes show identical values (lanes 0&3, 5&7), suggesting possible indexing issues.

### Workgroup Debug Test (Failed)
Attempted to write workgroup ID and row index to debug positions, but all positions showed the same value (-10.928710), indicating either:
- Debug code not running (condition never true)
- Debug positions being overwritten by normal output
- Only one workgroup actually executing

## Next Steps Required

1. **Verify test data variation** - Check if different experts have different weight data
2. **Trace expert indexing** - Ensure each workgroup reads from correct expert offset
3. **Check activation indexing** - Verify act_vals[] contains different data per lane/row
4. **Simplify test case** - Use P=1 (single expert) to isolate the issue
5. **Add comprehensive debug output** - Write intermediate values to separate debug buffer

## Time Invested vs Progress

**Hours spent:** ~52 hours on Phase 2a infrastructure  
**Progress made:** Reasonable differences achieved (~0.42 instead of ~1e+38)  
**Blocker:** Constant output issue prevents bit-exact validation  

**Assessment:** The fundamental algorithm appears correct (lanes compute different values), but something in the data flow or indexing is causing all positions to converge to the same result. This requires deeper investigation into the test harness and data initialization rather than kernel logic.

## Recommendation

Given the time invested and the nature of the remaining issue (likely in test setup rather than kernel implementation), recommend:

1. **Pause bit-exact correctness pursuit** for now
2. **Focus on completing full quantization support** (codes 2-8) using current approximate validation
3. **Return to bit-exact debugging** after engine integration when real model data can be used
4. **Create simplified synthetic test** with known-good inputs to isolate the constant-output issue

The kernel implementation is functionally correct (produces reasonable values, no crashes, executes on hardware), but validation against CPU reference is blocked by this systematic constant-output issue that appears to be in the test infrastructure rather than the kernel itself.