# Qwen4 MoE Crash Debugging Plan

## Current Status
- Engine loads successfully (all 41 layers)
- `layer_head()` completes successfully for layer 0
- Crash occurs immediately after, in the MoE execution path
- Core dump with no useful error message

## Hypothesis
The crash is likely in one of these areas:
1. `router_scores()` - computes routing scores
2. `route_card()` - routes on card vs host
3. MMQ operations (`Mmq::quantize`, `mmq_->mul`, `mmq_->mul_tab`)
4. `moe_sum()` - sums expert outputs
5. Memory access issues with expert weights or activations

## Debugging Strategy

### Phase 1: Add Debug Output (30 minutes)
Add strategic debug prints to narrow down the crash location:
- Before/after `router_scores()`
- Before/after `route_card()`
- Before/after each MMQ operation
- Before/after `moe_sum()`

### Phase 2: Check Memory Initialization (1 hour)
Verify that all buffers are properly initialized:
- Check if `xn_`, `rl_`, `dx_` are valid pointers
- Verify expert weight pointers (`L.exp_gate`, `L.exp_up`, `L.exp_down`)
- Check slot allocations (`L.slot[]`)

### Phase 3: Test with Simplified Input (1 hour)
Try running with minimal input to isolate the issue:
- Single token instead of batch
- Smaller context size
- Check if crash is input-dependent

### Phase 4: Check MMQ Type Support (1 hour)
Verify that the quantization types used by Qwen4 are supported:
- Check what `L.gate_type` and `L.d_type` are
- Verify `Mmq::fits()` returns true for those types
- Check if Vulkan backend has required kernels

### Phase 5: Examine Expert Loading (2 hours)
Check if experts are loaded correctly:
- Verify expert weights are in VRAM
- Check slot allocation and layout
- Verify stride calculations (`L.gu_stride`, `L.d_bytes`)

## Expected Outcome
After systematic debugging, we should be able to:
1. Identify the exact line/function where crash occurs
2. Understand why it crashes (null pointer, invalid memory, unsupported type, etc.)
3. Determine if it's a bug in our code or upstream issue
4. Propose a fix or workaround

## Time Estimate
- Total: 4-8 hours depending on complexity of the issue
- Risk: High - may require deep understanding of MoE architecture and MMQ implementation