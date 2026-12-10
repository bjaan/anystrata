# Qwen4 NaN Investigation - FILE vs LOADER: Definitive Verdict

## Question Asked
"Are you saying the GGUF is broken?"

## Answer: NO. The file is clean. Our Vulkan loader is the suspect.

## Evidence

### 1. Raw-file scan (tools/check_qwen4_hc_weights.py)
Scanned the RAW BYTES of all hyper-connection tensors for layers 0 and 1,
straight from the GGUF, using the repo's own header parser:

| Tensor | Type | Result |
|--------|------|--------|
| blk.0.hc_attn_down_inject.weight [8192, 260] | Q8_0 | CLEAN (0 NaN scales / 66560 blocks) |
| blk.0.hc_attn_norm.weight [8192] | F32 | CLEAN (0 NaN / 8192) |
| blk.0.hc_attn_up.weight [256, 8192] | Q8_0 | CLEAN |
| blk.0.hc_ffn_down_inject.weight [8192, 260] | Q8_0 | CLEAN |
| blk.0.hc_ffn_norm.weight [8192] | F32 | CLEAN |
| blk.0.hc_ffn_up.weight [256, 8192] | Q8_0 | CLEAN |
| blk.1.* (all six) | — | ALL CLEAN |

**Verdict printed by the tool:** "scanned tensors are CLEAN in the raw file ->
our Vulkan loading/splitting code is the suspect."

### 2. The device-side NaN scan was misleading
The earlier C++ scan reported ~1% NaN "weights" on the device. Two reasons that
scan cannot be trusted as a corruption signal:

a) **Layout mismatch**: the fused tensor in the file is [8192, 260] Q8_0 with
   ne0-fast ordering (down columns and inject columns interleaved per ggml's
   column-major convention). Our Vulkan split assumed `w_down = data` over a
   contiguous `[hc_lr, hc_dim]` BF16 region. If the loader dequantizes into a
   differently-shaped/strided buffer than the kernel indexes, the "weight scan"
   reads bytes that are not weights at all.

b) **BF16 bit patterns are not NaN-detectable in isolation**: any exponent-all-ones
   pattern (0x7F80-0x7FFF, 0xFF80-0xFFFF) reads as Inf/NaN when shifted into an
   FP32 word. Q8_0-dequantized output or uninitialized arena padding can contain
   such patterns without the FILE being corrupt. The raw-file scan (which decodes
   Q8_0 scales and F32 values properly) is the authoritative check — and it is clean.

### 3. Cross-backend evidence
The same GGUF runs correctly on the CUDA reference backend. A corrupt file would
fail there too.

## Conclusion

The GGUF is **NOT broken**. The NaN output from `gr_down_qwen4` comes from our
Vulkan path feeding the kernel bytes that are not the weights it expects — most
likely one of:

1. **Fused-tensor split bug**: `w_inject = w_down + hc_dim * hc_lr` assumes a
   row-major `[hc_dim, hc_lr + hc]` layout; ggml stores ne0-fast, so the inject
   region starts at a different offset and the "down" region we scan/index is
   wrong.
2. **Dequantization target mismatch**: the loader may dequantize Q8_0 into a
   buffer whose stride/shape differs from what `gr_down_qwen4.comp` indexes
   (`row = w_down + k * hc_dim`).
3. **Uninitialized arena memory** being read due to an offset error — which also
   explains why layer 0's first 100 elements looked clean (head of the region is
   initialized) while scattered "NaN" appears deeper in.

## Next Steps

1. Compare the loader's dequantized buffer layout against the kernel's indexing
   assumption (`gr_down_qwen4.comp`: `row[i] = w_down[k * hc_dim + i]`).
2. Verify how the CUDA path lays out the same fused tensor (it works, so its
   split/indexing is the reference).
3. Fix the Vulkan split/stride, re-run, and confirm `lo` comes out non-NaN.

## Tools Added

- `tools/check_qwen4_hc_weights.py` — raw-file NaN/Inf scanner (Q8_0 scales,
  F32, BF16) with layout-aware verdicts. Reusable for any GGUF tensor question.