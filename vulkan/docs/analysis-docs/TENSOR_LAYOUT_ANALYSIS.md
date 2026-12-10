# Qwen4-35B-A3B Tensor Layout Analysis

## Key Finding

The ISTA-DASLab Qwen4-35B-A3B model uses a **fused tensor layout** that differs from what the upstream Strata expects.

## Actual Tensor Names in the Model

### Hyper-Connection Tensors (All Layers)
```
blk.N.hc_attn_norm.weight          [8192]           F32
blk.N.hc_attn_down_inject.weight   [8192, 260]      Q8_0    ← FUSED (down + inject)
blk.N.hc_attn_up.weight            [256, 8192]      Q8_0

blk.N.hc_ffn_norm.weight           [8192]           F32
blk.N.hc_ffn_down_inject.weight    [8192, 260]      Q8_0    ← FUSED (down + inject)
blk.N.hc_ffn_up.weight             [256, 8192]      Q8_0
```

### GDN Layers (Non-QSA: layers 0,1,2,4,5,6,8,...)
```
blk.N.attn_qkv_gate.weight         [2048, 12288]    Q4_K/IQ4_XS  ← FUSED (QKV + gate)
blk.N.ssm_a                        [32]             F32
blk.N.ssm_beta_alpha.weight        [2048, 64]       BF16
blk.N.ssm_conv1d.weight            [4, 8192]        F32
blk.N.ssm_dt.bias                  [32]             F32
blk.N.ssm_norm.weight              [128]            F32
blk.N.ssm_out.weight               [4096, 2048]     Q4_K/Q5_K
```

### QSA Layers (layers 3,7,11,...)
```
blk.N.attn_q.weight                [2048, 8192]     Q4_K
blk.N.attn_k.weight                [2048, 512]      BF16
blk.N.attn_v.weight                [2048, 512]      BF16
blk.N.attn_output.weight           [4096, 2048]     IQ4_XS
blk.N.attn_q_norm.weight           [256]            F32
blk.N.attn_k_norm.weight           [256]            F32
blk.N.indexer.q_proj.weight        [2048, 512]      BF16
blk.N.indexer.k_proj.weight        [2048, 128]      BF16
blk.N.indexer.q_norm.weight        [128]            F32
blk.N.indexer.k_norm.weight        [128]            F32
```

### MoE Tensors (All Layers)
```
blk.N.ffn_gate_exps.weight         [2048, 512, 256] IQ1_M/IQ2_XXS/IQ2_XS/IQ3_S
blk.N.ffn_up_exps.weight           [2048, 512, 256] IQ1_M/IQ2_XXS/IQ2_XS/IQ3_S
blk.N.ffn_down_exps.weight         [512, 2048, 256] IQ2_XS/IQ3_S
blk.N.ffn_gate_inp.weight          [2048, 256]      F32
blk.N.ffn_gate_shexp.weight        [2048, 512]      Q8_0
blk.N.ffn_up_shexp.weight          [2048, 512]      Q8_0
blk.N.ffn_down_shexp.weight        [512, 2048]      Q8_0
blk.N.ffn_gate_inp_shexp.weight    [2048]           F32
```

## Differences from Upstream Strata

### What Upstream Expects (from layer.cpp line 1554)
```cpp
const char* pre[2] = {"hc_attn_", "hc_ffn_"};
// Loads: {norm, down, up, inject}.weight separately
```

### What the Model Actually Has
```
hc_attn_norm.weight          ✓ (matches)
hc_attn_down_inject.weight   ✗ (FUSED - upstream expects separate down and inject)
hc_attn_up.weight            ✓ (matches)
```

### GDN Layer Differences
**Upstream expects:**
- `attn_qkv.weight`
- `attn_gate.weight`

**Model has:**
- `attn_qkv_gate.weight` (FUSED)

## Implications for Implementation

### Option 1: Unfuse at Load Time
Split the fused tensors into separate components when loading:
```cpp
// Pseudo-code
hc_attn_down = hc_attn_down_inject[:, :8192]
hc_attn_inject = hc_attn_down_inject[:, 8192:]
```

**Pros:** Matches upstream API, easier to port existing code
**Cons:** Extra memory overhead, complexity in loading logic

### Option 2: Adapt Kernels to Use Fused Tensors
Modify the Vulkan kernels to work with fused tensors directly:
```cpp
// gr_read would take fused down_inject tensor
void gr_read_fused(..., const uint16_t* w_down_inject, ...);
```

**Pros:** No memory overhead, simpler loading
**Cons:** Need to modify kernel code, diverges from upstream

### Option 3: Create Adapter Layer
Create a compatibility layer that presents the expected API but uses fused tensors internally.

## Recommended Approach

**Option 1 (Unfuse at Load Time)** is recommended because:
1. It allows us to reuse the existing gr_read/gr_write kernels without modification
2. The memory overhead is minimal (only for hyper-connection weights)
3. It maintains compatibility with the upstream API for future updates

## Next Steps

1. Update `src/core/qwen4_layer.cpp` to handle fused tensor names
2. Add logic to split fused tensors during loading
3. Test tensor loading with the actual model file
4. Proceed with Vulkan kernel porting (Phase 4)

## Tensor Shape Validation

For Qwen4-35B-A3B with geometry:
- n_embd = 2048
- hc = 4
- hc_lr = 256
- hc_dim = hc * n_embd = 8192

Expected shapes:
- `hc_*_norm.weight`: [hc_dim] = [8192] ✓
- `hc_*_down_inject.weight`: [hc_dim, hc_lr + hc] = [8192, 260] ✓ (256 + 4 = 260)
- `hc_*_up.weight`: [hc_lr, hc_dim] = [256, 8192] ✓

The shapes match! The fusion is: `down_inject = concat(down, inject)` along dimension 1.