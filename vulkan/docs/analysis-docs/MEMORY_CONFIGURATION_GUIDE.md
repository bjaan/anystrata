# Anystrata Memory Configuration Guide

## Problem Summary

When running anystrata, the kernel OOM killer is triggered because:
1. **GPU memory (GTT)** competes with system RAM on AMD GPUs
2. The default configuration tries to use too much VRAM/GTT
3. System runs out of physical RAM (~12 GB available out of 15.5 GB total)

## Key Memory Configuration Options

### 1. **--vram-reserve-mib N** (Most Important!)
Controls how much VRAM is left free beside the expert cache.

```bash
# Default behavior: automatic based on system state
./anystrata-gguf-vk --model model.gguf ...

# Conservative: leave 2 GB free for desktop/other apps
./anystrata-gguf-vk --model model.gguf --vram-reserve-mib 2048 ...

# Very conservative: leave 4 GB free
./anystrata-gguf-vk --model model.gguf --vram-reserve-mib 4096 ...

# Aggressive: use almost all VRAM (only for dedicated inference)
./anystrata-gguf-vk --model model.gguf --vram-reserve-mib 256 ...
```

**Recommended for your system**: Start with `--vram-reserve-mib 2048` (2 GB)

### 2. **--max-context N**
Controls the attention cache size (major VRAM consumer).

```bash
# Default: 8192 tokens
./anystrata-gguf-vk --model model.gguf --max-context 8192 ...

# Reduced context (halves KV cache memory)
./anystrata-gguf-vk --model model.gguf --max-context 4096 ...

# Very small context for testing
./anystrata-gguf-vk --model model.gguf --max-context 512 ...
```

### 3. **--kv q8_0** (Quantized KV Cache)
Halves the attention cache memory usage.

```bash
# Use quantized KV cache (half the VRAM, slightly different results)
./anystrata-gguf-vk --model model.gguf --kv q8_0 --max-context 8192 ...
```

**Note**: This is especially important for Qwen4 models with hyper-connections.

### 4. **--no-gpu-experts**
Keep all expert weights on CPU instead of VRAM.

```bash
# Force all experts to CPU (uses more RAM, less VRAM)
./anystrata-gguf-vk --model model.gguf --no-gpu-experts ...
```

### 5. **--stage-mib N**
Controls VRAM used for staging experts during prompt processing.

```bash
# Reduce staging buffer (default: 2048 MiB)
./anystrata-gguf-vk --model model.gguf --stage-mib 1024 ...

# Minimal staging
./anystrata-gguf-vk --model model.gguf --stage-mib 512 ...
```

### 6. **--prompt-batch N**
Controls how many tokens are processed at once (affects VRAM usage).

```bash
# Smaller batches = less VRAM, slower processing
./anystrata-gguf-vk --model model.gguf --prompt-batch 512 ...

# Default: 1024 tokens (~1.4 MiB VRAM each)
./anystrata-gguf-vk --model model.gguf --prompt-batch 1024 ...
```

## Recommended Configurations for Your System

### Configuration A: Balanced (Recommended Start)
```bash
./build-vk/bin/anystrata-gguf-vk \
  --model /path/to/model.gguf \
  --vram-reserve-mib 2048 \
  --max-context 4096 \
  --kv q8_0 \
  --tokens 1,2,3 --max-new 100
```

### Configuration B: Conservative (If OOM Still Occurs)
```bash
./build-vk/bin/anystrata-gguf-vk \
  --model /path/to/model.gguf \
  --vram-reserve-mib 3072 \
  --max-context 2048 \
  --kv q8_0 \
  --no-gpu-experts \
  --stage-mib 1024 \
  --tokens 1,2,3 --max-new 100
```

### Configuration C: Aggressive (For Dedicated Inference)
```bash
./build-vk/bin/anystrata-gguf-vk \
  --model /path/to/model.gguf \
  --vram-reserve-mib 512 \
  --max-context 8192 \
  --kv q8_0 \
  --tokens 1,2,3 --max-new 100
```

## Monitoring Memory Usage

While running anystrata, monitor memory in another terminal:

```bash
# Watch RAM and swap usage
watch -n 1 free -h

# Watch GPU memory (if available)
watch -n 1 'cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null || echo "N/A"'

# Check for OOM kills
journalctl -f | grep -i "oom\|killed"
```

## Additional System Tuning

### Increase Kernel Memory Watermark
Reserve more RAM for critical processes:

```bash
# Temporary (until reboot)
sudo sysctl -w vm.min_free_kbytes=262144  # 256 MB

# Permanent
echo "vm.min_free_kbytes=262144" | sudo tee /etc/sysctl.d/99-memory.conf
sudo sysctl -p /etc/sysctl.d/99-memory.conf
```

### Close Other Applications
Before running anystrata:
- Close Firefox/Chrome (each tab can use 100-500 MB)
- Close other GPU-intensive applications
- Disable desktop effects if possible

## Understanding the Memory Architecture

On your AMD BC-250 system:
- **Total RAM**: 15.5 GB
- **GPU VRAM**: Dedicated + GTT (shared with system RAM)
- **GTT Limit**: Capped at ~15 GB by kernel to not exceed available system memory
- **Swap**: 30 GB (but barely used - problem is RAM, not swap)

When anystrata runs:
1. It allocates VRAM for attention caches (KV cache)
2. It stages expert weights through VRAM
3. GTT allocations compete with system RAM
4. If system RAM runs low, OOM killer activates

## Troubleshooting

### Still Getting OOM Kills?

1. **Increase --vram-reserve-mib** incrementally: 2048 → 3072 → 4096
2. **Reduce --max-context**: 8192 → 4096 → 2048
3. **Use --kv q8_0** to halve KV cache memory
4. **Add --no-gpu-experts** to force experts to CPU
5. **Reduce --stage-mib**: 2048 → 1024 → 512

### Performance Too Slow?

If the conservative config is too slow:
1. Increase --vram-reserve-mib back down
2. Increase --max-context if you need longer context
3. Remove --no-gpu-experts to use GPU for experts
4. Increase --stage-mib for faster prompt processing

## Model-Specific Notes

### Qwen4-35B-A3B (with hyper-connections)
- Uses 4× effective embedding dimension
- Attention cache is 4× larger than standard models
- **Always use --kv q8_0** for this model
- Consider --max-context 2048 or less

### Other Models
- Standard transformer models use less VRAM
- Can typically use default settings with --vram-reserve-mib 1024-2048

## Quick Reference

```bash
# Safest starting point
--vram-reserve-mib 2048 --max-context 4096 --kv q8_0

# If still OOM
--vram-reserve-mib 3072 --max-context 2048 --kv q8_0 --no-gpu-experts

# For maximum performance (dedicated system)
--vram-reserve-mib 512 --max-context 8192 --kv q8_0
```
