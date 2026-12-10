#!/usr/bin/env python3
"""
Verify Qwen4 gr_down weights for NaN/invalid values.

This script loads the Qwen4 model and checks if the hyper-connection down projection
weights contain valid data (not NaN, Inf, or uninitialized).
"""

import sys
import struct
from pathlib import Path

def check_bf16_values(data: bytes, name: str, max_check: int = 1000):
    """Check BF16 values for NaN/Inf patterns."""
    print(f"\nChecking {name} ({len(data)} bytes)...")
    
    nan_count = 0
    inf_count = 0
    zero_count = 0
    
    # Check first max_check elements
    check_size = min(len(data) // 2, max_check)
    
    for i in range(check_size):
        # Read BF16 (2 bytes)
        bf16_bytes = data[i*2:(i+1)*2]
        if len(bf16_bytes) < 2:
            break
            
        # Convert to FP32 by shifting left 16 bits
        bf16_val = struct.unpack('<H', bf16_bytes)[0]
        fp32_bits = bf16_val << 16
        fp32_val = struct.unpack('<f', struct.pack('<I', fp32_bits))[0]
        
        # Check for special values
        import math
        if math.isnan(fp32_val):
            nan_count += 1
            if nan_count <= 5:
                print(f"  NaN at index {i}: BF16=0x{bf16_val:04X}")
        elif math.isinf(fp32_val):
            inf_count += 1
            if inf_count <= 5:
                print(f"  Inf at index {i}: BF16=0x{bf16_val:04X}, value={fp32_val}")
        elif fp32_val == 0.0:
            zero_count += 1
    
    print(f"\nResults for {name}:")
    print(f"  Total checked: {check_size}")
    print(f"  NaN values: {nan_count} ({100*nan_count/check_size:.2f}%)")
    print(f"  Inf values: {inf_count} ({100*inf_count/check_size:.2f}%)")
    print(f"  Zero values: {zero_count} ({100*zero_count/check_size:.2f}%)")
    
    if nan_count > check_size * 0.5:
        print(f"  ❌ WARNING: More than 50% NaN values detected!")
        return False
    elif inf_count > 0:
        print(f"  ⚠️  WARNING: Inf values detected!")
        return False
    else:
        print(f"  ✅ Weights appear valid")
        return True

def main():
    model_path = Path("/home/bert/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-IQ2_S-patched.gguf")
    
    if not model_path.exists():
        print(f"ERROR: Model file not found: {model_path}")
        sys.exit(1)
    
    print("=" * 70)
    print("Qwen4 Weight Verification Tool")
    print("=" * 70)
    print(f"\nModel: {model_path}")
    print(f"Size: {model_path.stat().st_size / (1024**3):.2f} GB")
    
    # Note: This is a simplified check. In practice, you'd need to:
    # 1. Parse the GGUF file format
    # 2. Locate the specific tensor offsets
    # 3. Extract the weight data
    
    print("\n" + "=" * 70)
    print("NOTE: This tool requires GGUF parsing support.")
    print("=" * 70)
    print("\nTo properly verify weights, you need to:")
    print("1. Use a GGUF parser library (e.g., gguf-py)")
    print("2. Extract the hc_attn_down_inject.weight tensor")
    print("3. Check the BF16 values for NaN/Inf patterns")
    print("\nAlternatively, add debug output to the C++ engine to dump weights.")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())