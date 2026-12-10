#!/usr/bin/env python3
"""
Test script to verify Qwen4-35B-A3B tensor names match our loading logic.
This checks that the model file has all the tensors we expect to load.
"""

import sys
sys.path.insert(0, '/home/bert/anystrata/tools')
from gguf_reader import GGUFFile

def check_qwen4_tensors(model_path):
    """Check that a Qwen4-35B-A3B model has all required tensors."""
    
    print(f"Analyzing {model_path}...")
    f = GGUFFile(model_path)
    
    # Check architecture
    arch = f.metadata.get('general.architecture')
    print(f"Architecture: {arch}")
    
    if arch != 'qwen4exp':
        print(f"ERROR: Expected qwen4exp, got {arch}")
        return False
    
    # Check geometry
    n_layers = f.metadata.get('qwen4exp.block_count', 0)
    n_embd = f.metadata.get('qwen4exp.embedding_length', 0)
    hc = f.metadata.get('qwen4exp.hyper_connection.count', 0)
    hc_lr = f.metadata.get('qwen4exp.hyper_connection.low_rank', 0)
    
    print(f"Geometry: {n_layers} layers, n_embd={n_embd}, hc={hc}, hc_lr={hc_lr}")
    
    # Check layer 0 tensors (representative sample)
    required_tensors = [
        # Hyper-connection tensors for attention
        'blk.0.hc_attn_norm.weight',
        'blk.0.hc_attn_down.weight',
        'blk.0.hc_attn_up.weight',
        'blk.0.hc_attn_inject.weight',
        
        # Hyper-connection tensors for FFN
        'blk.0.hc_ffn_norm.weight',
        'blk.0.hc_ffn_down.weight',
        'blk.0.hc_ffn_up.weight',
        'blk.0.hc_ffn_inject.weight',
        
        # GDN tensors (for non-QSA layers)
        'blk.0.attn_qkv.weight',
        'blk.0.attn_gate.weight',
        'blk.0.ssm_conv1d.weight',
        'blk.0.ssm_out.weight',
        
        # MoE tensors
        'blk.0.ffn_gate_exps.weight',
        'blk.0.ffn_up_exps.weight',
        'blk.0.ffn_down_exps.weight',
        'blk.0.ffn_gate_inp.weight',
    ]
    
    print("\nChecking required tensors for layer 0:")
    missing = []
    found = []
    
    for tensor_name in required_tensors:
        # Find tensor by name
        tensor = None
        for t in f.tensors:
            if t.name == tensor_name:
                tensor = t
                break
        
        if tensor:
            found.append(tensor_name)
            print(f"  ✓ {tensor_name} (shape: {tensor.shape}, type: {tensor.type_name})")
        else:
            missing.append(tensor_name)
            print(f"  ✗ {tensor_name} - MISSING")
    
    print(f"\nSummary: {len(found)} found, {len(missing)} missing")
    
    if missing:
        print("\nMissing tensors:")
        for name in missing:
            print(f"  - {name}")
        return False
    
    print("\n✓ All required tensors present!")
    return True

if __name__ == '__main__':
    model_path = '/home/bert/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf'
    
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    
    success = check_qwen4_tensors(model_path)
    sys.exit(0 if success else 1)