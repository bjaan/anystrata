#!/usr/bin/env python3
"""
Create a synthetic Qwen4-35B-A3B GGUF file for testing the Vulkan engine implementation.

This script generates a minimal GGUF file with correct geometry and tensor shapes but random weights,
allowing validation of the tensor loading and computation logic without requiring the full 13GB+ model.

Usage:
    python3 tools/create_synthetic_qwen4.py [--output PATH] [--size SMALL|MEDIUM|LARGE]

The --size option controls how many layers to include:
    - SMALL: 4 layers (fastest, ~50MB)
    - MEDIUM: 12 layers (~150MB, default)
    - LARGE: 41 layers (complete geometry, ~500MB)
"""

import argparse
import struct
import sys
from pathlib import Path

# Try to import gguf from llama.cpp first, then fall back to system package
try:
    from gguf import GGUFWriter, GGUFDataType
except ImportError:
    # Try adding llama.cpp gguf-py to path
    script_dir = Path(__file__).parent.parent
    llama_gguf_path = script_dir / "third_party" / "llama.cpp" / "gguf-py"
    if llama_gguf_path.exists():
        sys.path.insert(0, str(llama_gguf_path))
        try:
            from gguf.gguf_writer import GGUFWriter
            from gguf.constants import GGUFValueType
            # Alias for compatibility
            GGUFDataType = GGUFValueType
        except ImportError as e:
            print(f"Error importing gguf: {e}")
            print("Install with: pip install gguf")
            print("Or ensure third_party/llama.cpp/gguf-py exists")
            sys.exit(1)
    else:
        print("Error: gguf library not found. Install with: pip install gguf")
        sys.exit(1)


def create_synthetic_qwen4(output_path: str, num_layers: int = 12):
    """Create a synthetic Qwen4-35B-A3B GGUF file."""
    
    # Geometry parameters (from ISTA-DASLab Qwen4-35B-A3B)
    n_vocab = 152064
    n_embd = 2048
    n_layer = num_layers  # Use requested number of layers
    n_head = 16
    n_kv = 2
    head_dim = 256
    n_rot = 64
    
    # Hyper-connection parameters
    hc = 4
    hc_lr = 256
    hc_dim = hc * n_embd  # 8192
    
    # GDN/QSA dimensions
    s_dim = 128
    k_heads = 16
    v_heads = 32
    d_inner = s_dim * v_heads  # 4096
    conv_dim = 2 * s_dim * k_heads + s_dim * v_heads  # 5120
    
    qsa_interval = 4
    
    print(f"Creating synthetic Qwen4-35B-A3B GGUF:")
    print(f"  Layers: {n_layer}")
    print(f"  n_embd: {n_embd}, hc: {hc}, hc_lr: {hc_lr}")
    print(f"  GDN: s_dim={s_dim}, v_heads={v_heads}, d_inner={d_inner}")
    print(f"  QSA: n_head={n_head}, n_kv={n_kv}, head_dim={head_dim}")
    
    # Create GGUF writer with architecture
    writer = GGUFWriter(output_path, "qwen4exp")
    
    # Add metadata (architecture is set by constructor)
    writer.add_string("general.name", "Synthetic Qwen4-35B-A3B")
    writer.add_string("general.file_type", "SYNTHETIC_TEST")
    
    # Model geometry
    writer.add_uint32("qwen4exp.block_count", n_layer)
    writer.add_uint32("qwen4exp.embedding_length", n_embd)
    writer.add_uint32("qwen4exp.feed_forward_length", d_inner)
    writer.add_uint32("qwen4exp.attention.head_count", n_head)
    writer.add_uint32("qwen4exp.attention.head_count_kv", n_kv)
    writer.add_uint32("qwen4exp.attention.key_length", head_dim)
    writer.add_uint32("qwen4exp.attention.value_length", head_dim)
    writer.add_uint32("qwen4exp.rope.dimension_count", n_rot)
    writer.add_float32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
    
    # Hyper-connection parameters
    writer.add_uint32("qwen4exp.hyper_connection.count", hc)
    writer.add_uint32("qwen4exp.hyper_connection.low_rank", hc_lr)
    
    # GDN/SSM parameters
    writer.add_uint32("qwen4exp.ssm.state_size", s_dim)
    writer.add_uint32("qwen4exp.ssm.group_count", k_heads)
    writer.add_uint32("qwen4exp.ssm.time_step_rank", v_heads)
    writer.add_uint32("qwen4exp.ssm.inner_size", d_inner)
    
    # QSA parameters
    writer.add_uint32("qwen4exp.full_attention_interval", qsa_interval)
    
    # MoE parameters (simplified - just shared expert for testing)
    writer.add_uint32("qwen4exp.expert_count", 1)  # Just 1 expert for synthetic test
    writer.add_uint32("qwen4exp.expert_used_count", 1)
    writer.add_uint32("qwen4exp.expert_feed_forward_length", d_inner)
    
    # Vocabulary size
    writer.add_uint32("qwen4exp.vocab_size", n_vocab)
    
    print(f"\nAdding tensors...")
    
    # Add token embeddings
    import numpy as np
    tok_embd = np.random.randn(n_vocab, n_embd).astype(np.float32)
    writer.add_tensor("token_embd.weight", tok_embd)
    print(f"  token_embd.weight: {tok_embd.shape}")
    
    # Add output norm and head
    out_norm = np.random.randn(n_embd).astype(np.float32)
    writer.add_tensor("output_norm.weight", out_norm)
    print(f"  output_norm.weight: {out_norm.shape}")
    
    output_head = np.random.randn(n_vocab, n_embd).astype(np.float32)
    writer.add_tensor("output.weight", output_head)
    print(f"  output.weight: {output_head.shape}")
    
    # Add layer tensors
    for il in range(n_layer):
        print(f"\nLayer {il}:")
        
        is_gdn = (il % qsa_interval) != (qsa_interval - 1)
        layer_type = "GDN" if is_gdn else "QSA"
        print(f"  Type: {layer_type}")
        
        # Hyper-connection tensors (fused layout)
        hc_attn_norm = np.random.randn(hc_dim).astype(np.float32)
        writer.add_tensor(f"blk.{il}.hc_attn_norm.weight", hc_attn_norm)
        print(f"    hc_attn_norm.weight: {hc_attn_norm.shape}")
        
        # Fused down_inject tensor [hc_dim, hc_lr + hc]
        hc_attn_down_inject = np.random.randn(hc_dim, hc_lr + hc).astype(np.float32)
        writer.add_tensor(f"blk.{il}.hc_attn_down_inject.weight", hc_attn_down_inject)
        print(f"    hc_attn_down_inject.weight: {hc_attn_down_inject.shape}")
        
        hc_attn_up = np.random.randn(hc_lr, hc_dim).astype(np.float32)
        writer.add_tensor(f"blk.{il}.hc_attn_up.weight", hc_attn_up)
        print(f"    hc_attn_up.weight: {hc_attn_up.shape}")
        
        hc_ffn_norm = np.random.randn(hc_dim).astype(np.float32)
        writer.add_tensor(f"blk.{il}.hc_ffn_norm.weight", hc_ffn_norm)
        print(f"    hc_ffn_norm.weight: {hc_ffn_norm.shape}")
        
        hc_ffn_down_inject = np.random.randn(hc_dim, hc_lr + hc).astype(np.float32)
        writer.add_tensor(f"blk.{il}.hc_ffn_down_inject.weight", hc_ffn_down_inject)
        print(f"    hc_ffn_down_inject.weight: {hc_ffn_down_inject.shape}")
        
        hc_ffn_up = np.random.randn(hc_lr, hc_dim).astype(np.float32)
        writer.add_tensor(f"blk.{il}.hc_ffn_up.weight", hc_ffn_up)
        print(f"    hc_ffn_up.weight: {hc_ffn_up.shape}")
        
        if is_gdn:
            # GDN tensors
            # Fused attn_qkv_gate [n_embd, conv_dim + d_inner]
            attn_qkv_gate = np.random.randn(n_embd, conv_dim + d_inner).astype(np.float32)
            writer.add_tensor(f"blk.{il}.attn_qkv_gate.weight", attn_qkv_gate)
            print(f"    attn_qkv_gate.weight: {attn_qkv_gate.shape}")
            
            # SSM tensors
            ssm_conv1d = np.random.randn(4, conv_dim).astype(np.float32)
            writer.add_tensor(f"blk.{il}.ssm_conv1d.weight", ssm_conv1d)
            print(f"    ssm_conv1d.weight: {ssm_conv1d.shape}")
            
            ssm_dt = np.random.randn(v_heads).astype(np.float32)
            writer.add_tensor(f"blk.{il}.ssm_dt.bias", ssm_dt)
            print(f"    ssm_dt.bias: {ssm_dt.shape}")
            
            ssm_a = np.random.randn(v_heads).astype(np.float32)
            writer.add_tensor(f"blk.{il}.ssm_a", ssm_a)
            print(f"    ssm_a: {ssm_a.shape}")
            
            ssm_alpha = np.random.randn(n_embd, v_heads).astype(np.float32)
            writer.add_tensor(f"blk.{il}.ssm_alpha.weight", ssm_alpha)
            print(f"    ssm_alpha.weight: {ssm_alpha.shape}")
            
            ssm_beta = np.random.randn(n_embd, v_heads).astype(np.float32)
            writer.add_tensor(f"blk.{il}.ssm_beta.weight", ssm_beta)
            print(f"    ssm_beta.weight: {ssm_beta.shape}")
            
            ssm_norm = np.random.randn(s_dim).astype(np.float32)
            writer.add_tensor(f"blk.{il}.ssm_norm.weight", ssm_norm)
            print(f"    ssm_norm.weight: {ssm_norm.shape}")
            
            ssm_out = np.random.randn(d_inner, n_embd).astype(np.float32)
            writer.add_tensor(f"blk.{il}.ssm_out.weight", ssm_out)
            print(f"    ssm_out.weight: {ssm_out.shape}")
        else:
            # QSA tensors (separate, not fused)
            attn_q = np.random.randn(n_embd, n_head * head_dim).astype(np.float32)
            writer.add_tensor(f"blk.{il}.attn_q.weight", attn_q)
            print(f"    attn_q.weight: {attn_q.shape}")
            
            attn_k = np.random.randn(n_embd, n_kv * head_dim).astype(np.float32)
            writer.add_tensor(f"blk.{il}.attn_k.weight", attn_k)
            print(f"    attn_k.weight: {attn_k.shape}")
            
            attn_v = np.random.randn(n_embd, n_kv * head_dim).astype(np.float32)
            writer.add_tensor(f"blk.{il}.attn_v.weight", attn_v)
            print(f"    attn_v.weight: {attn_v.shape}")
            
            attn_q_norm = np.random.randn(head_dim).astype(np.float32)
            writer.add_tensor(f"blk.{il}.attn_q_norm.weight", attn_q_norm)
            print(f"    attn_q_norm.weight: {attn_q_norm.shape}")
            
            attn_k_norm = np.random.randn(head_dim).astype(np.float32)
            writer.add_tensor(f"blk.{il}.attn_k_norm.weight", attn_k_norm)
            print(f"    attn_k_norm.weight: {attn_k_norm.shape}")
            
            attn_output = np.random.randn(n_head * head_dim, n_embd).astype(np.float32)
            writer.add_tensor(f"blk.{il}.attn_output.weight", attn_output)
            print(f"    attn_output.weight: {attn_output.shape}")
        
        # MoE tensors (simplified - just shared expert for testing)
        ffn_gate_inp_shexp = np.random.randn(n_embd).astype(np.float32)
        writer.add_tensor(f"blk.{il}.ffn_gate_inp_shexp.weight", ffn_gate_inp_shexp)
        print(f"    ffn_gate_inp_shexp.weight: {ffn_gate_inp_shexp.shape}")
    
    # Write the file
    print(f"\nWriting GGUF file...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    
    file_size_mb = Path(output_path).stat().st_size / (1024 * 1024)
    print(f"\n✅ Synthetic model created: {output_path}")
    print(f"   File size: {file_size_mb:.1f} MB")
    print(f"   Layers: {n_layer}")
    
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Create synthetic Qwen4-35B-A3B GGUF for testing")
    parser.add_argument("--output", default="/tmp/synthetic-qwen4.gguf", help="Output file path")
    parser.add_argument("--size", choices=["SMALL", "MEDIUM", "LARGE"], default="MEDIUM",
                        help="Model size: SMALL (4 layers), MEDIUM (12 layers), LARGE (41 layers)")
    
    args = parser.parse_args()
    
    # Map size to number of layers
    layer_map = {"SMALL": 4, "MEDIUM": 12, "LARGE": 41}
    num_layers = layer_map[args.size]
    
    create_synthetic_qwen4(args.output, num_layers)


if __name__ == "__main__":
    main()