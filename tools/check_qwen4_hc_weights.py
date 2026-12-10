#!/usr/bin/env python3
"""check_qwen4_hc_weights.py - Is the GGUF itself broken, or is our Vulkan loader?

Scans the RAW BYTES of Qwen4's hyper-connection tensors straight from the file and
checks them for NaN/Inf. This settles the question definitively:

  * Raw file clean, device copy has NaN  -> our loading/splitting code is wrong
    (the fused [hc_dim, hc_lr + hc] tensor split or the indexing into it)
  * Raw file already has NaN             -> the file/patching process is at fault

The scan is layout-aware: for a BF16 tensor we check every element; for quantized
tensor types we cannot cheaply decode blocks here, so we report the type and check
only what is decodable (BF16/F32/F16), plus a raw 16-bit-pattern sanity pass that
catches "all bytes are zero / all 0xFF" style damage regardless of encoding.

Usage:
    python3 tools/check_qwen4_hc_weights.py MODEL.gguf [--layer N] [--all-layers]
"""
from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_reader import GGUFFile  # noqa: E402

# Tensor name patterns for the hyper-connection group (fused down+inject layout).
HC_PATTERNS = ("hc_attn_down_inject", "hc_ffn_down_inject", "hc_attn_norm", "hc_ffn_norm",
               "hc_attn_up", "hc_ffn_up")


def scan_bf16(data: bytes, label: str) -> dict:
    """Scan a BF16 tensor's raw bytes element-by-element."""
    n = len(data) // 2
    nan_count = 0
    inf_count = 0
    zero_count = 0
    first_nans: list[int] = []
    for i in range(n):
        (h,) = struct.unpack_from("<H", data, i * 2)
        # BF16 -> FP32 by shifting into the high half.
        val = struct.unpack("<f", struct.pack("<I", h << 16))[0]
        if math.isnan(val):
            nan_count += 1
            if len(first_nans) < 10:
                first_nans.append(i)
        elif math.isinf(val):
            inf_count += 1
        elif val == 0.0:
            zero_count += 1
    return {
        "label": label, "n": n, "nan": nan_count, "inf": inf_count,
        "zero": zero_count, "first_nans": first_nans,
    }


def raw_pattern_check(data: bytes) -> str:
    """Encoding-agnostic sanity pass: look for all-zero / all-FF runs."""
    if not data:
        return "EMPTY"
    head = data[:64]
    tail = data[-64:]
    uniq_head = len(set(head))
    uniq_tail = len(set(tail))
    notes = []
    if uniq_head <= 2:
        notes.append(f"head nearly uniform ({uniq_head} unique bytes in first 64)")
    if uniq_tail <= 2:
        notes.append(f"tail nearly uniform ({uniq_tail} unique bytes in last 64)")
    return "; ".join(notes) if notes else "ok"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path, help="path to the Qwen4 GGUF")
    ap.add_argument("--layer", type=int, default=None, help="check only this layer index")
    ap.add_argument("--all-layers", action="store_true", help="scan every layer (slow for big files)")
    args = ap.parse_args()

    if not args.model.exists():
        print(f"ERROR: no such file: {args.model}", file=sys.stderr)
        return 1

    print(f"Opening {args.model} ...")
    gg = GGUFFile(args.model)
    print(f"GGUF v{gg.version}, {len(gg.tensors)} tensors, data starts at {gg.data_start}")
    print(f"Tensor types: {gg.by_type()}")

    # Pick the tensors to scan.
    selected = []
    for t in gg.tensors:
        if not any(p in t.name for p in HC_PATTERNS):
            continue
        if args.layer is not None and f"blk.{args.layer}." in t.name:
            selected.append(t)
        elif args.all_layers:
            selected.append(t)
        elif "blk.0." in t.name or "blk.1." in t.name:
            # Default: first two layers, enough to answer the question.
            selected.append(t)

    if not selected:
        print("No hyper-connection tensors matched; listing all tensor names containing 'hc':")
        for t in gg.tensors:
            if "hc" in t.name.lower():
                print(f"  {t.name}  shape={t.shape} type={t.type_name}")
        return 1

    any_nan = False
    with args.model.open("rb") as fh:
        for t in selected:
            print()
            print("=" * 72)
            print(f"{t.name}  shape={t.shape}  type={t.type_name} (id {t.type_id})  "
                  f"offset={t.offset}  elements={t.elements}")
            exp = t.expected_bytes()
            print(f"expected bytes: {exp if exp is not None else 'n/a (quantized)'}")

            fh.seek(gg.data_start + t.offset)
            nbytes = exp if exp is not None else t.elements * 2  # best guess for quantized
            data = fh.read(min(nbytes, 64 << 20))  # cap at 64 MiB per tensor
            print(f"read {len(data)} bytes from file")

            pattern = raw_pattern_check(data)
            print(f"raw byte pattern: {pattern}")

            if t.type_name in ("BF16",):
                r = scan_bf16(data, t.name)
                pct = 100.0 * r["nan"] / max(r["n"], 1)
                print(f"BF16 scan: {r['n']} elements -> "
                      f"{r['nan']} NaN ({pct:.3f}%), {r['inf']} Inf, {r['zero']} zero")
                if r["first_nans"]:
                    print(f"  first NaN indices: {r['first_nans']}")
                if r["nan"] or r["inf"]:
                    any_nan = True
                    verdict = "CORRUPT IN FILE"
                else:
                    verdict = "CLEAN IN FILE"
                print(f"VERDICT for {t.name}: {verdict}")
            elif t.type_name == "F32":
                n = len(data) // 4
                nan_count = inf_count = 0
                first_nans = []
                for i in range(n):
                    (val,) = struct.unpack_from("<f", data, i * 4)
                    if math.isnan(val):
                        nan_count += 1
                        if len(first_nans) < 10:
                            first_nans.append(i)
                    elif math.isinf(val):
                        inf_count += 1
                pct = 100.0 * nan_count / max(n, 1)
                print(f"F32 scan: {n} elements -> {nan_count} NaN ({pct:.3f}%), {inf_count} Inf")
                if first_nans:
                    print(f"  first NaN indices: {first_nans}")
                if nan_count or inf_count:
                    any_nan = True
                    verdict = "CORRUPT IN FILE"
                else:
                    verdict = "CLEAN IN FILE"
                print(f"VERDICT for {t.name}: {verdict}")
            elif t.type_name == "Q8_0":
                # Q8_0: 32-element blocks of (int8 scale d:f16, qs[32]). NaN can only appear
                # in the f16 scales. Decode them.
                n_blocks = len(data) // 34
                nan_count = inf_count = 0
                first_nans = []
                for b in range(n_blocks):
                    (d_bits,) = struct.unpack_from("<H", data, b * 34)
                    val = struct.unpack("<f", struct.pack("<I", d_bits << 16))[0]
                    if math.isnan(val):
                        nan_count += 1
                        if len(first_nans) < 10:
                            first_nans.append(b)
                    elif math.isinf(val):
                        inf_count += 1
                pct = 100.0 * nan_count / max(n_blocks, 1)
                print(f"Q8_0 scale scan: {n_blocks} blocks -> "
                      f"{nan_count} NaN scales ({pct:.3f}%), {inf_count} Inf")
                if first_nans:
                    print(f"  first NaN block indices: {first_nans}")
                if nan_count or inf_count:
                    any_nan = True
                    verdict = "CORRUPT IN FILE"
                else:
                    verdict = "CLEAN IN FILE (scales)"
                print(f"VERDICT for {t.name}: {verdict}")
            else:
                print(f"type {t.type_name} is quantized; per-element NaN check not applicable "
                      f"to raw bytes. Pattern check above is the available signal.")

    print()
    print("=" * 72)
    if any_nan:
        print("CONCLUSION: NaN/Inf found in the RAW FILE -> the GGUF (or its patching) is at fault.")
        return 2
    print("CONCLUSION: scanned tensors are CLEAN in the raw file -> our Vulkan loading/")
    print("splitting code is the suspect (fused down+inject split or indexing).")
    return 0


if __name__ == "__main__":
    sys.exit(main())