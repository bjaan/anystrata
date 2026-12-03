#!/usr/bin/env python3
"""gen_ik2_stubs.py — the Phase-7.4 trap roster for the INKLING 2 engine's kernel contract.

`anystrata-gguf-ik2` (src/ik2/ik2_main.cu + ik2_draft.cu, Project Maya's engine merged as 9f75192)
is STANDALONE: it links no strata_kernels, so the poly/pack rosters cover none of its device work.
Its host-callable contract is one header:

  src/ik2/ik2_kernels.cuh   (namespace ik2::k: the ~103 free launchers, .cu bodies only)

ik2_draft.hpp's contract is NOT in this roster: the migrated draft_vk.cpp defines it (host
bodies; its internal __global__ launches land on that file's own named traps).

ik2_main.cu and ik2_draft.cu additionally hold __global__ bodies of their own (6 + 8) launched
through <<<...>>> at their call sites: those cannot be trapped from outside the TU, so rung 1
replaces the two .cu files with migrated copies (ik2_main_vk.cpp / a roster trap for the draft
kernels); the generator covers the cross-TU contract, the same seam the pack roster sits at.

Per the port's law (the sycl "migrated copy" rule as applied in Task 1.4): the .cu files are NOT
compiled without nvcc; every free declaration WITHOUT a body gets a trap that names itself through
strata::vk_engine::missing() (exit 86; STRATA_VK_STUBS=log returns instead, for roster inspection).
HOST_DEFINED below are declarations whose .cu body is pure host arithmetic the load path queries
before any launch — transcribed verbatim into the emitted file instead of trapped, exactly like
the pack roster's HEADER_HOST (block_values/block_bytes/decode_host are the model's block tables;
a trap there would abort a CUDA-complete load).

Porting one = write the real launcher in vulkan/src/ik2/ (it wins the link: this object sits at
link tail); re-run the generator only after header moves. Regenerate:
  python3 vulkan/tools/gen_ik2_stubs.py

Signatures come from the headers' clang AST (same mechanism as gen_stubs.py), never by hand.
"""
import os, re, subprocess, sys, tempfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
HDRS = [os.path.join("src", "ik2", "ik2_kernels.cuh"),
        os.path.join("src", "ik2", "ik2_draft.hpp")]
OUT = os.path.join(ROOT, "vulkan", "src", "ik2", "stubs_gen.cpp")

CLANG = os.environ.get("CLANGXX", "clang++")
INCLUDES = ["-I", os.path.join(ROOT, "vulkan", "include", "strata", "vulkan_compat"),
            "-I", os.path.join(ROOT, "vulkan", "include"),
            "-I", os.path.join(ROOT, "include"),
            "-I", os.path.join(ROOT, "src", "ik2")]

# Pure-host bodies inside the .cu, transcribed verbatim from the CUDA source into
# vulkan/src/ik2/host_decode.cpp (the load path calls these before demanding any kernel; trapping
# them would abort a CUDA-complete load). ik2_kernels.cu: 5572-5579 (the two block tables) and
# decode_host/decode_value (6094 + 2007, host loop over ggml's block decodes). ik2_draft.hpp's
# load/fold/... are NOT host: they launch; they stay trapped.
HOST_DEFINED = {"ik2::k::block_values", "ik2::k::block_bytes", "ik2::k::decode_host"}
# The launch-shape queries with real host arms in vulkan/src/ik2/host_queries.cpp (occupancy
# arithmetic, no kernel body): emitted by the contract headers but never trapped — the pack
# roster's PORTED rule, applied at generation so no trap member shadows the definition.
HOST_ARMED = {"ik2::k::attn_flash_splits", "ik2::k::attn_decode_mma_blocks", "ik2::k::attn_decode_mma_scratch",
              "ik2::k::cand_scratch", "ik2::k::enable_grouped_tensor_products", "ik2::k::experts_mma_fits"}
# The contract names with a real Vulkan launcher in vulkan/src/ik2/kernels/ (ported+parity-green):
# never trapped — the launcher lib sits BEFORE the stubs on the link (the per-kernel recipe, step 5).
# Flip a name in here as its .comp lands and its parity test goes green.
PORTED = {"ik2::k::to_f16", "ik2::k::decode_f16", "ik2::k::rms", "ik2::k::rms_f16",
              "ik2::k::conv4", "ik2::k::conv4_res",
              "ik2::k::prep_qkv_r_f16", "ik2::k::prep_qkv_r_f16_at", "ik2::k::prep_qkv_r_f16_block",
              "ik2::k::attn_multi_f16", "ik2::k::attn_decode_f16", "ik2::k::attn_decode_f16_at",
              "ik2::k::gate_mul", "ik2::k::gate_mul_f16",
              "ik2::k::attn_res", "ik2::k::attn_res_jobs", "ik2::k::attn_res_rms_f16",
              "ik2::k::attn_res_jobs_block",
              "ik2::k::route",
              "ik2::k::experts_gate_up_swiglu_g",
              "ik2::k::experts_down_g",
              "ik2::k::moe_combine_f32",
              "ik2::k::argmax_sum",
              "ik2::k::experts_gate_up_swiglu",
              "ik2::k::experts_down",
              "ik2::k::attn_probs_bias_f16", "ik2::k::attn_probs_f16",
              "ik2::k::swiglu_cap", "ik2::k::swiglu_cap_f32",
              "ik2::k::softcap",
              "ik2::k::loop_gates", "ik2::k::loop_gate", "ik2::k::loop_gate_mix", "ik2::k::loop_gate_blend",
              "ik2::k::add", "ik2::k::to_bf16", "ik2::k::to_f16_limbs", "ik2::k::gather_f16",
              "ik2::k::silu_mul_bf16", "ik2::k::rms_multi", "ik2::k::rope_neox", "ik2::k::mix_rms",
              "ik2::k::moe_combine", "ik2::k::conv_hist_after",
              "ik2::k::route_rows", "ik2::k::route_token", "ik2::k::route_gather",
              "ik2::k::argmax_rows", "ik2::k::cand_topk",
              "ik2::k::rnn_inputs", "ik2::k::rnn_gates", "ik2::k::moe_combine_conv",
              "ik2::k::mv_f16", "ik2::k::mv_q8p", "ik2::k::mv_q8p_conv", "ik2::k::decode_q8p_f16",
              "ik2::k::mv_f16_rows", "ik2::k::f16_limbs_rows", "ik2::k::unpack_kv_fp8_to_f16"}

def ast_of(header):
    tu = tempfile.NamedTemporaryFile("w", suffix=".cpp", delete=False)
    tu.write(f'#include "{header}"\n')
    tu.close()
    cmd = ([CLANG, "-fsyntax-only", "-std=c++20",
            "-Xclang", "-ast-dump", "-Xclang", "-ast-dump-filter=ik2", "-fno-color-diagnostics"]
           + INCLUDES + [tu.name])
    r = subprocess.run(cmd, capture_output=True, text=True)
    os.unlink(tu.name)
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-4000:])
        sys.exit(f"gen_ik2_stubs: AST dump of {header} failed")
    return r.stdout

def decls_of(dump):
    decls = []
    stack = []
    cur = None
    with_body = []   # quals DEFINED in the headers (inline host helpers): never trap them twice
    def flush():
        nonlocal cur
        if cur and cur["body"]:
            with_body.append(cur["qual"])
        elif cur:
            decls.append(cur)
        cur = None
    for line in dump.splitlines():
        if line.startswith("Dumping "):
            flush(); stack = []; continue
        m = re.match(r"^([| `-]*)(\w+) ", line)
        if not m: continue
        depth = len(m.group(1)) // 2
        kind = m.group(2)
        if cur and depth <= cur["depth"]:
            flush()
        while stack and stack[-1][0] >= depth:
            stack.pop()
        if cur:
            if kind == "CompoundStmt" and depth == cur["depth"] + 1:
                cur["body"] = True
            if kind == "ParmVarDecl" and depth == cur["depth"] + 1:
                pm = re.search(r"(?:col|line):[\d:]+(?: used| referenced)?(?: (\w+))? '([^']*)'(?::'[^']*')?", line)
                if pm: cur["params"].append((pm.group(1) or "", pm.group(2)))
            continue
        if kind == "NamespaceDecl":
            nm = re.search(r"> (?:prev 0x\w+ )?(?:line|col):[\d:]+ (\w+)", line)
            name = nm.group(1) if nm else "(anonymous)"
            if name in ("referenced", "used", "inline", "nested", "abstract", "final"):
                # clang puts linkage/ownership markers before the name
                rest = line.split(f"{name} ", 1)
                nm2 = re.match(r"(\w+)", rest[1]) if len(rest) > 1 else None
                name = nm2.group(1) if nm2 else "(anonymous)"
            stack.append((depth, name, False))
        elif kind in ("CXXRecordDecl", "ClassTemplateDecl", "FunctionTemplateDecl"):
            nm = re.search(r"(?:class|struct|union) (\w+)", line)
            if kind == "FunctionTemplateDecl" or " implicit " in line or not nm:
                stack.append((depth, "(template)" if kind == "FunctionTemplateDecl" else "(implicit)", True))
            else:
                stack.append((depth, nm.group(1), True))
        elif kind == "FunctionDecl" and " implicit " not in line:
            fm = re.findall(r"(~?\w+) '([^']*)'(?::'[^']*')?", line)
            if not fm: continue
            name, ty = fm[-1]
            names = [s[1] for s in stack]
            if any(s[2] for s in stack): continue   # member/template: not a free contract fn
            cur = {"qual": "::".join(names + [name]), "type": ty, "params": [], "depth": depth, "body": False}
    flush()
    return decls, with_body

def main():
    all_decls, defined_list = [], []
    for h in HDRS:
        d, w = decls_of(ast_of(os.path.join(ROOT, h)))
        all_decls += d; defined_list += w
    defined = set(defined_list)
    # ik2::draft:: is NOT a roster family: draft_vk.cpp (the migrated copy of ik2_draft.cu)
    # DEFINES the whole contract — host bodies whose internal __global__ launches land on the
    # migrated file's own named traps. Trapping the contract too would collide at link (the
    # pack roster's undefined-filter law, applied by hand here: the link leaves none undefined).
    pack = [d for d in all_decls
            if d["qual"].startswith("ik2::k::") and "type" in d
            and d["qual"] not in defined and d["qual"] not in HOST_ARMED
            and d["qual"] not in PORTED]
    seen, uniq = set(), []
    for d in pack:
        if d["qual"] in seen: continue
        seen.add(d["qual"]); uniq.append(d)
    uniq.sort(key=lambda d: d["qual"])
    if not uniq:
        sys.exit("gen_ik2_stubs: no bodyless ik2:: free declarations found — headers changed?")

    trapped = [d for d in uniq if d["qual"] not in HOST_DEFINED]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write("""// vulkan/src/ik2/stubs_gen.cpp - GENERATED by vulkan/tools/gen_ik2_stubs.py: do not edit.
// The ik2:: entry points with no Vulkan implementation yet (Inkling 2 Mini's kernel contract):
// each names itself and stops the run (vulkan/src/engine/missing.cpp; STRATA_VK_STUBS=log prints
// one line per entry and returns). Porting one = write the real launcher in vulkan/src/ik2/ (it
// wins the link: this object sits at link tail); re-run the generator only after header moves.
// The HOST_DEFINED names (block_values, block_bytes, decode_host) are NOT here: their verbatim
// host transcriptions live in vulkan/src/ik2/host_decode.cpp.

#include "ik2_kernels.cuh"
#include "ik2_draft.hpp"
#include <stdexcept>
#include <type_traits>

namespace strata::vk_engine { void missing(const char* name); }

""")
        for d in trapped:
            ns, _, name = d["qual"].rpartition("::")
            params = ", ".join(
                (f"{ty} {nm}" if nm else ty) if ty != "void" else ""
                for nm, ty in d["params"])
            ret = d["type"].split("(")[0].strip()
            # the AST type string is "RET (PARAMS)" — rebuild from the recorded params instead
            f.write(f"namespace {ns} {{ {ret} {name}({params}) {{ strata::vk_engine::missing(\"{d['qual']}\");")
            if ret != "void":
                f.write(" throw std::runtime_error{\"unreachable\"};")   # missing() _Exits(86)
            f.write(" } }\n")
    print(f"gen_ik2_stubs: {len(trapped)} traps + {len(HOST_DEFINED)} host-defined into {os.path.relpath(OUT, ROOT)}")

if __name__ == "__main__":
    main()
