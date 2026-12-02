# Phase 7.4 (Inkling 2 Mini on Vulkan) — resume point, 2026-11-27

Branch `inkling2-vk` (from `inkling2-upstream`, which carries the upstream merge + README +
the standing gate green). NOTHING is pushed yet: `git push origin inkling2-vk inkling2-upstream`
is the user's call (fork workflow: merge to main only on explicit go).

## State: FIRST GENERATION REACHED
`build-vk/bin/anystrata-gguf-ik2-vk` loads the Unsloth UD-Q4_K_XL (17.6 GB) and decodes,
no trap fired:
  IK2_HOST=mmap build-vk/bin/anystrata-gguf-ik2-vk \
    --model models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf \
    --max-context 4096 --cache-gb 6 --tokens "220,18,24,16,22,2942,220,17" --gen 8
  -> generated: 220 18 220 18 220 18 220 18 (greedy); prompt 8 tok 55.7 s; gen 0.22 tok/s
ctest 26/26 (nine new ik2 parity entries). 23 kernels ported parity-green; roster:
72 contract traps + 6 internal + 3 host-defined + 8 host-armed. Full detail:
vulkan/PORT-STATUS.md "Phase 7.4". The prep_qkv_r pause item is DONE (parity green;
the uint2 word-pair stride bug it caught is recorded in that commit).

## Next legs, in order
0. RE-MEASURE PPL ON THE OLD-LAYOUT FILE (in flight): the 2026-11-23 root re-cut renamed
   the loop metadata (block_count 48->24, num_loops->loop.count) and Maya's reader misses
   it — the engine silently ran 24 visits instead of 48 (PPL 299 vs the CUDA oracle's
   6.426442). Old_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file (downloading to
   models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL-old.gguf) carries the layout
   upstream validated. Gate: teacher-forced PPL ~= 6.43, top-1 168/168 on
   bench/inkling/cases.json's ledger — the local pin, no CUDA box needed:
     python3 (the PPL script pattern in this session) with
     --tokens @full.ids --gen 0 --dump DIR, then nll over targets at rows len(p)-1+j.
   If PPL lands near 6.43: the port is TRUE and the greedy pin (leg 1) can proceed.
1. PIN THE ANSWER (the formal gate): the same tokens through the CUDA engine on a CUDA box
   (bench/inkling/parity.py's method) and pin the generated-id line as this engine's canary
   (docs/CANARY.md pattern).
2. SERVE IT: PROVEN END TO END except the engine's next named demand. The front end
   (build-frontend/bin/anystrata — the Vulkan tree has no front end) + engine serve works:
   /health loaded=true, the Inkling typed-block template renders, a chat request reaches
   the engine and halts at `ik2::k::attn_flash_f16` (the prefill flash path — leg 4's
   first item). Serve line that got there:
     IK2_HOST=mmap build-frontend/bin/anystrata --engine build-vk/bin/anystrata-gguf-ik2-vk \
       -m $M --host 127.0.0.1 --port 18093 --alias inkling-2-mini-vk --temp 0 \
       -- --model $M --max-context 8192 --cache-gb 4
   (--cache-gb 4: the default 60 GB cannot map on a 14.7 GB card; the harness passes
   everything after -- to the engine, and the engine's own --model is REQUIRED after
   the -- even though -m names it for the front end.)
3. SPEED (the measured road, Phase 4.1's history): the NVFP4/Q8_0 register row_dot arms
   (ik2_kernels.cu:3007/:3022 — dot16 chains; the fold orders differ from the scalar arm,
   so pin against the CUDA values first), the grouped single-launch (u32 offset table +
   slots instead of one dispatch per group/slot — 6,158 expert dispatches dominated the
   55 s prefill: the launch tax is the wall), then ik2's own cudaGraph path on the
   vk_runtime capture layer.
4. REMAINING DEMANDS from the trap list (model order, the CUDA launchers are the spec):
   the prefill long-context attn family (attn_probs_f16/attn_flash*/attn_block*),
   loop_gates/softcap, rope/to_f16_limbs + the INT8-limb DP4A lanes, cand_topk + the
   sampler trio, the draft trio (migrated draft traps + ik2::draft's internal kernels),
   fp8 KV (IK2_KV=fp8: the prep_qkv_r_fp8*/store arms), the K-quant expert lanes
   (Q5_K/Q6_K register arms), and the mma tensor lanes last (ordered-FP32 fallback per
   PORT-NOTES lineage). tests/ik2_kernels_test.cu stays the per-kernel parity oracle at
   ITS bound (1e-6 + 2e-5*|want| f32; 2e-3/1e-4 f16 rows), never looser.

## Laws this session wrote (keep them)
- migrate_ik2.py / gen_ik2_stubs.py regenerate the vk copies + roster after ANY src/ik2
  change; PORTED / HOST_ARMED / HOST_DEFINED / OVERRIDES are the machine lists.
- Blob device-pointer tables: device_sync, then copy_d2h, resolve host-side (the table
  holds wrapped pointers: subtract kPtrBias), bind positionally. Span maxima ONLY over
  valid slots (stale table bytes faked a 39 TB x_span).
- decode_value's byte_at splices two words — any row base works (Q6_K/IQ3_XXS rows are
  2-mod-4); launcher spans +4 for the splice word. The block base rides the shared cell
  ik2_blk_base (mutable globals are illegal in Vulkan GLSL).
- CUDA __device__ globals (argmax partials) -> static arena blocks.
- experts_mma_fits -> false by law while the tensor lanes are unported (the plain group
  path answers; the tensor launches keep their named traps — native_q8_0_packed_eligible
  precedent).
- Per-slot CUDA entries (experts_gate_up_swiglu / experts_down) reuse the group kernels
  with ng=1 + a synthesized orow[0]=s scratch.
- leg.sh gates every model load; one heavy job at a time; the IQ2_XXS file is NOT an ik2
  file (IQ1_S experts: refused on CUDA too); Q4_K_XL is the bring-up quant, IQ3_XXS/IQ4_XS
  the later full-residency candidates.
- Before merging the inkling branches to main: re-run tools/vulkan/post-restart-verify.sh
  (poly canary, BOTH regimes) — vk_blas.cpp and the compat headers changed.
