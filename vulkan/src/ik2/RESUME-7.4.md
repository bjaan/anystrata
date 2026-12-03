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

## State at session end 2 (2026-11-28)
- ctest 31/31 green; 30 kernels ported parity-green; roster 59 contract traps +
  6 internal. The full trap list is printed by:
    grep -o 'missing("ik2::k::[a-z_0-9]*"' vulkan/src/ik2/stubs_gen.cpp | sed 's/.*::k:://;s/"//' | sort
  INTERNAL traps: grep -o 'ik2::internal::[a-z_0-9]*' vulkan/src/ik2/{main,draft}_vk.cpp | sed 's/.*:://' | sort -u
- USER DIRECTIVES: (1) check the loop inference first — done, see the bug item;
  (2) complete the port of ALL GPU kernels — batch 1 was mid-flight: the CUDA
  bodies for rms_multi (== rms per vector, dispatch n launches — bit-exact by
  CUDA's own test law :1235), rope_neox (64 threads, powf+sincosf — mind the
  glslc sin/cos wrap law for large angles: pos up to 1e6 * inv => use the
  head_norm_rope.comp Cody-Waite recipe), add, to_bf16/silu_mul_bf16 (f2bf_rn),
  mix_rms (bsum tree + rsqrtf law), to_f16_limbs (hi/lo pair, n*2 output),
  gather_f16 (elementwise f2h of x[idx[i/C]*C+i%C]) were READ (ik2_kernels.cu
  lines quoted in git history of this file's commits) but NOT yet written as
  .comp files. Batch 1 needs NO parity-test rebuild of existing kernels; each
  new .comp + launcher + ctest entry, flip gen_ik2_stubs.py PORTED, regenerate.
- OPTION C IS DEAD (measured 2026-11-28): the IQ3_XXS-old file (11.66 GB, sha256
  bd7ef0865a...690d6 verified vs the HF tree) has 48 expert tensors = 20 NVFP4 +
  13 IQ3_XXS (both decodable) + 15 of ggml types 16/17/20/22 (IQ1/IQ2/IQ3_S
  family) — OUTSIDE ik2's six-format decode set {8,13,14,18,23,40}: the CUDA
  engine refuses those types on any backend (the same refusal that killed
  IQ2_XXS: "type IQ1_S not decoded here"). Surveyed heads: Q3_K_XL and
  IQ4_XS mix the same undecodable types. ONLY the Q4_K_XL file (17.6 GB,
  experts 8/40 only) loads on this engine, so on a 15 GB UMA box the
  expert-streaming tier is UNAVOIDABLE — the full-residency discriminator
  (probe c via quant choice) is off the table; the pinned-vs-mmap PPL
  comparison (probe c via tier, /tmp/ppl-pin.log, was mid-load at session
  end) and the bank instrumentation (probe a) remain the path.
  README quant guidance to fix accordingly: "IQ3_XXS is the full-residency
  candidate" is WRONG for ik2 — only Q4_K_XL-family quants load.
- Files on disk (models/Inkling-2-Mini-GGUF/): Q4_K_XL-old.gguf sha256
  e62d463c...f4de15 (= upstream's validated file, loop keys present),
  Q4_K_XL.gguf (new layout, loop-blind), IQ3_XXS-old.gguf 11.66 GB (DOWNLOADED,
  the user's chosen full-residency bring-up quant — experts NVFP4+IQ types per
  the survey: verify its expert types decode before trusting a run), IQ2_XXS
  (root, IQ1_S experts: the CUDA engine REFUSES it — dead end), mmproj-F16.
- The pinned-arm PPL experiment (probe c) was still loading experts when the
  session ended (/tmp/ppl-pin.log); the PPL script is
  /home/bert/.hermes/cache/scratch/ik2_ppl.py (recreate if /tmp swept).
- Serve line that works (new kernels in): see item 2 below.
- Two branches unpushed: inkling2-upstream (merge + README + front-end arch
  fix) and inkling2-vk (all of Phase 7.4). Push needs the user's go; merge to
  main additionally needs post-restart-verify.sh re-run green (compat headers
  + vk_blas changed).

## State at session end 3 (2026-12-03)
- ctest 37/37 green (33 -> 37: five new ik2 parity entries); 45 kernels ported
  parity-green (30 + batch-1's eight + moe_combine/conv_hist_after + the route trio +
  argmax_rows + cand_topk); roster 48 contract traps + 6 internal.
- NEW LAW (wrote itself): migrate_ik2.py re-applies src/ik2/vk-arms.patch after every
  regeneration and FAILS if a hunk does not land — the committed main_vk.cpp carried the
  IK2_NO_LOOP arm unrecorded, and one regeneration silently ate it (the round-trip is now
  proven byte-exact; add new vk-only arms by extending that patch, never by hand alone).
- IK2_DUMP_MSG (probe (a), now in the patch): forward() reads back lp_pre/lp_bank at every
  pass boundary and checks them against their sources (the compat lane's copies are
  submit-and-wait, so the check sees exactly what the message pass reads); =2 also writes
  pass<P>.bank<k>.f32 + pass<P>.msg<vis>.f32 to the --dump dir. The offline scorer is
  /home/bert/.hermes/cache/scratch/ik2_msg_score.py (double attn_res fold of the bank rows
  against the GGUF's lp_query weights via ref/load.py; the bank rows themselves are the
  blk.<visit>.out dumps, so the whole chain scores with no CUDA box).
- THE MEASUREMENT: the instrumented 399-token teacher-force on the old-layout file was
  IN FLIGHT at session end (leg.sh waiting at the engine gate: the desktop holds ~6 GB;
  /home/bert/.hermes/cache/scratch/ik2-dump-a/run.log). First actions in the next session:
    1. grep DUMP_MSG /home/bert/.hermes/cache/scratch/ik2-dump-a/run.log
       ("restore OK, N bank rows OK" x2 = the D2D wiring is NOT the bug -> probe (b)/(c);
        a MISMATCH line localizes it to one row/element).
    2. python3 /home/bert/.hermes/cache/scratch/ik2_ppl.py <dump-dir>  (PPL ~6.43 = true)
    3. python3 /home/bert/.hermes/cache/scratch/ik2_msg_score.py <dump-dir>  (the fold).
- rope_neox law learned (measured): the head_norm_rope f32 Cody-Waite does NOT reach
  Inkling positions (q*2pi stops being exact past ~700 turns; pos goes to 1e6) — the
  reduction runs in double on RADV (exact f64 ops; worst 0.47 of the 1e-6+1e-5|x| band).
- Serve with IK2_FLASH=0 needs NO new kernel: the non-flash prefill branch is
  to_f16 + attn_probs(_bias)_f16 (ported) + the cublas seam (CPU fallback green) — the
  resume's serve line plus IK2_FLASH=0 should take a chat request end to end (verify).
- argmax_rows arm-2/1 partials layout: values [0,groups), indices [groups,2*groups)
  (CUDA's twin globals); argmax_sum's 1-row read unchanged (ibase = stride*groups_wg + base).
- Files on disk unchanged; Option C stays dead (IQ3_XXS-old experts mix undecodable types).

## Next legs, in order
0. THE LOOP WIRING BUG (the open item). State: the old-layout file
   (models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL-old.gguf, sha256
   e62d463c...f4de15 = upstream's validated file, loop keys present, "48 layer
   visits" printed, no trap fires, exit 0) teacher-forces to PPL 15672 / top-1
   4/168 vs the CUDA oracle's 6.426442 / 168/168. The new-layout file's
   non-looped 24-visit run scores 299 — EXPECTED (half the depth), so the base
   forward is NOT proven wrong; the loop path is the bug.
   What is PROVEN correct (parity-green): every kernel the looped path touches
   — loop_gates dots+apply (n=1/3, T=1/8), loop_gate_mix/blend (the chunk path
   the 399-token prefill uses, T>=32), attn_res_jobs BIT-identical to per-job
   attn_res at jobs=24, conv4/rms/route/experts/attn family. The pass-0 visits
   are bit-identical between the two files' dumps (determinism + shared path).
   Static review PASSED: the lp_query_all row interleave (q_i,k_i,v_i,moe_i per
   layer, msg stride 4C, jobs nq=2 pairing), the gated read msg + (l-core0)*4C,
   the D2D compat lane's ordering (drain per move).
   REMAINING SUSPECTS (engine-side, in order): (a) the lp_pre/lp_bank save-
   restore bookkeeping in fast_token_launches/forward (nb/nb_pre/n_bank around
   the pass boundary — instrument by dumping W.lp_bank rows at each pass and
   comparing against the reference message the CUDA test's double fold gives);
   (b) the gated path's ResStates bank CONTENT (blk(i) rows: the gated attn_res
   reads nb+1 states — verify nb equals the pre-core row count at pass>0);
   (c) IK2_HOST=mmap tier: verify the expert pool slots hold the RIGHT bytes at
   pass>0 (the mmap arm reads where the files are mapped — one wrong slot
   mapping would poison every expert call; a cheap check: IK2_HOST=pinned vs
   mmap PPL — if pinned differs, the mmap lane is the bug).
   Fastest first probe: (c) — one env flip, no code:
     IK2_HOST=pinned IK2_FLASH=0 ... --tokens @/tmp/full.ids --gen 0 --dump DIR
   (pinned needs ~17.6 GB host: this box has 15 — expect OOM-ish; if it runs,
   compare PPL). Then (a): add an IK2_DUMP_MSG env arm in main.cu at the pass
   boundary writing lp_bank + lp_msg rows, score them against the reference.
0b. RE-MEASURE PPL ON THE OLD-LAYOUT FILE (in flight): the 2026-11-23 root re-cut renamed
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
