# Phase 7.4 (Inkling 2 Mini on Vulkan) — resume point, 2026-11-27 (paused by user)

Branch `inkling2-vk` (from inkling2-upstream, which carries the upstream merge + README +
the standing gate green). NOTHING is pushed yet: `git push origin inkling2-vk inkling2-upstream`
is the user's call (fork workflow: merge to main only on explicit go).

## State at pause (all committed on inkling2-vk)
- Rung 1 DONE: anystrata-gguf-ik2-vk links; loads the Q4_K_XL model end to end (IK2_HOST=mmap,
  --cache-gb 6); halts at named kernel demands. ctest 21/21 green.
- Ported parity-green (each with its own *_vk_parity ctest entry): to_f16, decode_f16 (573,440
  values bit-exact, six formats), rms + rms_f16 (5 arms; the f16 encoder pinned bit-for-bit),
  conv4/conv4_res (both arms + hist, worst 0.13 of the CUDA test's own 1e-6+2e-5*|w| bound),
  unpack_segments (internal forward, 5 shapes both arms).
- Host-armed queries (host_queries.cpp + HOST_ARMED in gen_ik2_stubs.py): attn_flash_splits,
  attn_decode_mma_blocks/scratch, cand_scratch, enable_grouped_tensor_products.
- Roster: 87 contract traps + 6 internal traps + 3 host-defined (host_decode.cpp).

## THE ONE UNFINISHED ITEM (do this first on resume)
prep_qkv_r_f16 comp + launcher are WRITTEN and the ENGINE BUILDS and links (roster PORTED:
f16 trio); the parity test ik2_prep_qkv_r_f16_vk_parity.cpp compiles clean (fsyntax-only) but
was NEVER BUILT OR RUN — do:
  cmake -S . -B build-vk ... ; cmake --build build-vk -j2 --target ik2_prep_qkv_r_f16_vk_parity
  build-vk/bin/ik2_prep_qkv_r_f16_vk_parity
then run the model gate:
  IK2_HOST=mmap tools/vulkan/leg.sh --gate engine timeout 420 build-vk/bin/anystrata-gguf-ik2-vk \
    --model models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf --max-context 4096 \
    --cache-gb 6 --tokens "220,18,24,16,22,2942,220,17" --gen 8
Expect the halt to advance past prep_qkv_r (the demand was ik2::k::prep_qkv_r_f16 before this
port). Suspect first if the test FAILS: the slot/kv_cap row bounds (xkc size), the r-row loop
arm fold order, force_subgroup32 wiring (kernel_load arg 7 = true, workgroup 32).
Commit with the measured halt line either way.

## Then, in model-demanded order (from the trap list, the CUDA launchers are the spec)
l2clip? no: next demands after prep are the attn family (attn_probs_f16 / attn_decode_mma_f16 /
attn_combine / attn_res*), route_token/route_warp, gather/scatter, the expert lanes
(mv_f16_rows / mv_blocks / experts_gate_up/down — NVFP4 + Q5_K/Q6_K/Q8_0: the q5_k/q6_k/q8_0/
iq block math already exists in vulkan/src/kernels/*.comp to clone), then loop_gates, swiglu,
moe_combine, rope/to_f16_limbs, argmax/cand_topk (sampler), and the draft trio.
The CUDA test suite tests/ik2_kernels_test.cu is the parity oracle per kernel (port its arms
into ik2_*_vk_parity.cpp files at ITS bound 1e-6 + 2e-5*|want|, never looser).

## House rules that applied this session (repeat them)
- leg.sh gates every model load; the IQ2_XXS file is NOT an ik2 file (IQ1_S experts: the engine
  refuses it by name — use Q4_K_XL for bring-up; IQ3_XXS/IQ4_XS are the later full-residency
  candidates).
- After any state change the gate battery is tools/vulkan/post-restart-verify.sh (poly canary,
  both regimes) — required BEFORE merging the inkling branches to main, since vk_blas.cpp and
  the compat headers changed (the PEDANTIC->CPU-lane routing could move poly's numbers if any
  poly site asked for PEDANTIC: it does not; the gate must still be re-run green before merge).
- migrate_ik2.py / gen_ik2_stubs.py regenerate the vk copies + roster: run them after ANY
  src/ik2 change; PORTED/HOST_ARMED sets are the machine list of what is real.
