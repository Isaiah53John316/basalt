# F2/F3/F4/F5/F8 fixes (qwen4-upstream-integration, uncommitted)

Findings from NOTES-bugreview.md (live-lab/optimization-research). All five fixed, each with a test;
tests touched + conversation_snapshot_test run green in D:\LLM\Basalt\custom\integration-build.
No commits.

## F2 (high) — park_kv_int8 compressed a rotated-INT8 park (format 17)

- src/models/qwen4exp/conversation/conversation_snapshot.cpp:118-123 — `park_compresses` was
  `live_format != 1..5`, which admitted 17 (INT8 + KV_ROT). Now `live_format == 0 || live_format == 16`
  (the fp16 formats only). The save path's row-stride ternary (old :366) collapsed to the fp16 stride,
  since only 0/16 reach the compress path now. `conversation_kv_validate`'s existing guard
  ("a compressed park needs an uncompressed live format") now also refuses a compressed image against a
  format-17 state, by name.
- Test: tests/core/park_kv_int8_test.cpp gains an `Int8RotState` (kv_int8 + kv_rot, format 17): with
  park on, save stays uncompressed (format 17, no park bit, one byte per value), restore is byte-exact
  (codes and scale span), and a format-81 image into a format-17 state is refused by name.

## F3 (medium) — conversation_kv_verify lost its compressed branch

- conversation_snapshot.cpp:757-842 — restored the approximate compressed-park branch (dequantize the
  parked INT8 groups, compare each live fp16 value against its dequantization within 1.5 x the group
  scale; pooled stays an exact compare; constant fingerprint as before). The old branch had three latent
  bugs that only surface once it runs, all fixed in the restoration:
  1. it decoded the live pool by reading the DEVICE pool pointer on the host — now both planes are
     copied to host once (cudaMemcpy D2H) and decoded from there;
  2. the row offset was `goff * row_bytes` (off by head_dim) — now `base * row_bytes`;
  3. `live`/`park` were sized `n_values` but the V plane writes at `goff + n_values` (up to 2 *
     n_values) — now sized `2 * n_values`; and the V codes were visited at `goff + n_values` in
     image.v (out of bounds; visit fails, null deref) — image.v holds them at `goff`.
- Test: park_kv_int8_test verifies the compressed image against the restored pools after restore
  (the first-ever exercise of the branch; it caught all three bugs above as an access violation).

## F4 (medium) — ue8m0_inv returned 0 at the top of the range

- src/kernels/cuda/expert_tile.cuh:371-379 — at b = 254 (ue8m0_encode's cap, amax >= ~2^126.5) the
  exponent field 254 - b is 0, so the old `(254 - b) << 23` gave 0.0f and zeroed a whole 32-value
  block. Now b == 254 returns the denormal 2^-127 (0x00400000); b == 0 still returns 0.
- Test: new tests/kernels/ue8m0_inv_test.cu (registered in cmake/tests_runs_kernels.cmake, gpu,
  SKIP_RETURN_CODE 77): bit-exact checks at amax 0, 1, 2^126, 2^127 (b = 254), 2^-126 and 3e38
  (encode caps at 254). dec_bs_parity (the path's consumer) re-run: rc 0, unchanged.

## F5 (medium) — pf_pending could hold destroyed event handles

- src/models/qwen4exp/decode/session.cpp:242-247 — `session_release` now clears `s.pf_pending` before
  releasing the QsaStates. qsa_state_release destroys pf_e1/pf_e2 (layer.cpp:630-633); a session_loop
  error return can leave events queued, and a later re-init's drain_pf would cudaStreamWaitEvent on
  destroyed handles (UB). The other qsa_state_release callers (qsa_state_init error paths, the MTP
  drafter) release states that were never in pf_pending.
- Test: new tests/models/qwen4exp/qwen4exp_pf_pending_test.cpp (registered in cmake/model_libs.cmake,
  cpu): session_release on a state with two fake handles leaves pf_pending empty.

## F8 (low) — KvBlockCache::find handed out a raw pointer into the map

- include/basalt/core/kv_block_cache.hpp:67-70, src/core/kv_block_cache.cpp:36-42 — `find` is now
  `bool find(key, cell_base, KvBlockEntry& out)`, copying the entry under the lock; a concurrent
  same-key replace or clear_provenance can no longer invalidate what the caller reads.
- Callers updated: src/models/qwen4exp/prefill/qsa.cpp's `shared_entry` (bool + out param, `e.` field
  access) and every kv_block_share_test.cpp call site.
- Test: kv_block_share_test.cpp updated to the new signature; its seven contract blocks (position
  identity, layer identity, CoW, retain/evict, slot reuse, divergent suffixes, integration) all pass.

## Test results (integration-build, VS2022 14.44 + CUDA 13)

- qwen4exp_pf_pending_test: ok
- kv_block_share_test: ok
- ue8m0_inv_test: 0 failure(s)
- park_kv_int8_test: 0 failure(s) (fp16 round trip max abs 3.9e-3, tol 0.01; format-17 case green)
- conversation_snapshot_test: 4172 checks passed
- dec_bs_parity: rc 0 (F4 consumer check)