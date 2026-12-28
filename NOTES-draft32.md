# Draft-32 feasibility (qwen4-upstream-integration)

Verdict: **32 is NOT safe as-is.** The engine's draft depth is bounded by four
caps that all sit at 16, and raising them to 32 collides with a static
shared-memory limit, a coupled tree32 threshold, a duplicate-recurrence merge
artifact, and a total absence of 32-row parity coverage. Nothing below is a
proposal to land; it is the record of what a 32-deep draft would require and
what must be settled first.

## The caps (all verified at 16)

- `kSegMaxT = 16` — include/basalt/kernels/gdn_window.hpp:23. The segmented and
  split kernels' rows; `by_width` dispatches at most this many. Every segmented
  path keys off it (gdn_window.cu:916/930/959/993, gdn_commit.cu:39,
  verify_kernels.cu:278-372, verify.hpp:747/776).
- `kFoldMaxK = 16` — gdn_window.hpp:111. The pending rows a fold replays; the
  fold's shared buffer `float fk[kFoldMaxK][S]` (gdn_fold.cuh:10) is sized by it.
- `FoldBook::kMaxK = 16` — include/basalt/models/qwen4exp/decode/fold_book.hpp:23.
  The pending rows a slot stages (mirrors kFoldMaxK).
- `kMtpChainMax = 16` — include/basalt/models/qwen4exp/decode/mtp.hpp:49. The MTP
  chain's depth; bounds `S_mtp` (verify.cpp:406, decode.cpp:252) and sizes the
  per-step graph array `step_exec_[2][kMtpChainMax + 1]` (mtp.hpp:380).

## What raising to 32 requires

1. Raise `kSegMaxT`, `kFoldMaxK`, `FoldBook::kMaxK` 16 → 32 together (they are
   coupled: the fold stages what the segment holds).
2. Add `<32>` instantiations of every segmented/split/commit kernel currently
   built at `<16>` (`rec_split_seg_kernel<MAXT>`, `rec_tree32_kernel<NJ>`,
   `commit_layers_seg_impl`, `commit_layers_dyn_impl`, `commit_finish_impl`,
   `commit_lazy_impl`, the `gdn_ab_multi*` kernels).
3. **Fold kernel → dynamic shared memory.** At MAXT = 32 / kFoldMaxK = 32 the
   fold kernel's static shared memory is `SegRecSmem<32>` (39296 B) + `FoldSmem`
   (17408 B) = **56704 B = 56.7 KB**, over the 48 KB (49152 B) static limit. It
   must move to `extern __shared__` with `cudaFuncSetAttribute(...,
   cudaFuncAttributeMaxDynamicSharedMemorySize, ...)` (the tree32 kernel already
   does this, gdn_window.cu:898-906). Cost: occupancy drops from ~4 to **2
   blocks/SM** on a 128 KB/SM card (today's fold kernel is 29.2 KB → 4 blocks).
4. **Decouple the tree32 threshold.** gdn_window.cu:916 routes `n_tok > kSegMaxT`
   to `launch_tree32`. With kSegMaxT = 32 that path only fires above 32, so
   17-32 row windows would take the segmented kernel instead. Decide whether
   tree32 should still own >16 rows (threshold decoupled from kSegMaxT) or the
   segmented kernel is meant to cover 17-32.

## Settle before raising

- **Duplicate recurrence, record_gdn.cpp:85-91** (src/models/qwen4exp/decode/verify/).
  When `fold_ == nullptr` and `batch_rec_` is true, both `dec_gdn_rec_seg_split`
  calls — the else-branch at :87-88 and the unconditional one at :90-91 — run
  with identical arguments, so the recurrence executes twice over the same rows.
  A merge `d7c134ea1` leftover. At 32 rows this doubles the work and applies the
  recurrence twice to the state; it must be resolved before any cap goes up.
- **The tree32 threshold decision above** — raising kSegMaxT silently changes
  which kernel owns 17-32 row windows.

## Risks

- **Silent truncation.** `min(f.k, kFoldMaxK)` (gdn_window.cu:706) and
  `min(it.k / r.n_keep, kFoldMaxK)` (gdn_fold.cu:24,43) drop rows past the cap
  without error. If kFoldMaxK ever lags the segment's row count, pending rows are
  silently lost rather than refused.
- **Occupancy.** 4 → 2 blocks/SM for the fold kernel (above); the wider segment
  also raises register pressure on the segmented kernels.
- **No 32-row parity test.** The parity suite caps at kSegMaxT = 16
  (gdn_rec_window_parity.cpp:76, dec_gdn_parity.cpp:84-85, dec_gdn_parity_wide.cpp:141,
  gdn_fold_parity.cpp). A 32-deep draft would land with no bitwise-parity
  coverage of the 32-row window against the recurrence it must match.

## Open question: what "32-deep" means

Either (a) a **32-row window** — MTP-16 plus lookup-16 — in which case
`kMtpChainMax` stays 16 and only the window caps (kSegMaxT/kFoldMaxK/kMaxK) go
to 32; or (b) the **MTP drafter proposing 32**, in which case `kMtpChainMax` → 32
too, and the per-step graph array `step_exec_[2][kMtpChainMax + 1]` (mtp.hpp:380)
and the `solo_draft_`/`solo_conf_` arrays (engine.hpp:759-760) resize with it.
The two have different blast radii; (a) is the smaller change. This must be
answered before the caps are touched.
