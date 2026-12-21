# Basalt six-slot prefill/draft investigation — findings

Branch `qwen4-upstream-integration`. Source: the Dec 20 2026 operator investigation, the engine-log
mining, the instrumentation, and the ABBA trials. All commits below are on origin.

## 1. Investigation claims — verified against the logs

Confirmed:
- Busy launch (`082b4a0420939174`, 12-19 22:20:52–23:39:27, 6 slots × 131,072): 322 prefill turns;
  **29 oversized (rows>window, 236.5 s, longest 24.47 s)** vs 293 within-window. Cited cases hold
  (112,267 rows from 9,964; 79,731 from 9,590, chunk 19,968). All 29 logged `pause=0.0`.
- Draft funnel (busy intervals >5 slot-windows/round): candidates 134,799 → verified 7,272 (5.4%) →
  accepted 6,133 (84.3%); full-width 51 tested / 48 matched.
- One-agent baseline (`52e68d3be9a35c97`): median 124.9 tok/s per request; 120.7 across 67 prompts
  ≥100K; reuse 98.3%; weighted draft acceptance 62.4%; aggression 50→65 at 01:33:22; cold 66,451-token
  read 28.27 s; 55 prompts ≤256 new tokens (median read 292 ms); 24/75 cache loans ≤256 tokens.

Refuted / corrected:
- **"8 of 10 turns after five-slot rounds exceeded window" — unsupported.** No round marker reproduces
  it. Dropped.
- **9,964 is NOT a checkpoint** — it is a part-start. 9,521 and 9,590 ARE real turn checkpoints
  conversations resume from.
- The 29 oversized reads are **repeat re-reads of three checkpoint tails** (9,521 ×5, 9,590 ×5,
  9,964 ×5; 15/29 exact repeats), overshooting the window 8×–110×.

New observations:
- VRAM pressure: loans run at 1.79–3.00 GiB free against up-to-4.52 GiB needs; 159 KV evictions +
  519 elastic-KV backs in the busy window. Do not assume headroom.
- Full-width drafts are dead weight in busy intervals (51/48).
- Slowest within-window turn is 2.63 s — the 12–24 s oversized reads are the entire slow tail.

## 2. Work landed (commits)

- `a9fdb6657` P0 step 1: per-path XPREF counters, prefill outlier + segments records, segment timers.
- `080dd17af` P0 step 2: `--exp bound_prompt_reads` (off by default) bounds an oversized read at its
  window under real contention.
- `a10f1bf46` P0 step 3: `--exp prompt_floor_rows` (default 1024) gated prefill floor.
- `6bf7b7eb8` P1 step 1: draft cut-attribution tally; `62ac07c82` reconciled it so cut_* partitions
  candidates−verified.
- `f18f07a55` P1 step 2: `--exp extra_row_hot` (off) one extra row to the hottest confident slot.
- `43cbbdcc2` bound-gate unit test (grid-forcing under contention).
- `d201a9ef1` P0 step 4: per-slot gap histogram, arrival→first-token join, decode tok/s, prompt
  read-ms-per-turn over the step-1 denominator.
- `e5860bbae` `--exp floor_bind` (off): relaxes observe()'s rows/quarters clamps so a sub-1024 floor
  can bind.

## 3. Verdicts (defaults stand)

- **bound_prompt_reads:** validated by unit test + greedy-identity (off-vs-on identical). The
  oversized confluence is too narrow for a generic load (see §4), so it is a defensive guard.
- **prompt_floor_rows:** wash — 512 cannot bind at six-decoder concurrency (window()=rows/2 ≥ 1024).
  Default 1024. `floor_bind` is the mechanism that would let it bind; not yet empirically confirmed.
- **extra_row_hot:** wash — fires in a read-free regime (marginal 13.66 ms/accepted) but doesn't pay
  at round level (+4.6%, within noise); tail guard holds. Default off.

## 4. The confluence (negative result)

`rows>window` needs gridded=0 AND timed — a large read admitted while the READING slot is active with
others decoding. Thirteen engineered shapes never reproduced it: the server moves a same-conversation
follow-up to a FREE slot (pick_slot takes only not-busy slots), so the reading slot is idle at
admission and gridded stays 1. Mechanism verdict: `bs[b].active` is only set when a request continues
into a batch slot and Python only BGENs non-busy slots, so the reading slot is always idle at plan
time — **the confluence is structurally closed on this build.** The original `rows=63990 pos=9590`
case exists only as an older-build `prefill turn` line.

## 5. Next candidates

- Confirm `floor_bind` empirically (needs a workload that produces timed window lines).
- A load that actually hits the active-slot confluence (none found yet).
- ~~VRAM headroom~~ — done (`2e4d041a8`): `--exp loan_headroom` caps a read's cache-slot loan to
  free VRAM minus (vram_reserve + 1 GiB), so a big read loans only what fits instead of evicting.
- ~~Full-width draft dead weight~~ — done (`b2ab6f618`): `--exp width_policy` caps full-width drafts
  when the interval's match rate < 0.5. Note the observed busy interval is 48/51 (~0.94), so it does
  not engage there; it is a guard for when full-width genuinely rarely matches.
- ~~Live-tuning contract consolidation~~ — done (`ef98f22ec`): `data/live_tuning.json` + generator;
  C++/Python/PowerShell/docs all read it.
- ~~Confluence load~~ — done: structurally closed on this build (see §4); the bound gate is a
  defensive guard for a state the current admission logic does not produce.

## 6. Runtime notes

- **Pillow env drift (fixed by ChatGPT, 7:58 PM).** `basalt serve` errored: "the Python environment
  of D:\LLM\Basalt\venv\Scripts\python.exe has pillow 12.3.0 (uv.lock: 13.0.0); run `uv sync`."
  Cause: the dependency requirements were bumped (pyproject/uv.lock pin `pillow==13.0.0`) but the venv
  still held 12.3.0. Fix: sync the venv to the lock (Pillow 12.3.0 → 13.0.0), verified all Python
  deps, restarted; Qwen4 loaded with six slots and 262,144-token context. Lesson: after any change to
  dependency requirements, run `uv sync` in the runtime dir before starting the engine. No repo change
  was needed — pyproject already pinned 13.0.0.
- **Upstream caught up.** Merged the 204-commit upstream/main gap (`50ada3777`) and the follow-on
  vision-pipelining commit `f629e2053` (#3035, `c7462c774`). Now 0 behind upstream/main. The whole-file
  conflicts were CRLF-vs-LF artifacts, re-merged three-way against the merge-base; our seg_ read
  instrumentation was ported into upstream's extracted slot_read.cpp.
