# FORK-SCAN — candidate integrations for basalt-fork (qwen4-upstream-integration @ 5eea3fdd2)

Read-only survey, 2026-12-21. Scanned: all fetched remotes of `D:\LLM\Basalt\custom\basalt-fork`
(upstream, origin, ana, deuses, turbo, plus stale `review/*` PR refs), upstream feature branches,
adjacent local projects (D:\LLM\Strata, Strata-setup, StrataData, rea-unsloth, Unsloth), and the
online GitHub network around jesdga95/basalt (1,491 forks; top forks, open PRs, READMEs fetched via
api.github.com on 2026-12-21).

Our build's existing gates/knobs (conflict reference): `moe_cfg`, `hc-2cta`, `mid_db`,
`bound_prompt_reads`, `prompt_floor_rows`, `extra_row_hot`, `floor_bind`, `width_policy`,
`loan_headroom`, live tuning, `seg_` ReadSegments instrumentation, `gdn fold`, TP peer.
Verified our HEAD already contains `gdn_fold` (src/kernels/cuda/gdn_fold.cu, fold_book.hpp) but NOT
the pr-2545 lazy-wait commits below.

Legend: **local-remote** = fetched git ref in this repo; **online** = GitHub API/web, 2026-12-21.
Priority = value-to-us × confidence × low risk, not raw size.

---

## P1 — Direct hits on our knobs / decode-path wins

1. **turbo/turbo-5060ti `80fffc7bc`** — "Lossless RTX 5060 Ti decode opt: 2-CTA/SM hc_fused
   (T=1..8), double-buffered mid_chain out, NVFP4 fused SwiGLU & hi6 dflash2, 1-wave w8a8_vhead,
   moe_cfg=5". Touches `include/basalt/kernels/{dense_ops,head_topk}.hpp`,
   `src/models/qwen4exp/decode/{dflash2,native_head,verify}.hpp`,
   `src/models/qwen4exp/kernels/{dense_tc,native_ple_postops,qsa_dec_attn,verify_kernels}.hpp`,
   `src/kernels/cuda/{dense_ops,expert_tma,head_topk}.cu`. The single most on-point commit for us:
   it is exactly our hc-2cta / mid_db / moe_cfg territory, measured on a 16 GB card.
   Difficulty: HIGH conflict — vs upstream/main it rewrites `hc_fused.cu` (+2021 lines),
   `head_topk.cu` (434), `moe_tile.cu` (322), `mid_chain.cu` (318), all files our fork also edits.
   Cherry-pick per-piece (hc_fused T=1..8 2-CTA/SM; mid_chain double buffer; 1-wave w8a8_vhead),
   not wholesale.

2. **turbo `670b5e63e`** — fix(w8a8_vhead): host ncols mismatch crash on `head_exact_again` after
   CUDA Graph replay (`src/models/qwen4exp/decode/verify/sampling.cpp`,
   `src/models/qwen4exp/kernels/dense_w8a8.cu`, 12+/7-). Pure bug fix; take it regardless of #1.

3. **turbo `d9d98bcc2`** — disable 32-SM lazy-commit cseen/L2-prefetch spin on <64-SM GPUs
   (`src/models/qwen4exp/decode/verify/record_moe.cpp`, 7+/4-). Tiny; relevant if we ever run
   small-card profiles; harmless elsewhere behind an SM count check.

4. **turbo `f84fdb2e6`** — async pinned d_hist staging + skip redundant Q8_1 head quantize for
   int8 head (`record_head.cpp`, `serve/batch.cpp`, `qfn_commands.cpp`, `qfn_engine.hpp`,
   `qfn_solo.cpp`, `verify.cpp`, 26+/5-). Small, additive decode-path win.

5. **turbo `a910b41d9`** — overlap adaptive swap ranking (`rank_ahead`) behind DFlash2 and DMTP
   drafts (`src/models/qwen4exp/serve/qfn_solo.cpp`, 2 lines). Trivial; pure scheduling win.

6. **turbo `fb5036860`** — capture solo `draft()` into per-session CUDA Graph with PDL
   (`dflash2.cpp` +174, `dense_ops`, `gqa_attn`, `qfn_solo`). Medium; overlaps online PR-series
   idea and local review/pr-1488 (DFlash2 drafter as CUDA graphs, `d034dc38a`, `a71e5339e`
   programmatic dependents). Pick one lineage; turbo's is PDL-aware.

7. **review/pr-2545 `c5a25a914`** (+`3c70f66ba`, `a7d30fdba`, `01f42f7fd`, `d8103e666`) —
   `--exp gdn_fold`: GPU waits sleep through most of their foretold length; batch commit leaves
   kept rows for the slot's next window; GDN window replays pending rows; one ring-write launch
   per layer for DFlash2 batch commit. We already carry a gdn-fold knob but none of these five
   commits are ancestors of HEAD. Directly extends our existing feature; medium conflict with our
   gdn fold bookkeeping.

8. **ana/one `8df6dd957`** — a prompt read beside decoding slots reads alone when its loan is too
   short (`serve/prompt.cpp`, `prompt_read.cpp`, `qfn_request.hpp`, `qfn_state.hpp`, 34+/13-).
   Interacts with our `loan_headroom` / `bound_prompt_reads` gates; small, targeted.

9. **deuses/msi-5080 `e21f43c01`** — keep reserved KV pages visible to GPU budget accounting on
   paged drivers (`include/basalt/core/kv_reservoir.hpp`, `src/core/kv_reservoir.cpp`, 47+/1-) +
   companion test `476c80fbd` (`tests/core/kv_arena_test.cpp`). VRAM-residency correctness fix;
   small; no knob conflict.

10. **deuses `d7fe0c9f3`** — honor an idle VRAM hold across KV growth, prompt loans and partial
    resizes (`serve/engine.hpp`, `kv.cpp`, `kv_pool_floor.cpp`, `memory.cpp`, `prompt_read.cpp`,
    `serve.cpp`, `slots.cpp`, `solo.cpp`). Touches our loan/floor area — medium conflict, high
    value for 24/7 host behavior.

## P2 — New capabilities, additive

11. **ana/one `4569bffac` + `8ace64fdb` (+tests `1ea1d020e`, `e53d2c2b8`; docs `02842f481`,
    `f5c0c4d7b`)** — `--kv-select N` sparse reads of a streamed K/V cache with scored block cache
    and `--kv-select-prefetch P` (new `include/basalt/kernels/kv_select.hpp`,
    `src/kernels/cuda/kv_select.cu`, dense forward/session hooks). Whole new KV-residency tactic;
    additive, but dense-path code we don't currently gate.

12. **review/pr-2511 `b5bedc0c4` + `4c22dd708` + `d263d1fc9` + `8930276bf`** — copy-on-write
    shared immutable KV prefix pages across slots (VMM + ElasticArray +416, kv_arena +123,
    session, defer empty batch slot KV backing, boundary-cell preservation + VRAM room accounting).
    Big but self-contained; strong KV-residency win for multi-slot serving.

13. **ana/one `05c4da188`** — `BASALT_DEV_PLAN=1` plans a window's resident experts on the card
    from the router's ids (`expert_tier.hpp`, deepseek41 ops +205). Expert-residency planning;
    deepseek41-scoped, additive.

14. **ana/one `a66f44d36`** — PAIR1 row kernels keep 80 registers (6 blocks of 4 warps/SM);
    two-node sends up to 4 misses of a layer over the bus (`exl3_kernels.cu`, `expert_tier`).
    Kernel register-budget trick; small.

15. **ana/one `d1be81757`** — cache prompt token rows in registers during router logits sweep
    (`src/kernels/cuda/router.cu` +124/-55, parity test). Prefill router win; medium.

16. **turbo `91140f4e6`** — BF16 PLE n-gram splice + CUDA device gather
    (`kernels/ngram.cpp`, `kernels/ple_dev.cu`, `tools/convert/*`). PLE feature; small-medium.

17. **deuses `e9ef881c0`** — persist hot PLE row cache across unloads with 2-bit clock
    (`ngram.hpp`, `ple_reader.hpp`, `ngram.cpp`, `serve/commands.cpp`, `ple_reader.cpp` +204).
    Residency tactic across model swaps; additive.

18. **deuses `f52eb0b6b`** — loader reads the pack through the file cache, in file order
    (`src/core/loader.cpp` +57/-4). Startup speed; small.

19. **deuses `365e23e6f` + `4265c8cbb`** — vision: read image-encoder weights from the model file
    per image instead of holding 864 MiB pinned; defer start-up dummy encode; restore PLE cache
    snapshot (`vision/encoder_cuda.hpp`, `load/vision.cpp`, `encoder_cuda.cu`). VRAM win; medium.

20. **deuses `b46f16443`** — skip pinned complement at full residency, bulk-refill loans, trim
    start-up (`loader.cpp`, `load/cache_size.cpp`, `dispatch.cpp`, `model.cpp`, `resident_load.cpp`,
    `serve/engine.hpp`, `kv.cpp`, `memory.cpp` +62). Loans area — medium conflict with
    `loan_headroom`; high value.

21. **ana/one `c96971340`** — `GET /metrics` in Prometheus text format with generic `gpu_*`
    gauges (`serve/prometheus.py` etc., +90 w/ tests). Tooling; trivial conflict.

22. **ana/one `9b0a35f4b`** — `--crash-resume N` restarts a dead engine and resumes the answer
    after written tokens (`serve/service.py`, +156 tests). Robustness tooling; additive.

23. **ana/one `990ef7b05` + `14eca0deb`** — clock-free draft policy: lookup-or-MTP window choice
    no longer reads round times, so greedy replies repeat for the same history
    (`spec/draft_policy.hpp`, load/serve/verify call sites). Determinism fix; small.

24. **ana/one `466031e0b`** — suffix drafter also indexes 8-grams (`spec/suffix_drafter.*`, +57).
    Spec-decoding recall; small.

25. **upstream `feat/ssd-streaming-prefetch` `732bdaddf` + `7a2847180` + `c9739d410` + `f4c0736a3`
    + `166b7ed9c`** — whole-blob demand reads, per-expert overlap, l+1 lookahead prefetch,
    decay-based RAM eviction, in-flight prefetch promotion, slot-tracking size fix, per-blob
    failure drain. Expert-tier/SSD streaming; additive, unmerged.

26. **upstream `tp-host` (26 commits; `0f3f92ce3`, `759683e20`, `45dd65171`, `f6f4a814c`,
    `c87c2a4e5`, `4ff9c5b60`, `f297d7f56`)** — tensor mode over host memory stages the peer's
    prompt partial in VRAM, copy-engine transfers off the caller's stream, FP32 MoE combine 8
    cols/thread, timed-out all-reduce fails window + link reset, both-cards startup check,
    `tp_allreduce_parity` P2P-on-one-card test. Directly extends our TP peer; medium-large.

27. **upstream `codex/overlap-cold-starts` `3ce40ff2a` + `db4efd44b`** — overlap Qwen4 drafter
    setup and expert RAM registration with reads; reuse pack metadata, retain only startup tokens
    from vocabulary. Same idea as online PR #3736 (giveen). Startup; small-medium.

28. **review/pr-2536 `09b238ec3`** — vectorize Q8_K AVX2 quantizer without stack spill
    (`src/kernels/cpu/iq_avx2.cpp` +119/-39). CPU quantizer; additive.

29. **review/pr-2606 `3e7984eca` + upstream `perf/qwen4-nvfp4-decode` `884768430`, `499d22abb`** —
    direct-decode NVFP4 `verify_attn` + template-specialized merge (`qsa_dec_attn_body_verify.inc`
    +329), preserving reduction order, removing the replaced FP4 path. Verify-path kernel;
    medium conflict with our qsa_dec_attn edits in #1.

30. **review/pr-2362 `ece3f734a`** — retry a short expert-cache regrow while evicted experts wait
    (`serve/engine.hpp`, `slots.cpp`, +24). Expert-cache robustness; small.

31. **review/pr-2380 `ef6252fe7`** — reuse the committed reply after an idle text slot checkpoint
    (`session.cpp`, `prompt_parts.hpp`, `request_restore.cpp`, +tests). Scheduling/checkpoint;
    medium.

32. **review/pr-2434 `cb72dff29` (+`42b23672e`, `b2e0a9586`)** — batch concurrent short reads
    through the turn checkpoint (`batch_round.cpp`, `prompt_parts.hpp`, +34). Batching idea;
    medium; touches our batch round path.

33. **review/pr-2509 `3c3e4810b` + `7cdbec288` (+`64e1584fa`, `b528ba260`, `3ff54e788`)** —
    observe evicted batch-graph captures, allow one-time warmup buckets, report cold on-demand
    batch/draft graph captures, cap cold discards, preserve MTP draft KV on plain rounds.
    Graph-capture telemetry; additive, pairs with #6.

34. **ana/one `0ded96dfe` + `f9a73221e`** — control-vector switch under plain names
    ("uncensored", "control_vector") incl. `chat_template_kwargs`, per-request on shared engine,
    second direction per layer (`serve/config.py`, `handler.py`). Feature; additive.

35. **ana/one `56c881c28`** — parked workers and host thread can wait in C0.2
    (`--exp umwait`, `--exp host_tpause`; `core/waitpkg.hpp` +63, cpu pool). Power/latency knob;
    additive.

36. **ana/one `035b801b3`** — `BASALT_I8_DECODE=0`: decode keeps GGUF projections of a `--dense
    i8 both` pack (prompt reads int8 copy). Precision policy knob; small.

37. **ana/one `fde9e1bac` + `ca580f900`** — prompt chunk leaves 384 MiB free for decode windows'
    graph capture; prompt chunks shrink to fit a card short of memory. Prefill/VRAM interplay;
    small-medium.

38. **deuses `e12a7cab3`** — route model effort suffixes (-think, -max, -fast, -instant)
    (`serve/handler.py`, 13 lines). Serve sugar; trivial.

39. **deuses `27113e652`** — keep zero-queue behavior, retry rejected first direct writes on a
    buffered handle (`conversation_store_format.cpp`, `session_write.cpp` etc.). Store robustness;
    small.

40. **deuses `075074029` + `bdc478b89` + `e0d3ffdb6` + `bdc478b89` family** — `tools/windows_16gb_gate/`
    desktop gate: reserve desktop headroom at four load levels, idle save at sign-out, lighter
    load before proxying under RAM pressure, reserve space on resume, ignore idle probes, avoid
    overlapping unloads. Portable gate logic for our Windows host; additive (new tool dir).

41. **deuses `c31bcef12`** — mapped single-GPU expert parking + stream long chat caches within
    desktop memory limits (`expert_source.cpp`, `memory.cpp` +46, `file.cpp`,
    `memory_available.cpp`). Residency; medium.

42. **deuses `f65747759` + `b52fa7769`** — keep native embedding in VRAM for full residency;
    cap start-up warm-up prompts at 4096 tokens. Small residency/startup wins.

43. **deuses `c447eca43`** — default sampling 0.6/0.95 after DFlash 2 A/B test. Config datum,
    not code; verify against our own A/B before adopting.

## P3 — Online-only candidates (not in our fetched refs)

44. **online: woodsonl PR series on jesdga95/basalt (#3732–#3798, all open 2026-12-20/21)** —
    ~25 kernel micro-opts, each with parity+bench evidence. Standouts for us:
    - **#3747** "gdn: pair two dense decode heads per four-block cluster" — extends our gdn fold area.
    - **#3790** "quantize MMQ expert inputs once per token"; **#3768** "poll CPU expert readiness
      once per full combine block"; **#3767** "start the 48-head recurrence earlier on an 84-CTA grid";
      **#3751** "stagger shared columns in the INT8 sliced-K reduction"; **#3798** "write FP8 stream
      outputs by warp and reuse consumed weight tiles" (measured −0.47% decode but +0.13% prefill —
      take with caution); **#3789** build(windows): drop unexpanded `$env{CUDA_PATH}` toolset.
    Difficulty: mostly small kernel edits; several touch files in #1's conflict set.

45. **online: #3780 (bmitch87)** — mistral5,core: `--keep-homes`, `--mmap-experts`, hybrid
    `--kv-host-vmm`, vision streaming (with PR #3086). KV-host VMM hybrid is residency-relevant.

46. **online: #3753 (hvboq)** — apply `--ram-reserve-mib` against host RAM rather than cgroup
    ceiling. One-line semantics fix; take.

47. **online: #3749 / #3748 (M4trixm4n / njetty)** — mistral5: stop MTP draft chain early on
    DraftNeed; let KV growth use the prompt reserve before refusing. Spec/KV policy ideas portable
    to qwen4exp.

48. **online: 7catdev/BasaltTP** (github.com/7catdev/BasaltTP, 3★) — balanced TP=2 tensor
    parallel, Mistral 5 Nano MXFP4: sequence-parallel prefill (`prompt_tp2_sp.hpp`, 3-stream
    residual sharding, pipelined Q8_0 reduce-scatter, fused W_down scatter-add, −660 MiB/card),
    SM120 INT8/FP8 TC sparse attend (`sdsa_attend_tc.cuh`), `TpExpertStore` asymmetric snake skew
    + 3-stripe moe_ring doorbell, P2P collectives with early `pdl_launch_dependents()`
    (`tp_ar_wire.cuh`), striped block-128 LM head + 1-warp `tp_allmax_f32` top-64 sync, greedy-only
    Draft-in-Verify. Qwen4-35B-A3B TP=2 on branch `qwen4exp-tp2-main`, open upstream PR **#2402**.
    Our TP peer is the integration point; the P2P wire + head-sync tricks are portable. Large.

49. **online: cooperdk/basalt** (9★) — "mixed-GPU support: any supported NVIDIA card (ampere, ada)
    as an expert tier". Expert-tier heterogeneity idea; scope unclear from description — inspect
    before committing.

50. **online: Kemerd/basalt-typ-spec** (2★) — typing-time speculation: draft is read while it is
    typed, experts placed by a reply's place in the turn, reply rehearsed ahead; earlier drafter
    research under `archive/`. Speculative feature; novel, medium.

51. **online: KurrynDev13/Basalt-Ada** (612★, active) — Ada Lovelace port. Fork-specific items of
    interest: `c9a6803` "kv: add opt-in ZHA attention for Inkling and Muse Glimmer on Ada";
    `349ca9f` "mistral5: restore mixed GGUF experts and selective prompt reads from #75";
    `e2e0998` "serve: stream Muse Glimmer tool arguments as the model writes them"; `ff74155`
    "mistral5: skip deferred learn() on draft windows" (bool draft param to
    `TierExperts::begin_window`). Its cherry-picks (gateless tanh skip, one-word expert entry
    scan, per-card moe_plan smem limit, router warp-max vote, one-lane-per-rank router weights,
    non-multiple-of-32 expert counts → ref #3448) are upstream commits, likely already in our
    upstream/main — verify before re-taking.

52. **online: CommanderTurtle/decisive-basalt** (3★) — adds `/v1/decision` and `/v1/systemone`
    endpoints, kept up to date with main. API-surface idea; small.

53. **online: chris83-dev/lapilli-v100** (128★) — V100/Volta sm_70 port, ten models, chat page
    with images/video/voice + live monitor. Portability reference, not a kernel source for us.

54. **online: Wixely/Basalt-Turing** (4★) — Turing fork with NVFP4 acceleration + spec decoding,
    tested on Quadro RTX 8000 48 GB. Niche; note only.

55. **online: yanmindi/basalt-arm-sm121** (10★) — Arm64/sm_121 (RTX Spark N1X/GB10) port.
    Niche; note only.

## Strata / adjacent projects

56. **Strata is Basalt's ancestor** — upstream README credits "Strata (github.com/Niko1221/Strata),
    the project Basalt forks (MIT)". Local `D:\LLM\Strata` is the installed desktop app
    (control/harness/host/node + strata-desktop.exe); `D:\LLM\StrataData` holds conversation-spill,
    dflash2, models, mtp, packs, profiles. Online Strata is 0.2.36, Tauri 2 desktop + `strata
    launch/monitor/serve/connect` terminal app, broad hardware (AMD/Intel/Apple/Strix Halo).
    Portable ideas: the terminal-app monitor UX and `strata launch --plan` dry-run; the
    conversation-spill data layout echoes our disk-tier work. No engine kernels to lift.

57. **mgeldi/inference-brain** (online) — engine manager over eight engines incl. Basalt; single
    OpenAI address, GPU-lease API. Adjacent tooling, not engine code; inspiration for a future
   Basalt-side gateway only.

## Examined and rejected (or noted, not candidates)

- **origin/main** (our fork's main): 0 commits ahead of upstream/main — nothing to take.
- **upstream/multimodel** (123 ahead): large model-support branch (mistral5-centric); watch, don't
  cherry-pick piecemeal yet.
- **upstream/ci-release** (6 ahead): release packaging only.
- **upstream/serve/heavy-thinking-answer-room** `6d3a2dd00`: 4096-token reasoning budget default —
  config policy, revisit if we adopt heavy-thinking dialects.
- **upstream/qwen4/skip-resident-route-guesses** `3c18c9d4d`, **fix/qwen4-qsa-2814** `9ee420c7d`,
  **test/prefill-cancel-pending-compute** `57f9450aa`, **codex/process-lifecycle** `d9ccefdec`:
  small upstream fixes not yet in our merge; fold into next upstream catch-up rather than
  individual integrations.
- **goodmai/basalt** (online): unrelated Apple Silicon Swift project sharing the name — rejected.
- **penchopenchov/basalt-ampere**, **hanifalisohag/basalt-ada-sm89**, **Ex3c4Def/basalt_ada**:
  older/smaller Ada-Ampere ports; superseded by Basalt-Ada (#51).
- **tbckdev, Sleepwalker13m, EDDOEDDO, DobricLilujun, robatum, losingle, xyehya, amurgola,
  aktor-lab, rudycelekli, BleynChannel, Suppressor72, b99kk5f, florian862-art, akon2008,
  selimsengil forks**: ≤10★, no distinctive description, inactive or plain mirrors — rejected.
- **ana/one two-node stack** (NodeLink `2386986d0`, StageRemote `616bf113d`, `--node-*` flags,
  checkpoint/parked-conversation link work): fascinating but two-machine scope; we already have TP
  peer. Revisit only if a second box enters the picture.
- **ana/one conversation-cache disk tier** (`7b7684574`, `53c6138b6`, `21675336f`, `083f10252`,
  `8171982c4`, `da40de5cf`, `a2931f3bf`, `18edead6f`, `8f6eeaf29`, `2b3becbf4`) and `--kv-pool`
  `8b39e3326`: upstream has since grown its own conversation cache; re-diff before adopting.
- **ana/one inkling2 streaming-arg fixes** (`c455b7c42`, `ea83c37a4`, `7354d27db`), **d90403484**
  (True/False bool args), **3ab19c0e0** (reasoning.enabled false), **f94c0e307**
  (qwen3_5_moe_vision tower): serve/convert niceties; low priority unless Inkling work resumes.
- **ana/one `0237875e3`** (barrier before combine_stream_down, upstream PR #1876 open),
  **93e50b833** (expert-cache tail-cut retry, PR #1395), **3216a4889** (draft bin-table
  recalibration, PR #1411): upstream-PR duplicates; will arrive via upstream.
- **deuses opencode/docs commits** (`e100d8c51`, `46916baea`, `13bcc44a4`, `fe1a4a668`,
  `ea5bec70f`, `65d4afe72`, `8ff0b6d5d`, `31d48b809`, `95de31422`): docs/gate config, not engine.
- **review/pr-1488** (DFlash2 CUDA graphs): kept as alternative lineage to #6, not separately
  prioritized.
- **review/pr-2448** (27 commits, window/segment row ceilings): overlaps our seg_/width_policy
  area heavily; our fork already diverged here — scan only if window-cap bugs appear.

---

Count: 57 numbered entries (43 local-remote candidates, 12 online-only candidates, 2
Strata/adjacent entries), plus the rejected/noted list above.
