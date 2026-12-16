# Qwen4 drafting and performance roadmap

Use completed work per wall second as the objective. Measure the time until the last agent finishes, aggregate output tokens/s, p95 inter-token gap, first-token latency and task correctness. Track occupancy, prompt reuse, KV transfers, expert placement, power and clocks. Compare matched prompts and seeds in both orders, including long tool histories and short turns. A capped token run measures throughput, not coding success.

## Reading the counters

The normal server acceptance fraction is accepted / offered. The scheduler can leave many neural candidates untested, and other proposal sources can contribute to that fraction. For the cost-aware multi-slot path, the engine prints `draft funnel` per 128 eligible decode rounds. Prompt-reading rounds are excluded. A change of price starts a fresh interval. Counts can span requests and omit a partial interval.

| Counter | Meaning |
| --- | --- |
| `slot_windows` | Windows across the participating slots, including anchor-only windows |
| `candidates` | Neural proposals available to the scheduler, excluding the anchor. This does not measure discarded logits or raw GPU work. |
| `verified` | Leading neural rows actually checked, excluding suffix substitutions and extra grammar rows |
| `accepted` | Matching neural prefix, capped by verified rows. A stop can shorten what reaches the client. |
| `width` | Largest observed number of candidates in this interval. Check it against pack metadata. |
| `available_full`, `tested_full`, `accepted_full` | How often the widest block was available, fully verified and fully matched, respectively |

Compute ratios from sums of compatible counts. Report verified / candidates, accepted / verified and accepted / candidates separately. Skip zero denominators. A high accepted / verified can mean the scheduler trims aggressively. A high accepted_full / tested_full with very few tested_full windows reflects selection of easy prefixes. Count accepted_full / available_full as the realized opportunity. Group by width and active slots. Do not extrapolate across widths or assume unverified tokens would have failed.

For a round that keeps K tokens in T milliseconds, one extra verification row pays when its expected additional kept tokens exceed K × extra milliseconds / T. Use the probability the entire prefix through that row will survive. Add any new draft pass, KV movement, CPU tail and synchronization to the time estimate. Compare the gain against other slots competing for the same rows. See [TurboSpec](https://arxiv.org/abs/2406.14066).

## Live control

See the [Windows control panel](../tools/windows-control/README.md) for the live file. The optional integer `draft-aggressiveness` runs from 0 to 100. At 50 the original policy is retained. The multiplier is `1 + (50 - level) × 0.015`. It scales the per-slot cumulative confidence threshold and, with draft cost enabled, the predicted time of optional verification rows. Mandatory anchors and measured cost samples keep their true price. At non-neutral levels slots release rows that their own confidence limit would decline before global allocation. Auto mode, remaining context, batch capacity and the live window still bound the result. This changes scheduling. It does not relax target verification or change sampling parameters. Batch shape and hardware placement can still change numerical results.

## Genuine lookahead beyond eight

[The pack description](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/blob/main/README.md) and [RadixArk config](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/main/config.json) describe an eight-row block. The [draft head](../include/basalt/models/qwen4exp/decode/dflash2.hpp) scores rows 1 through 7. Row 0 embeds the anchor. The [segmented verifier](../include/basalt/models/qwen4exp/kernels/verify_kernels.hpp) also limits each segment to eight rows. A batch can contain many more rows in total. A longer suffix match or several ordinary decode rounds do not show a wider neural block.

1. Measure full-block use first. Compare both solo and busy workloads. The current funnel measures only eligible multi-slot rounds. Sample solo separately before investing in a larger drafter.
2. For nine new proposals in one pass, investigate a compatible block of at least ten rows. Check tap indices, masks, selector and vocabulary, positions, cache layout and the number of outputs the head can score. The loader accepting a larger integer provides no guarantee. [DBloom](https://arxiv.org/abs/2608.30427) tested training at larger widths on other targets. Its results do not validate resizing this checkpoint. [DFlash](https://arxiv.org/abs/2602.06036) explains conditioning on target features.
3. Prefer a separate experimental verifier build. Audit segment, GDN recurrence and rollback bounds, QSA masks, per-slot scratch and graph capture, KV spill, suffix and grammar paths, stop tokens, cancellation and context edges. Test every rejection position, including the old boundary. Check logits and state after rollback against successive short windows before timing.
4. The [MTP loop](../src/models/qwen4exp/decode/mtp/draft.cpp) is a separate path. An autoregressive drafter can in principle take more steps, but the current per-segment verifier cap still applies. A draft-only experiment should record survival at each position and the sequential cost of each additional step. Check the [suffix clamp](../src/models/qwen4exp/cli/options.cpp), [prefill alignment](../src/models/qwen4exp/serve/prompt_read.cpp) and [deferred recurrence storage](../src/models/qwen4exp/decode/verify/gdn_fold.cpp) before expanding any cap.
5. With existing DFlash2 weights, a second conditioned block needs valid intermediate target features or a new approximation for them. Measuring two verified passes as one would hide the cost. Explore speculative overlap only for likely full matches, with isolated pending state and invalidation on rejection. No speculative state may become visible without target verification.

## Ranked work

Priority reflects the next useful experiment. Potential is qualitative. Quality risk includes numerical drift. Confidence refers to evidence for the mechanism, not a promised speedup.

| Priority | Route and current state | Potential / confidence | Quality risk | Next decision |
| --- | --- | --- | --- | --- |
| P0 | Live cost bias and candidate counters implemented | Medium / high | Low | Tune by occupancy. Use full-block counts and tail latency. Compare an unbiased time model per occupancy with a single global fit. |
| P0 | Partial CPU cost samples now usable for expert ranking | Medium / high | Low to moderate | At least two measured layers required. Leave unsampled layers neutral and clamp changes to ±15%. Compare swaps, CPU tail and hits at equal VRAM with adaptation on. |
| P0 | Skip read-ahead queue for entirely RAM-resident expert sets | Small / high | Low | Trace queue wakes, CPU wall time and disk reads. Mixed batches retain the worker check. |
| P1 | CPU expert dispatch and AVX2 weight reuse, skew-aware NVFP4 row splitting implemented | High / medium | Low if reduction order preserved | Compare jobs vs routed rows, per-worker finish times, cache misses and memory bandwidth. Existing multi-row kernels already share weights. Check whether the slowest worker finishes earlier under uneven routing. |
| P1 | Exact prefix and continuation reuse | High / medium | Low with validated state | Record cold vs cached prompt times. Validate token, tool schema, image, position, GDN and drafter state across edits and retries. Test boundary edits and eviction. |
| P1 | KV spill and batch grouping | High at long context / medium | Low | Correlate transfer bytes, PCIe waits and gaps with active histories. Test prefetch of needed blocks and locality-aware grouping with a fairness bound. Keep context and memory limits fixed. |
| P1 | Deferred GDN and direct NVFP4 attention | Medium / medium | Numerical | Verify actual dispatch in logs. Separate segmented and solo results. Compare matched on/off runs and reference logits at long context. |
| P2 | Longer learned block or conditional second block | Unknown / medium | High implementation risk | Require frequent full acceptance and time headroom before widening. Test small draft-only probes before changing verifier layouts. |
| P2 | Drafter trained on coding traces | Unknown / low | Compatibility | [OceanZ](https://huggingface.co/OceanZ/Qwen4-35B-A3B-DFlash2) also describes seven proposals. Verify compatibility and license before a separate pack experiment. |
| P2 | Selective prompt processing | High cold prefill / low locally | High | [Strata experiment](https://github.com/Niko1221/Strata/pull/9651) targets other hardware. Keep opt-in. Compare code retrieval, exact citations, positions and cached draft features. |
| P3 | Storage and pack management | Small with RAM residency / medium | Low for metadata only | [Storage discussion](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/discussions/18) matters most with actual disk faults. [Pack tooling](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-Basalt/discussions/2) addresses workflow. |
| P3 | Attention residual changes | Unproven / low | High | [Separate Strata research](https://github.com/Niko1221/Strata/pull/8511) changes the computation. Require independent quality evidence before considering it. |

## P0 follow-up for concurrent long prompts

- Shared KV pressure can leave room for only a 256-row prompt workspace. Single-GPU automatic prefill now tries to retain a workspace for up to 2,048 rows when other slots hold KV. This uses the existing segmented expert cache and host overflow path. If the predicted overflow would breach the RAM reserve, the original admission floor applies. The configured VRAM cap remains an upper bound. A tradeoff is earlier host KV traffic during decode. Check the engine log for `shared KV: protecting`, actual chunk sizes, RAM KV usage and decode gaps. Existing allocations are not migrated.
- Cost-aware draft scheduling now fits separate timing models for up to two, three to four and five or more active slots. Each needs its own warmup. This does not require enabling a drafter for the prompt change to work.
- Only CPU correctness and dashboard tests were run for this follow-up. Throughput and output quality at long context are unmeasured. Compare equal fresh prompt lengths with similar prefix reuse and simultaneous slots. Track cancellations and time spent parked separately.

## CPU expert dispatch and read-ahead

The read-ahead fast path checks whether every expert has a RAM copy before creating or notifying the worker. A mixed batch still passes through the worker's residency check. This bypass covers the CPU read-ahead queue only.

For single-pool AVX2 NVFP4 layers with at least four jobs, the scheduler starts popular experts first. An expert with at least three routed tokens and at least twice the lower median now gets twice the usual number of gate/up and down row slices when the dimensions and task counter permit. Each slice retains all its tokens. The last gate/up slice still quantizes exactly once before downstream workers read its outputs. The existing kernels and accumulation order are unchanged.

For optional diagnostics, set `$env:BASALT_TRACE_EXPERT_CPU='1'` before launching the server from that PowerShell session. Leave unset for ordinary use. The process reads the flag at startup or first use. The trace samples every 1,021st pool epoch. For a sampled layer, group worker lines by epoch within one pool. Worker -1 is the calling thread. Compare the largest and median `last_us` values for finish skew. Subtract the earliest `first_us` from the latest `last_us` for wall span. The ratio `weight_bytes / span_us / 1000` is logical weight GB/s. Repeated cache hits, reads of input and output arrays and memory traffic outside the pool can make physical bandwidth very different.

The read-ahead worker reports cumulative nonempty queue drains, entries and wall microseconds on its first drain and every 1,024 drains thereafter. A drain can combine notifications. These counters cannot establish disk activity or hardware cache misses. Correlate with OS disk I/O and CPU hardware counters before attributing a speed change to either. No performance benchmark was run.

## Continuation and KV experiments

The prefix scan compares blocks of 256 token IDs and locates the first differing ID exactly. The existing media, checkpoint and draft restore rules still apply. Run `python tools/prompt_stats.py engine.log` to group completed reads by total prompt length and whether any tokens were reused. Exclude changes in concurrency, new token count and prompt content before comparing timings.

Two environment switches are off by default. Set them before starting the engine.

- `BASALT_EXP_KV_LOCALITY=1` pairs adjacent first-fit decode groups. Equal-width nonleaders may trade places if both groups' combined distance to their leaders decreases. Each slot runs once and moves at most one group. Single groups, prompt rounds, adaptive grouping, reproducible mode and split pipeline execution keep their existing schedule. Similar history length is a proxy for work, with no guarantee of physical page adjacency.
- `BASALT_EXP_KV_PREFETCH=1` hints the next valid V tile to L2 during direct NVFP4 verification. Requires `BASALT_EXP_DIRECT_NVFP4=1` and a compatible kernel. No extra KV pages are allocated. The hint can compete with other reads.

The KV mapping counters report allocated bytes and cumulative host mappings. Actual PCIe traffic and stalls require a profiler. Compare them with the batch gap and running count. Direct attention logs distinguish segmented and solo selection. Deferred GDN logs the first and every 256th launch with cumulative folded rows. Kernel parity alone cannot establish full-model logit agreement at long context.
