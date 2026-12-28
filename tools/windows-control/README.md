# Qwen4 live tuning on Windows

Optional control panel for the experimental single-GPU Qwen4 branch based on Basalt v0.7.3. Build the engine and use the Python server from the same revision. No model, binaries or personal settings are bundled.

## Layout

Copy the BAT, PowerShell and live_tuning.json files together into a dedicated installation directory. live_tuning.json is generated from data/live_tuning.json by tools/live_tuning_gen.py; the panel and the launcher read their aggressiveness and knob ranges and defaults from it. Keep the compiled distribution including bin/basalt.exe and serve/ under runtime/basalt-v0.7.3-integration/. The launcher also accepts runtime/basalt-v0.7.3-live/ as a fallback when Integration is absent. Use a matching build from this branch for the experiments. Provide venv/Scripts/python.exe with Basalt dependencies, the CUDA 13 cuBLAS and cuBLASLt DLLs in cuda13/, and optionally FFmpeg DLLs in ffmpeg/9.1/bin/. The launcher expects the shared KV option below. Removing it selects an optional stock runtime at runtime/basalt-v0.7.3-windows-x64/.

Create basalt_config.json alongside the scripts. This example targets one Qwen4 pack with DFlash2, a 16 GiB GPU and substantial host memory. Adjust both absolute paths, memory and concurrency for the installation.

```json
{
  "version": 2,
  "models": [{
    "model": "C:/Basalt/models/qwen4.basalt", "alias": "qwen4-local",
    "drafter": "dflash2", "gpu": "0", "spec": 8,
    "max-running": 6, "max-context": 262144,
    "kv": "nvfp4", "vision": "dynamic", "fit-max-tokens": true
  }],
  "engine": {
    "live-tuning-file": "C:/Basalt/basalt_tuning.json",
    "kv-vram-mib": 3072, "kv-resident": 0,
    "pool-workers": 12, "prefill": "auto", "prefill-cpu-share": 0.5,
    "resident-experts": true, "ple-io": "ram",
    "vram-reserve-mib": 2048, "ram-reserve-mib": 8192,
    "route-prior": false, "route-tail-skip": false
  },
  "server": {"host": "127.0.0.1", "port": 8081}
}
```

Create basalt_tuning.json in the same directory. The draft aggressiveness field is optional. Existing five-field files retain level 50.

```json
{
  "spec": "auto",
  "draft-aggressiveness": 50,
  "pool-workers": "auto",
  "prefill-cpu-share": "auto",
  "max-running": 6,
  "max-context": 262144
}
```

The kernel knobs — `moe-cfg` (0 to 5), `hc-2cta` (0 to 2) and `mid-db` (0 to 3) — and the tier, bus and gate knobs — `prompt-spread`, `spec-dynamic-width` and `expert-predict` (0 or 1), `decode-bus-percent` (0 to 100), `adapt-decay` (0 to 1), `adapt-every` (1 to 64), `adapt-swaps` (1 to 512, clamped to the startup value), `decode-cpu-share` (0 to 1), `cum-scale` (0.05 to 8), `prompt-floor-rows` (1 to 8192), `floor-bind` (0 or 1), `expert-profile-save` (a path) and `expert-profile-save-every` (0 to 10080 minutes) — are optional too; an absent one leaves the `--exp` gate, the startup option or the kernel's default in charge. The kernel knobs take effect at the next kernel launch; the rest at the next drained boundary.

## Draft aggressiveness

With the matching Integration build and server, open Live tuning and enter a whole number from 0 through 100. Choose **Apply live**. The **50** button resets the field to the original policy. Lower values favor shorter verification windows. Higher values admit lower-confidence prefixes and discount the estimated time for additional rows. A value of 0 still permits speculation. Use a live window of 1 to verify only anchors.

At 50 the price multiplier is 1. Each point above 50 reduces it by 0.015. Each point below 50 increases it by the same amount. The per-slot confidence threshold uses this multiplier. When cost-aware drafting is enabled, the multi-slot scheduler also applies it to incremental row time and excludes candidates beyond each tuned slot's own window before allocating rows. Sampling and the target verification rule are unchanged. This control cannot widen the pack's learned draft block.

Check the engine log for **draft-aggressiveness** after a request starts. With cost-aware drafting enabled, the **draft funnel** line counts available candidates, verified neural rows and accepted neural rows over 128 eligible multi-slot rounds at one price. It excludes prompt reads. The full-block counters show how often the widest observed proposal was available, fully checked and fully matched. Compare all-agent elapsed time, tokens per second and p95 response gaps on matched runs. See the [performance investigation](../../qwen4-draft-roadmap.md).

## Operation

Open Basalt-Control.bat. Apply live writes the second file atomically. The supported single-GPU DFlash2 batch path reads changes at safe boundaries. Use auto or set the verification cap to 1 through 8 rows including the anchor, the worker count to 1 through the allocated ceiling, and CPU share to 0 through 1. A one-row cap keeps the drafter loaded. Automatic tuning uses draft acceptance, CPU work samples and prefill timing. CPU and GPU rounding may differ.

The server accepts new requests within the live concurrency and context limits. Lowering concurrency lets existing requests drain. Larger physical allocations need Save startup and Restart. Stop and Restart terminate active work on the matching local instance. Check /metrics for max_running_live, max_context_live and live_file_valid.

Both optional routing changes can reduce quality. Keep them off by default. For Qwen4, route-tail-skip accepts 1 through 7 and protects that many top ranks. Lower values allow more low-ranked misses to be dropped. Route-prior accepts a positive bias through 16 toward cached experts. Start at 0.05 if experimenting. No quality or speed guarantee is implied.

## Performance page

Select the highlighted choices and click **Save startup**. **Restart** uses the saved settings and ends active requests. Use **Undo last save** on any startup page to restore the previous startup file. Live tuning remains separate.

| Control | Initial setting | Effect |
| --- | --- | --- |
| Cost-aware drafting | On | Prices extra verification rows across concurrent requests. |
| Cost-weighted expert caching | Off | Adjusts placement priority on compatible same-size expert tiers. |
| Deferred GDN updates | Off | On defers recurrent work. Check also compares state and costs extra time. |
| Direct NVFP4 attention | Off | Selects the experimental attention path. Requires NVFP4 KV. |
| KV prefetch | Off | Hints the next value tile to L2. Requires Direct NVFP4 attention and NVFP4 KV. |
| KV batch locality | Off | Swaps equal-width slots between neighboring decode groups to bring similar histories together. Has no effect when all slots fit in one group. |

The single-model panel stores these choices together in the engine.exp string, preserving unrelated experiment entries. Use the supplied Start-Basalt.ps1 script to apply them. It maps draft_cost, expert_cost, direct_nvfp4, kv_prefetch and kv_locality to process environment switches. Basalt reads gdn_fold directly. Explicit saved choices override inherited switches. Run Start-Basalt.ps1 -CheckSettings to inspect the selected executable directory and switches without starting the server.

Auto workers and adaptive prefill remain on the Live tuning page. Timing and KV mapping counters are diagnostics and require no switches.
