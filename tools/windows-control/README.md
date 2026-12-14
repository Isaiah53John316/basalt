# Qwen4 live tuning on Windows

Optional control panel for the experimental single-GPU Qwen4 branch based on Basalt v0.7.3. Build the engine and use the Python server from the same revision. No model, binaries or personal settings are bundled.

## Layout

Copy the BAT and PowerShell files together into a dedicated installation directory. Keep the compiled distribution including bin/basalt.exe and serve/ under runtime/basalt-v0.7.3-live/. Provide venv/Scripts/python.exe with Basalt dependencies, the CUDA 13 cuBLAS and cuBLASLt DLLs in cuda13/, and optionally FFmpeg DLLs in ffmpeg/9.1/bin/. The launcher expects the shared KV option below. Removing it selects an optional stock runtime at runtime/basalt-v0.7.3-windows-x64/.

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

Create basalt_tuning.json in the same directory. Include exactly these five keys.

```json
{
  "spec": "auto",
  "pool-workers": "auto",
  "prefill-cpu-share": "auto",
  "max-running": 6,
  "max-context": 262144
}
```

## Operation

Open Basalt-Control.bat. Apply live writes the second file atomically. The supported single-GPU DFlash2 batch path reads changes at safe boundaries. Use auto or set the verification cap to 1 through 8 rows including the anchor, the worker count to 1 through the allocated ceiling, and CPU share to 0 through 1. A one-row cap keeps the drafter loaded. Automatic tuning uses draft acceptance, CPU work samples and prefill timing. CPU and GPU rounding may differ.

The server accepts new requests within the live concurrency and context limits. Lowering concurrency lets existing requests drain. Larger physical allocations need Save startup and Restart. Stop and Restart terminate active work on the matching local instance. Check /metrics for max_running_live, max_context_live and live_file_valid.

Both optional routing changes can reduce quality. Keep them off by default. For Qwen4, route-tail-skip accepts 1 through 7 and protects that many top ranks. Lower values allow more low-ranked misses to be dropped. Route-prior accepts a positive bias through 16 toward cached experts. Start at 0.05 if experimenting. No quality or speed guarantee is implied.
