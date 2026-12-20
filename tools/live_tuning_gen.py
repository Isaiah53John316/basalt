#!/usr/bin/env python3
"""Write every file made from data/live_tuning.json, or with --check say which ones differ from it.

    python3 tools/live_tuning_gen.py            # after editing data/live_tuning.json: writes the files, then commit them with it
    python3 tools/live_tuning_gen.py --check    # exit 1 naming each file that differs (the lint job runs it)

The live-tuning contract (the poll interval, the tuning file's byte cap, the draft aggressiveness range,
default and price step, the kernel knob ranges) is declared once in data/live_tuning.json. The engine's
constants are generated from it; serve/engine/process.py and tools/windows-control read the spec itself.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "data" / "live_tuning.json"
NAMESPACE = "basalt::models::qwen4exp::serve"


def cpp_constants(spec: dict) -> str:
    agg = spec["draft_aggressiveness"]
    rows = [("kLivePollMs", spec["poll_ms"]), ("kLiveMaxBytes", spec["max_bytes"]),
            ("kLiveAggressionMin", agg["min"]), ("kLiveAggressionMax", agg["max"]),
            ("kLiveAggressionDefault", agg["default"]), ("kLivePriceStep", f"{agg['price_step']!r}f")]
    for key, knob in spec["knobs"].items():
        name = "".join(word.capitalize() for word in key.split("-"))
        rows += [(f"kLive{name}Min", knob["min"]), (f"kLive{name}Max", knob["max"])]
    lines = [f"inline constexpr int {name} = {value};" if isinstance(value, int)
             else f"inline constexpr float {name} = {value};" for name, value in rows]
    return ("// Generated from data/live_tuning.json by tools/live_tuning_gen.py. Do not edit.\n"
            "#pragma once\n"
            f"namespace {NAMESPACE} {{\n" + "\n".join(lines) + f"\n}}  // namespace {NAMESPACE}\n")


def outputs() -> dict[str, str]:
    text = SPEC.read_text(encoding="utf-8")
    return {"src/models/qwen4exp/serve/live_tuning_contract.inc": cpp_constants(json.loads(text)),
            "tools/windows-control/live_tuning.json": text}


def main(argv: list[str]) -> int:
    files = outputs()
    if "--check" in argv:
        stale = []
        for path, text in files.items():
            file = ROOT / path
            have = file.read_text(encoding="utf-8") if file.is_file() else None
            if have != text:
                stale.append(f"{path}: {'missing' if have is None else 'differs from data/live_tuning.json'}; "
                             f"run python3 tools/live_tuning_gen.py")
        print("\n".join(stale), file=sys.stderr, end="\n" if stale else "")
        return 1 if stale else 0
    for path, text in files.items():
        file = ROOT / path
        if not file.is_file() or file.read_text(encoding="utf-8") != text:
            file.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
