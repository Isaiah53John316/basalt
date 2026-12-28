"""The live-tuning contract, data/live_tuning.json: declared once, read here by the server.

tools/live_tuning_gen.py derives the engine's constants from the same spec.
"""
from __future__ import annotations

import json

from serve import ROOT

PATH = ROOT / "data" / "live_tuning.json"
_SPEC = json.loads(PATH.read_text(encoding="utf-8"))

POLL_S = _SPEC["poll_ms"] / 1000.0
MAX_BYTES = _SPEC["max_bytes"]
_AGG = _SPEC["draft_aggressiveness"]
AGG_MIN, AGG_MAX, AGG_DEFAULT = _AGG["min"], _AGG["max"], _AGG["default"]
KNOB_MAX = {key: knob["max"] for key, knob in _SPEC["knobs"].items()}
KNOB_MIN = {key: knob["min"] for key, knob in _SPEC["knobs"].items()}
# "float" knobs take an integer or a fractional value; "path" knobs take a string within the
# length bound; the rest are integers only.
KNOB_FLOAT = {key for key, knob in _SPEC["knobs"].items() if knob.get("type") == "float"}
KNOB_PATH = {key for key, knob in _SPEC["knobs"].items() if knob.get("type") == "path"}
