"""Live tuning must throttle admission without displacing a cached conversation."""
import json
from pathlib import Path
import tempfile
import time
import unittest

from serve import ROOT
from serve.engine.live_spec import KNOB_PATH
from serve.engine.process import LiveLimits, ProcessEngine

# The contract the engine and the panel share, data/live_tuning.json; the boundary cases below are
# driven from it so the suite and the spec cannot drift apart.
SPEC = json.loads((ROOT / "data" / "live_tuning.json").read_text(encoding="utf-8"))
AGG = SPEC["draft_aggressiveness"]
KNOBS = SPEC["knobs"]


def knob_value(key, knob, over=False):
    """A valid value for a knob, or one past its bound when `over`."""
    if key in KNOB_PATH:
        return "p" * (knob["max"] + (1 if over else 0))
    return knob["max"] + (1 if over else 0)


class LiveAdmissionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "live.json"
        self.data = {"spec": "auto", "pool-workers": "auto", "prefill-cpu-share": "auto",
                     "max-running": 1, "max-context": 131072}
        e = self.engine = ProcessEngine.__new__(ProcessEngine)
        e.max_context = 262144
        e.batch = 6
        e.live_limits = LiveLimits(self.path, 6, 262144, 8, 12)
        e.slot_busy = [True] + [False] * 5
        e.slot_order = list(range(6))
        e.slot_held = [200000] + [0] * 5
        e.slot_used = [0.] * 6
        e.slot_owner = {}
        e.slot_cancelled = [False] * 6
        self.put(self.data)

    def put(self, data):
        self.path.write_text(json.dumps(data), encoding='utf-8')
        self.engine.live_limits.after = 0

    def test_drain_and_reopen(self):
        e = self.engine
        self.assertIsNone(e.pick_slot([0]*6, 20))
        self.assertEqual(e.max_context, 131072)
        self.assertEqual(e._max_context, 262144)
        self.put(dict(self.data, **{"max-running": 2, "max-context": 262144,
                                    "spec": 3, "pool-workers": 8, "prefill-cpu-share": .25}))
        self.assertIn(e.pick_slot([0]*6, 20), range(1, 6))
        self.assertEqual(e.max_context, 262144)
        self.assertTrue(e.slot_busy[0])
        self.assertEqual(e.slot_held[0], 200000)

    def test_draft_aggressiveness(self):
        live = self.engine.live_limits
        for v in (0, 50, 73, 100):
            self.put({**self.data, "max-running": 4, "draft-aggressiveness": v})
            self.assertEqual(live.read(), (4, 131072))
            self.assertFalse(live.invalid)
        for v in (101, -1, 1.5, True, 'auto', None):
            self.put({**self.data, "draft-aggressiveness": v})
            self.assertEqual(live.read(), (4, 131072))
            self.assertTrue(live.invalid)
        for extra in ('"draft-aggression": 1', '"spec": 1'):
            self.path.write_text(json.dumps(self.data)[:-1] + ', ' + extra + '}')
            live.after = 0
            self.assertEqual(live.read(), (4, 131072))
            self.assertTrue(live.invalid)
        self.put({**self.data, "max-running": 4, "draft-aggressiveness": AGG["max"]})
        self.assertEqual(live.read(), (4, 131072))
        self.assertFalse(live.invalid)
        self.put({**self.data, "max-running": 4, "draft-aggressiveness": AGG["max"] + 1})
        self.assertEqual(live.read(), (4, 131072))
        self.assertTrue(live.invalid)

    def test_kernel_knobs(self):
        live = self.engine.live_limits
        self.put({**self.data, "moe-cfg": 5, "hc-2cta": 0, "mid-db": 3})
        self.assertEqual(live.read(), (1, 131072))
        self.assertFalse(live.invalid)
        for key, value in (("moe-cfg", 6), ("moe-cfg", -1), ("hc-2cta", 3), ("mid-db", 4),
                           ("moe-cfg", True), ("moe-cfg", "auto")):
            self.put({**self.data, key: value})
            self.assertEqual(live.read(), (1, 131072))
            self.assertTrue(live.invalid)
        for key, knob in KNOBS.items():
            self.put({**self.data, key: knob_value(key, knob)})
            self.assertEqual(live.read(), (1, 131072))
            self.assertFalse(live.invalid)
            self.put({**self.data, key: knob_value(key, knob, over=True)})
            self.assertEqual(live.read(), (1, 131072))
            self.assertTrue(live.invalid)

    def test_fractional_knobs(self):
        live = self.engine.live_limits
        for key in ("adapt-decay", "decode-cpu-share", "cum-scale"):
            self.put({**self.data, key: 0.5})
            self.assertEqual(live.read(), (1, 131072))
            self.assertFalse(live.invalid)
        for key, value in (("adapt-decay", 1.5), ("adapt-decay", -0.1), ("cum-scale", 0.04),
                           ("cum-scale", 8.5), ("decode-cpu-share", 1.1), ("adapt-decay", True),
                           ("adapt-decay", "auto"), ("adapt-decay", "0.85")):
            self.put({**self.data, key: value})
            self.assertEqual(live.read(), (1, 131072))
            self.assertTrue(live.invalid)

    def test_path_knob(self):
        live = self.engine.live_limits
        self.put({**self.data, "expert-profile-save": "D:\\prof\\live.json"})
        self.assertEqual(live.read(), (1, 131072))
        self.assertFalse(live.invalid)
        for value in ("", 5, True, "p" * 513):
            self.put({**self.data, "expert-profile-save": value})
            self.assertEqual(live.read(), (1, 131072))
            self.assertTrue(live.invalid)
        self.put({**self.data, "expert-profile-save-every": 0})
        self.assertEqual(live.read(), (1, 131072))
        self.assertFalse(live.invalid)
        self.put({**self.data, "expert-profile-save-every": 10081})
        self.assertEqual(live.read(), (1, 131072))
        self.assertTrue(live.invalid)

    def test_all_panel_controls_together(self):
        live = self.engine.live_limits
        panel = {**self.data, "draft-aggressiveness": AGG["max"],
                 **{key: knob_value(key, knob) for key, knob in KNOBS.items()}}
        self.put(panel)
        self.assertEqual(live.read(), (1, 131072))
        self.assertFalse(live.invalid)
        self.put({**panel, "max-running": 5, "decode-bus-percent": 101})
        self.assertEqual(live.read(), (1, 131072))
        self.assertTrue(live.invalid)

    def test_file_cap(self):
        live = self.engine.live_limits
        doc = json.dumps(self.data)
        self.path.write_text(doc + " " * (SPEC["max_bytes"] - len(doc)), encoding="utf-8")
        live.after = 0
        self.assertEqual(live.read(), (1, 131072))
        self.assertFalse(live.invalid)
        self.path.write_text(doc + " " * (SPEC["max_bytes"] + 1 - len(doc)), encoding="utf-8")
        live.after = 0
        self.assertEqual(live.read(), (1, 131072))
        self.assertTrue(live.invalid)

    def test_poll_interval(self):
        live = self.engine.live_limits
        live.read()
        self.assertGreater(live.after, time.monotonic())
        self.assertLessEqual(live.after - time.monotonic(), SPEC["poll_ms"] / 1000.0)

    def test_retain_last_valid_document(self):
        live = self.engine.live_limits
        self.assertEqual(live.read(), (1, 131072))
        for key, value in (("spec", 9), ("max-running", True), ("max-context", 262145),
                           ("pool-workers", 13), ("prefill-cpu-share", -1)):
            self.put({**self.data, "max-running": 6, key: value})
            self.assertEqual(live.read(), (1, 131072))
            self.assertTrue(live.invalid)
        self.path.write_text('{"spec":')
        live.after = 0
        self.assertEqual(live.read(), (1, 131072))
        self.put(self.data)
        self.assertEqual(live.read(), (1, 131072))
        self.assertFalse(live.invalid)
