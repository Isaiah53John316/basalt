"""Check prompt timing classification without launching an engine."""

import unittest

from tools.prompt_stats import prompt_stats


class PromptStatsTests(unittest.TestCase):
    def test_prompt_stats(self):
        assert prompt_stats([
            "12-16 02:22:15 basalt serve: prompt 50 tokens = 0 reused + 50 read in 100 ms (500 tok/s)",
            "prompt 50 tokens = 25 reused + 25 read in 50 ms",
            "prompt 50 tokens = 10 reused + 30 read in 80 ms",
            "prompt 50 tokens = 0 reused + 50 read in 120 ms cancelled",
            "prompt 50 tokens = 25 reused + 25 of 25 read in 25 ms",
            "prompt 51 tokens = 50 reused + 1 read in 0 ms",
        ]) == {("cold", 50): [100.0], ("cached", 50): [50.0], ("cached", 51): [0.0]}
