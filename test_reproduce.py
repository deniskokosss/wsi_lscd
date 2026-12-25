"""Lightweight regression checks. Run with python -m unittest."""
from argparse import Namespace
from pathlib import Path
import statistics
import unittest

from reproduce import BENCHES, REFERENCE, SYSTEMS, TASKS, command, scores


class ReproductionTests(unittest.TestCase):
    def test_cc_jsd_configs(self):
        args = Namespace(vectorizer=None, words=None, seed=0)
        for system, vector, cluster in (("glossreader", "glm", "glm2"),
                                        ("deepmistake", "dm_enrues", "dm2")):
            cmd = command(system, "en12", "test.tsv", args)
            self.assertNotIn("--wic_llm_cfg", cmd)
            for flag, stem in (("-vc", vector), ("-cc", "correlation_clustering_" + cluster)):
                config = Path(cmd[cmd.index(flag) + 1])
                self.assertEqual(config.stem, stem)
                self.assertTrue(config.is_file())

    def test_tables(self):
        expected = {
            "baseline": (0.801, 0.417, 0.749),
            "edges": (0.817, 0.478, 0.784),
            "threshold": (0.818, 0.481, 0.791),
            "quest": (0.832, 0.541, 0.823),
        }
        for system in SYSTEMS:
            data = scores(REFERENCE / f"{system}.tsv")
            self.assertEqual(len(data), 27)
            for task, target in zip(TASKS, expected[system]):
                values = [data[bench, task] for bench in BENCHES
                          if task != TASKS[1] or not bench.startswith("ru")]
                self.assertEqual(round(statistics.mean(values), 3), target)

    def test_commands(self):
        args = Namespace(vectorizer=None, words=None, seed=0, cache_tag=None)
        for system in SYSTEMS:
            for bench in BENCHES:
                cmd = command(system, bench, "test.tsv", args)
                for arg in cmd:
                    if arg.endswith(".yaml"):
                        self.assertTrue(Path(arg.split("=")[-1]).is_file(), arg)
                if system == "baseline":
                    self.assertNotIn("--wic_llm_cfg", cmd)
                    continue
                cut = "7.5" if bench[:2] in ("de", "es", "sv", "ru") else "5.5"
                self.assertIn(f"cc_threshold={cut}", cmd)
                if system == "quest":
                    config = Path(cmd[cmd.index("--wic_llm_cfg") + 1]).read_text(encoding="utf-8")
                    self.assertIn(f"cc_threshold: {cut}", config)
                    self.assertIn("max_llm_calls_per_word: 100", config)
                    self.assertIn("disable_reasoning: false", config)
