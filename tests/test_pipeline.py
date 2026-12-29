"""End-to-end runs with the free mock model, in a temporary runs/ folder."""
import argparse
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from firefly import config
from firefly.__main__ import main


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.patches = [mock.patch.object(config, "RUNS", root / "runs"), mock.patch.object(config, "RESULTS", root / "results"),
                        mock.patch("firefly.runio.RUNS", root / "runs"), mock.patch("firefly.runio.RESULTS", root / "results")]
        for p in self.patches:
            p.start()
        self.root = root

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def test_solo_crowd_population(self):
        main(["run", "solo", "--run-id", "t-solo", "--model", "mock", "--prompts", "30", "--workers", "2"])
        self.assertTrue((self.root / "results/solo/t-solo.png").exists())
        main(["run", "crowd", "--run-id", "t-crowd", "--model", "mock", "--n", "5,10", "--f", "0,100", "--boards", "3"])
        # 2 sizes x 2 shares x 3 boards x 5 sampled replies per board
        self.assertEqual(len((self.root / "runs/crowd/t-crowd/calls.jsonl").read_text().splitlines()), 60)
        for cond in ("coupled", "blind", "habit"):
            extra = ["--habit-from", "t-solo"] if cond == "habit" else []
            main(["run", "population", "--run-id", f"t-pop-{cond}", "--model", "mock", "--agents", "5", "--days", "3",
                  "--condition", cond, *extra])
            self.assertEqual(len((self.root / f"runs/population/t-pop-{cond}/calls.jsonl").read_text().splitlines()), 15)
        main(["analyze", "population", "t-pop-coupled", "t-pop-blind", "t-pop-habit", "--solo-from", "t-solo"])
        self.assertTrue((self.root / "results/population/t-pop-coupled+t-pop-blind+t-pop-habit.png").exists())

    def test_resume_skips_done(self):
        args = ["run", "population", "--run-id", "t-res", "--model", "mock", "--agents", "4", "--days", "2"]
        main(args)
        main(args)  # second call finds every (day, agent) done
        self.assertEqual(len((self.root / "runs/population/t-res/calls.jsonl").read_text().splitlines()), 8)


if __name__ == "__main__":
    unittest.main()
