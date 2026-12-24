"""Tests of scripts/fdregress.py: presets and stages that stopped rendering."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "fdregress.py"


def stage(name, psnr):
    return {"stage": name, "psnr_min": psnr, "psnr_median": psnr}


class FdRegress(unittest.TestCase):
    def compare(self, before, after):
        with tempfile.TemporaryDirectory() as td:
            for side, entries in (("before", before), ("after", after)):
                d = Path(td, side, "step")
                d.mkdir(parents=True)
                report = {"entries": [{"preset": k, "stages": v} for k, v in entries.items()]}
                (d / "corpus.json").write_text(json.dumps(report))
            cmd = [sys.executable, SCRIPT, Path(td, "before"), Path(td, "after"), "--modes", "step"]
            return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout

    def test_what_no_longer_renders_is_worse(self):
        good = [stage("final", 50.0), stage("main", "inf")]
        before = {"crashed": good, "lost_stage": good, "nan": good, "same": good}
        after = {
            "crashed": [],
            "lost_stage": good[:1],
            "nan": [stage("final", "nan"), good[1]],
            "same": good,
        }
        out = self.compare(before, after)
        self.assertIn("step: 4 stage-metrics worse", out)
        self.assertEqual(sum("crashed" in line for line in out.splitlines()), 2)

    def test_presets_outside_a_filtered_run_are_only_counted(self):
        good = [stage("final", 50.0)]
        out = self.compare({"a": good, "b": good}, {"a": good})
        self.assertIn("step: 0 stage-metrics worse", out)
        self.assertIn("1 presets of the first report are not in the second", out)


if __name__ == "__main__":
    unittest.main()
