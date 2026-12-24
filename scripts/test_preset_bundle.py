"""Tests of scripts/preset_bundle.py: selection, determinism, manifest integrity, path safety."""

import hashlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preset_bundle as pb  # noqa: E402


def row(path, status="ok", frame_loops=0, memory=0, frame_ms=1.0, gpu_ms=1.0, fallbacks=0, textures="", missing=""):
    return "\t".join(
        str(c)
        for c in [path, status, "ProjectM", 0, frame_loops, memory, 5.0, frame_ms, frame_ms, gpu_ms, fallbacks,
                  textures, missing]
    )


class Bundle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "presets/Fractal").mkdir(parents=True)
        (root / "presets/Geometric").mkdir(parents=True)
        (root / "textures").mkdir()
        (root / "presets/! Transition").mkdir(parents=True)
        for p in ["Fractal/a.milk", "Fractal/b.milk", "Geometric/c.milk", "Geometric/d.milk", "Geometric/e.milk",
                  "! Transition/fade.milk"]:
            (root / "presets" / p).write_text(f"[preset00]\n// {p}\n")
        (root / "textures/clouds.jpg").write_bytes(b"jpeg")
        (root / "textures/unused.png").write_bytes(b"png")
        (root / "sources.json").write_text(json.dumps({
            "presets": {"repository": "https://example.org/cream", "commit": "a" * 40},
            "textures": {"repository": "https://example.org/tex", "commit": "b" * 40},
        }))
        (root / "check.tsv").write_text("\n".join([
            row("Fractal/a.milk", textures="clouds"),
            row("Fractal/b.milk", status="load_error: syntax"),
            row("Geometric/c.milk", frame_loops=5_000_000),
            row("Geometric/d.milk", frame_ms=50.0),
            row("Geometric/e.milk"),
            row("! Transition/fade.milk"),
        ]) + "\n")
        self.root = root

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, out):
        r = self.root
        with redirect_stdout(io.StringIO()):
            pb.main(["build", str(r / "check.tsv"), "--presets", str(r / "presets"), "--textures",
                     str(r / "textures"), "--sources", str(r / "sources.json"), "--version", "3",
                     "--release-url", "https://example.org/releases/presets-v3", "--out", str(out)])
        return out

    def test_keeps_only_presets_within_the_limits_and_their_textures(self):
        out = self.build(self.root / "out")
        with zipfile.ZipFile(out / "lactea-presets-3.zip") as z:
            names = sorted(z.namelist())
            manifest = json.loads(z.read("manifest.json"))
            for f in manifest["presets"] + manifest["textures"] + [manifest["notice"]]:
                data = z.read(f["path"])
                self.assertEqual(hashlib.sha256(data).hexdigest(), f["sha256"])
                self.assertEqual(len(data), f["bytes"])
        self.assertEqual(names, ["NOTICE.md", "manifest.json", "presets/Fractal/a.milk",
                                 "presets/Geometric/e.milk", "textures/clouds.jpg"])
        self.assertEqual([p["category"] for p in manifest["presets"]], ["Fractal", "Geometric"])
        index = json.loads((out / "lactea-presets.json").read_text())
        archive = (out / "lactea-presets-3.zip").read_bytes()
        self.assertEqual(index["sha256"], hashlib.sha256(archive).hexdigest())
        self.assertEqual(index["bytes"], len(archive))
        self.assertEqual(index["url"], "https://example.org/releases/presets-v3/lactea-presets-3.zip")
        self.assertEqual((index["version"], index["presets"], index["textures"]), (3, 2, 1))

    def test_same_inputs_give_the_same_bytes(self):
        a = (self.build(self.root / "a") / "lactea-presets-3.zip").read_bytes()
        b = (self.build(self.root / "b") / "lactea-presets-3.zip").read_bytes()
        self.assertEqual(a, b)

    def test_incomplete_reports_are_rejected(self):
        report = self.root / "check.tsv"
        full = report.read_text()
        first = full.splitlines(keepends=True)[0]
        for text in [full.replace(first, ""), full + first, full + row("Fractal/gone.milk") + "\n"]:
            report.write_text(text)
            with self.assertRaises(SystemExit) as e:
                self.build(self.root / "out")
            self.assertIn("do not match", str(e.exception))
        self.assertFalse((self.root / "out").exists())

    def test_unsafe_paths_are_rejected(self):
        for p in ["../x.milk", "/abs.milk", "a//b.milk", "a/./b.milk", "C:/x.milk", "a\x01.milk", ""]:
            with self.assertRaises(ValueError, msg=p):
                pb.safe_relpath(p)
        self.assertEqual(pb.safe_relpath("Fractal\\a.milk"), "Fractal/a.milk")

    def test_starter_picks_texture_free_presets_across_categories(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            pb.main(["starter", str(self.root / "check.tsv"), "--count", "5"])
        self.assertEqual(buf.getvalue().split(), ["Geometric/e.milk"])


if __name__ == "__main__":
    unittest.main()
