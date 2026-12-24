#!/usr/bin/env python3
"""Curate and package a preset bundle from `lactea-preset-check` reports (stdlib only).

`build` keeps the presets that load, translate every shader, find every texture and stay within the budgets and
cost limits a host ships with, then writes:

* `lactea-presets-<version>.zip`: `presets/<category>/<name>.milk`, the `textures/` they use, `manifest.json` (every
  file with its SHA-256 and size, the sources, the limits) and `NOTICE.md`; entries sorted with fixed timestamps, so
  the same inputs give the same bytes;
* `lactea-presets.json`: the index a host reads to find and verify the archive (version, URL, SHA-256, sizes);
* `SHA256SUMS`.

`starter` lists a small, cheap, texture-free selection across categories for a host to ship inside its package.
"""

import argparse
import hashlib
import io
import json
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path

COLUMNS = [
    "path", "status", "compat", "init_loops", "frame_loops", "memory", "load_ms",
    "frame_ms_max", "frame_ms_mean", "gpu_ms_mean", "fallbacks", "textures", "missing",
]
SCHEMA = 1
# What lactea-preset-check looks for (`lactea_host::scan_preset_files` without `.milk2`).
PRESET_SUFFIXES = (".milk", ".prjm")
FIXED_TIME = (1980, 1, 1, 0, 0, 0)
INDEX_NAME = "lactea-presets.json"


# Cream of the Crop's transition helpers ("Slow transition to black ..."): meant to run between two presets, they look
# broken when a shuffled playlist shows one on its own.
EXCLUDED_CATEGORIES = ("! Transition",)


class Limits:
    """What a preset may need to be bundled. The defaults leave headroom below the engine's own budgets."""

    def __init__(self, loop_budget=1 << 20, memory_budget=32 << 20, frame_ms=8.0, gpu_ms=40.0,
                 excluded=EXCLUDED_CATEGORIES):
        self.loop_budget = loop_budget
        self.memory_budget = memory_budget
        self.frame_ms = frame_ms
        self.gpu_ms = gpu_ms
        self.excluded = tuple(excluded)

    def as_dict(self):
        return {
            "loop_budget": self.loop_budget,
            "memory_budget": self.memory_budget,
            "max_frame_cpu_ms": self.frame_ms,
            "max_frame_gpu_ms": self.gpu_ms,
            "excluded_categories": list(self.excluded),
        }


def read_reports(paths):
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                cols = line.rstrip("\n").split("\t")
                if len(cols) != len(COLUMNS):
                    raise ValueError(f"{p}: expected {len(COLUMNS)} columns, got {len(cols)}: {line[:80]!r}")
                r = dict(zip(COLUMNS, cols))
                for k in ("init_loops", "frame_loops", "memory", "fallbacks"):
                    r[k] = int(r[k])
                for k in ("load_ms", "frame_ms_max", "frame_ms_mean", "gpu_ms_mean"):
                    r[k] = float(r[k])
                r["textures"] = [t for t in r["textures"].split(",") if t]
                r["missing"] = [t for t in r["missing"].split(",") if t]
                rows.append(r)
    rows.sort(key=lambda r: r["path"])
    return rows


def safe_relpath(path):
    """`path` as a relative POSIX path without `..`, absolute or empty parts; `ValueError` otherwise."""
    parts = path.replace("\\", "/").split("/")
    if not path or path.startswith("/") or any(p in ("", ".", "..") for p in parts) or ":" in parts[0]:
        raise ValueError(f"unsafe path {path!r}")
    if any(ord(c) < 32 for c in path):
        raise ValueError(f"control character in {path!r}")
    return "/".join(parts)


def check_complete(rows, presets_dir):
    """Every preset must have exactly one row: a run that died early leaves a valid but shorter report."""
    root = Path(presets_dir)
    found = sorted(
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.suffix.lower() in PRESET_SUFFIXES and p.is_file()
    )
    reported = sorted(r["path"] for r in rows)
    if reported != found:
        missing, extra = Counter(found) - Counter(reported), Counter(reported) - Counter(found)
        raise SystemExit(
            f"the reports do not match {presets_dir}: {missing.total()} presets missing, {extra.total()} rows extra; "
            f"first: {sorted((missing + extra).elements())[:3]}"
        )


def rejection(r, limits):
    """Why `r` stays out of the bundle, or `None`."""
    if r["status"] != "ok":
        return r["status"]
    if r["path"].split("/")[0] in limits.excluded:
        return "excluded category"
    if r["fallbacks"]:
        return "shader fallback"
    if r["missing"]:
        return "missing textures"
    if max(r["init_loops"], r["frame_loops"]) > limits.loop_budget:
        return "loop budget"
    if r["memory"] > limits.memory_budget:
        return "memory budget"
    if r["frame_ms_mean"] > limits.frame_ms:
        return "CPU cost"
    if r["gpu_ms_mean"] > limits.gpu_ms:
        return "GPU cost"
    return None


def select(rows, limits):
    kept, dropped = [], {}
    for r in rows:
        why = rejection(r, limits)
        if why is None:
            kept.append(r)
        else:
            key = why.split(":")[0]
            dropped[key] = dropped.get(key, 0) + 1
    return kept, dropped


def texture_files(textures_dir):
    """Lower-case texture base name (no extension) -> file, the way the engine looks them up."""
    out = {}
    for p in sorted(Path(textures_dir).rglob("*")):
        if p.is_file():
            out.setdefault(p.stem.lower(), p)
    return out


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_zip(entries):
    """Deterministic zip of `(name, bytes)` pairs."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in sorted(entries):
            info = zipfile.ZipInfo(name, FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, data, compresslevel=9)
    return buf.getvalue()


NOTICE = """# Lactea preset bundle {version}

MilkDrop presets from the "Cream of the Crop" collection curated by ISOSCELES ({cream}) and textures from the
projectM MilkDrop texture pack ({textures}), as distributed by the projectM project. Most MilkDrop presets were
released without a licence; the projectM project treats them as being in the public domain and removes presets
on request of their authors. The selection keeps the presets that the Lactea engine renders within the limits in
`manifest.json`.
"""


def build(args):
    limits = Limits(args.loop_budget, args.memory_budget, args.max_frame_ms, args.max_gpu_ms, args.exclude)
    rows = read_reports(args.reports)
    check_complete(rows, args.presets)
    kept, dropped = select(rows, limits)
    if not kept:
        raise SystemExit("no preset passed the limits")
    sources = json.loads(Path(args.sources).read_text(encoding="utf-8"))
    tex = texture_files(args.textures)
    entries, presets, textures, used = [], [], [], set()
    for r in kept:
        rel = safe_relpath(r["path"])
        data = (Path(args.presets) / rel).read_bytes()
        name = f"presets/{rel}"
        entries.append((name, data))
        category = rel.split("/")[0] if "/" in rel else ""
        presets.append({"path": name, "category": category, "sha256": sha256(data), "bytes": len(data)})
        used.update(t.lower() for t in r["textures"])
    for t in sorted(used):
        p = tex.get(t)
        if p is None:
            raise SystemExit(f"texture {t!r} used by a bundled preset is not in {args.textures}")
        data = p.read_bytes()
        name = f"textures/{safe_relpath(p.name)}"
        entries.append((name, data))
        textures.append({"path": name, "sha256": sha256(data), "bytes": len(data)})
    notice = NOTICE.format(
        version=args.version,
        cream=sources["presets"]["repository"] + "@" + sources["presets"]["commit"][:12],
        textures=sources["textures"]["repository"] + "@" + sources["textures"]["commit"][:12],
    ).encode()
    entries.append(("NOTICE.md", notice))
    manifest = {
        "schema": SCHEMA,
        "version": args.version,
        "sources": sources,
        "limits": limits.as_dict(),
        "presets": presets,
        "textures": textures,
        "notice": {"path": "NOTICE.md", "sha256": sha256(notice), "bytes": len(notice)},
    }
    entries.append(("manifest.json", (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode()))
    archive = write_zip(entries)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    zip_name = f"lactea-presets-{args.version}.zip"
    (out / zip_name).write_bytes(archive)
    index = {
        "schema": SCHEMA,
        "version": args.version,
        "archive": zip_name,
        "url": f"{args.release_url.rstrip('/')}/{zip_name}",
        "sha256": sha256(archive),
        "bytes": len(archive),
        "expanded_bytes": sum(len(d) for _, d in entries),
        "presets": len(presets),
        "textures": len(textures),
    }
    (out / INDEX_NAME).write_text(json.dumps(index, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    sums = "".join(
        f"{sha256((out / n).read_bytes())}  {n}\n" for n in sorted([zip_name, INDEX_NAME])
    )
    (out / "SHA256SUMS").write_text(sums, encoding="utf-8")
    summary = f"{len(presets)} presets, {len(textures)} textures, {len(archive) / 1048576:.1f} MiB; dropped {dropped}"
    (out / "NOTES.md").write_text(
        f"Preset bundle {args.version}: {summary}.\n\nLimits: `{json.dumps(limits.as_dict())}`\n", encoding="utf-8"
    )
    print(summary)


def starter(args):
    limits = Limits(args.loop_budget, args.memory_budget, args.max_frame_ms, args.max_gpu_ms, args.exclude)
    kept, _ = select(read_reports(args.reports), limits)
    pool = [r for r in kept if not r["textures"]]
    by_cat = {}
    for r in sorted(pool, key=lambda r: (r["frame_ms_mean"] + r["gpu_ms_mean"], r["path"])):
        cat = r["path"].split("/")[0] if "/" in r["path"] else ""
        by_cat.setdefault(cat, []).append(r)
    chosen, cats = [], sorted(by_cat)
    while len(chosen) < args.count and any(by_cat.values()):
        for c in cats:
            if by_cat[c] and len(chosen) < args.count:
                chosen.append(by_cat[c].pop(0)["path"])
    for p in sorted(chosen):
        print(p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "starter"):
        p = sub.add_parser(name)
        p.add_argument("reports", nargs="+", help="lactea-preset-check TSV reports")
        p.add_argument("--loop-budget", type=int, default=1 << 20)
        p.add_argument("--memory-budget", type=int, default=32 << 20)
        p.add_argument("--max-frame-ms", type=float, default=8.0, help="mean CPU ms per frame")
        p.add_argument("--max-gpu-ms", type=float, default=40.0, help="mean device ms per frame")
        p.add_argument("--exclude", action="append", default=list(EXCLUDED_CATEGORIES),
                       help="top-level category left out (repeatable)")
    b = sub.choices["build"]
    b.add_argument("--presets", required=True)
    b.add_argument("--textures", required=True)
    b.add_argument("--sources", required=True, help="JSON with the pinned upstream repositories")
    b.add_argument("--version", type=int, required=True)
    b.add_argument("--release-url", required=True, help="download URL of the release the archive is attached to")
    b.add_argument("--out", required=True)
    sub.choices["starter"].add_argument("--count", type=int, default=24)
    args = ap.parse_args(argv)
    {"build": build, "starter": starter}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
