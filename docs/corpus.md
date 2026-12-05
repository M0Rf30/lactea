# Whole-corpus runs

How to run Lactea against every preset of the projectM distribution (`$LACTEA_CORPUS`, default
`/usr/share/projectM/presets`, 4194 presets) and read the result. Method, gate and current numbers:
[`fidelity.md`](fidelity.md). The full corpus needs about 25 GB of disk under `out/` (references
22 GB, reports 5 GB) and roughly 35 min of reference rendering plus 35 min of Lactea runs on 8-10 jobs.

## Reproduce

```sh
CORPUS=${LACTEA_CORPUS:-/usr/share/projectM/presets}

# 1. reference dumps (320x180, 30 frames, final+main+warped + vars)
python3 - "$CORPUS" <<'E'      # list = every .milk; run_corpus.sh makes stems unique with a path hash
import glob, sys
open('out/corpus-all.list', 'w').write('\n'.join(sorted(glob.glob(sys.argv[1] + '/**/*.milk', recursive=True))) + '\n')
E
oracle/run_corpus.sh corpus-all out/corpus-all.list -j 8 -n 30 -t 120 --resume --share-textures -- \
    --size 320x180 --stages final,main,warped --vars --textures --texture-dir oracle/build/texpack/textures

# 2. fdrender free + teacher (step) for every preset, fdcompare per chunk of 300
scripts/corpus_run.py corpus-all --jobs 10       # FD_TARGET selects the cargo target dir; --no-build skips cargo

# 3. clustering + index.html + buckets.md + combined corpus.json
scripts/corpus_report.py corpus-all --md

```

Regression check against an earlier run: keep its `step/corpus.json` and `free/corpus.json` and pass them as
baselines. `fdcompare corpus --baseline` exits 1 on any pass→fail or a stage minimum that drops by more than
0.5 dB PSNR / 0.005 SSIM.

```sh
cp out/report/corpus-all/step/corpus.json out/baseline/corpus-all/step.corpus.json
cp out/report/corpus-all/free/corpus.json out/baseline/corpus-all/free.corpus.json
scripts/corpus_run.py corpus-all --fresh --baseline step=out/baseline/corpus-all/step.corpus.json \
                                                    free=out/baseline/corpus-all/free.corpus.json
```

Outputs (all under `out/`, gitignored):

- `report/corpus-all/index.html`: ranked buckets with worst-frame triptychs, links to the per-mode reports;
- `report/corpus-all/{step,free}/index.html`: every preset, thumbnails, per-stage metrics;
- `report/corpus-all/corpus.json`: combined (features, reference/render status, per-stage metrics and bucket of every preset);
- `report/corpus-all/{step,free,frame0}/corpus.json`: `fdcompare` format, usable as regression baselines;
- `report/corpus-all/render/<mode>/<stem>.json`: exit code, time, stderr tail, shader fallbacks and repro command of every `fdrender` run;
- `report/corpus-all/buckets.md`, `report/robust/<tag>.json`.

Cost: reference 1.4 s/preset median, `fdrender` 0.36 s (free) / 1.0 s (step), worst case 15.8 s; a reference dump is 5.3 MB
per preset (the six noise textures are hard-linked into `out/ref/corpus-all/_textures` by `--share-textures`).
`scripts/corpus_run.py` deletes candidate dumps after each chunk; `--keep-cand` keeps them (about 4 GB per mode).

## Method

- Parameters: `synth128.wav`, 320x180, mesh 48x36, 60 fps, 30 frames, seed 1, stages `final,main,warped`. Smaller frames
  and shorter runs than `starter`: a failure that needs 100 frames to show is invisible here.
- **step** = `fdrender --teacher` (frame n rendered from the reference's `main[n-1]` with forced per-frame variables and noise),
  **free** = `--inject-noise`. Gate per frame and stage: PSNR ≥ 40 dB and SSIM ≥ 0.98, frames 1.. (`--frames 1..`);
  frame 0 is compared separately (`report/corpus-all/frame0`).
- "comparable" = the reference exits 0 (4169 presets). The 22 presets projectM fails to load have no reference; the 3
  whose shaders projectM cannot parse (it renders its default shader) are excluded, Lactea translates them.
- Buckets (`scripts/corpus_report.py`): first failing stage in step mode (warped → main → final) × first matching preset
  feature (priority list in the script; features from `oracle/classify_presets.py`) × severity (median PSNR of that stage
  ≥ / < 30 dB). Buckets are per preset, not per pixel: a preset with textured shapes and per-pixel code is counted under
  `main: custom shapes` even if the shapes are not the culprit; the per-feature failure rate is the unbiased view.

## corpus-s400: the cheap regression loop

A seeded random sample of 400 of the 4194 presets (`scripts/corpus_sample.py --n 400 --seed 1` →
`oracle/corpus_s400_set.txt`) at the corpus-all settings: about 90 s of `fdrender` per engine, 70 s of reference
rendering, 1.9 GB of references. 399 of the 400 are comparable.

```sh
oracle/run_corpus.sh corpus-s400 oracle/corpus_s400_set.txt -j 6 -n 30 -t 120 --resume --share-textures -- \
    --size 320x180 --stages final,main,warped --vars --textures --texture-dir oracle/build/texpack/textures
FD_TARGET=target-engine scripts/corpus_run.py corpus-s400 --jobs 10 --no-build --fresh
scripts/corpus_report.py corpus-s400 --md                    # buckets.md / index.html
scripts/fdregress.py out/report/corpus-s400-before out/report/corpus-s400          # per-stage PSNR regressions > 0.5 dB
```

30 frames hide slow drift: a free run needs time to trip the gate. The same 400 presets at 120 frames (`s400-f120`,
9 GB of references) also give the 30-frame numbers: `scripts/corpus_run.py --keep-cand` keeps the candidate dumps and
`fdcompare corpus ... --frames 1..30` gates the first 30 frames of them.

```sh
oracle/run_corpus.sh s400-f120 oracle/corpus_s400_set.txt -j 6 -n 120 -t 300 --resume --share-textures -- \
    --size 320x180 --stages final,main,warped --vars --textures --texture-dir oracle/build/texpack/textures
FD_TARGET=target-engine scripts/corpus_run.py s400-f120 --jobs 6 --no-build --fresh
```

## Robustness

A panic, signal, hang, wgpu validation error (exit 4) or any `fdrender` exit code other than 0 (ok), 3 (shader fallback)
or 2 (preset load error) is a bug. `corpus_run.py` records the exit code of every run (`render/<mode>/<stem>.json`).
Tiny and odd sizes (1x1, 2x2, 3x200, 200x3, 1x64, 33x17, 257x145) and 1280x720 render without errors; an odd `--mesh`
cell count is a usage error in the CLI and `RenderError::Invalid` in `lactea-render`.
Exit code 2 is expected for the 22 presets projectM also rejects with eel syntax errors.

## Shader translation fallbacks

`fdrender.json` `shader_fallbacks` lists presets whose shader fell back to the default one. No corpus preset does:
`m0rf30/M0Rf30 - Nebula Forge.milk` (before projectm-presets `bd781e0`) uses `sampler_pw_noise_lq` without declaring it, which projectM accepts, and
`lactea-hlsl` declares such names implicitly (`wrap.rs::implicit_declarations`). No wgpu/naga validation error occurs on any
translated shader of the corpus (716 comp and 695 warp shader presets). Under `Compat::MilkDrop2` / `MilkDrop3` a shader
that redeclares an `include.fx` sampler (`sampler sampler_noise_lq;`) does fall back, as in D3DX (`reject_include_sampler_redeclaration`); projectM accepts it.

## Tools

- `oracle/run_corpus.sh`: `-t TIMEOUT`, `--share-textures` (hard-links the byte-identical noise textures, `cmp`-checked),
  exit-code summary instead of a 4000-row table.
- `scripts/corpus_run.py`, `scripts/corpus_report.py`, `scripts/corpus_sample.py` (above).
- CI does not run any of this (it needs the reference build and a GPU); see `.github/workflows/ci.yml` for what it does run.
