# Untrusted presets: limits and budgets

A preset is code: expressions evaluated every frame on the CPU and HLSL shaders compiled for the GPU. The library
crates that parse and run it are safe Rust, so a hostile preset cannot corrupt memory; what it can still try is to
exhaust a resource: the stack, the CPU, memory or the GPU. Each has a limit, and a preset that reaches one fails to
load or runs degraded.

| Resource | Limit | Default | Where |
|---|---|---|---|
| Stack (shader translation) | nesting of parentheses, calls, blocks, macros, `#if` | 128 levels | `lactea-hlsl`, see `hlsl.md` |
| Stack (shader translation) | functions and global initializers pulling in one another | about 25 deep | `lactea-hlsl`, see `hlsl.md` |
| Memory (shader translation) | macro expansion, name length, array size, varying-fold text | fixed | `lactea-hlsl`, see `hlsl.md` |
| Stack (expressions) | expression tree depth | 64 levels, 256 under MilkDrop 3 | `lactea_eel::Context::set_max_depth` |
| CPU (expressions) | `loop()` / `while()` iterations per frame, shared by a preset's code; `memcpy` / `memset` count one per 64 cells | 4,194,304 | `EngineConfig::loop_budget` |
| Memory (expressions) | `megabuf` / `gmegabuf` bytes per preset | 64 MiB | `EngineConfig::memory_budget` |
| Memory (custom shapes) | polygon sides per frame, all shapes and instances together; the rest is not drawn | 524,288 | `lactea_render::geom::MAX_SHAPE_SIDES_PER_FRAME` |
| GPU (shaders) | loop iterations per shader invocation, shared by its loops | 65,536 | `EngineConfig::shader_loop_budget` |
| CPU (images) | scans of one JPEG | 100 | `lactea-jpeg` |
| Memory (images) | bytes one decode may allocate | JPEG 2 GiB, GIF 256 MiB; `lactea-host` 512 MiB (GIF 256 MiB) | `lactea_jpeg::decode_rgba_with_limit`, `lactea::decode_gif_with_limit`, `DirTextures::with_decode_limit` |

## How each limit was sized

The numbers come from projectM's Cream of the Crop collection:

- **Expression depth.** The deepest block needs 24 levels in projectM's dialect and 122 in ns-eel2 (MilkDrop 3). At the
  default a program compiles and runs on a 256 KiB thread stack, or 1 MiB for ns-eel2, an unoptimised build included. A
  stack overflow aborts the process and cannot be caught, which is why the limit exists.
- **Loops.** MilkDrop caps one loop at 1,048,576 iterations but lets loops nest; two nested ones run 2^40. The busiest
  preset runs 14,396 iterations in one frame. A loop that finds the budget spent ends as if its count were reached, so
  the result stays deterministic; `Engine::expression_usage` reports the use, and a preset that hits a budget is logged
  once.
- **Expression memory.** Each of a preset's expression contexts may hold 64 MiB of `megabuf`; the hungriest preset holds
  8.5 MiB. Writes past the budget are dropped and read 0, as out-of-range indices do.
- **Shader loops.** Direct3D 9 guarantees a `ps_3_0` shader 65,535 executed instructions, so no shader that ran in
  MilkDrop 2 needs more loop iterations. A shader whose loops are not provably below the limit counts them down in a
  per-invocation variable and breaks at 0. wgpu's own loop bounding only removes undefined behaviour (a 64-bit
  counter), and its GLES backend has none; a GPU hang ends in a lost device or a driver reset.

`None` turns a budget off. A host on weaker hardware lowers them.

## What the limits do not cover

- The GPU driver still compiles the WGSL that naga validated and lowered; a driver bug triggered by valid shader code is
  outside the engine's reach.
- Rendering cost within the limits: a preset that is merely slow is a curation question. `lactea-preset-check` measures
  the load time, CPU and device time per frame, loop iterations and expression memory of every preset of a collection,
  and `scripts/preset_bundle.py` keeps only the ones within a host's limits.

## Preset bundles

`.github/workflows/presets.yml` builds a bundle for a tag `presets-v<N>`: the upstream collections at the commits in
`presets/sources.json`, every preset rendered on software Vulkan, the ones within the limits packed into
`lactea-presets-<N>.zip` with a manifest of SHA-256 sums, an index `lactea-presets.json` (version, URL, SHA-256 and size
of the archive) and build provenance (`gh attestation verify`). Building and rendering run with a read-only token; only a
second job, which runs nothing from the repository or the presets, may create the release. That keeps a write token away
from the build; it does not vouch for the bundle, which is what the build job made.
