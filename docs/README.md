# Lactea documentation

| Section | Contents |
|---|---|
| [Overview](overview/features.md) | What Lactea ships as, and the full feature list |
| [Install](getting-started/install.md) | Packages, building from source, Linux prerequisites, GPU backends |
| [Standalone app](usage/standalone.md) | Running `lactea`: quick start, keys, compatibility mode |
| [Standalone app reference](app.md) | All command-line options, keys, build features |
| [Embedding in Rust](integration/rust.md) | Using the `lactea` crate with your own wgpu device |
| [WebAssembly](integration/webassembly.md) | The browser demo, wasm target notes, building `examples/web` |
| [C / C++ API](integration/c-api.md) | `lactea-capi`: engine calls, preset changes, Vulkan interop |
| [C API parity](parity.md) | Mapping of `lactea_*` calls to `projectm_*` |
| [Architecture](ARCHITECTURE.md) | Crates, contracts, determinism rules |
| [Engine](engine.md) | Engine internals |
| [Render](render.md) | Renderer pipeline |
| [Presets](preset.md) | `.milk` parsing |
| [Expressions](eel.md) | ns-eel2 expression language |
| [Shaders](hlsl.md) | HLSL-to-WGSL translation |
| [Security](security.md) | Limits and budgets for untrusted presets |
| [Audio](audio.md) | Audio analysis |
| [MilkDrop 3](md3.md) | MilkDrop 3 support and gaps |
| [Divergences](divergences.md) | projectM vs MilkDrop 2 differences and which one is followed |
| [Fidelity](fidelity.md) | Measured fidelity against projectM: method and results |
| [Corpus](corpus.md) | Reproducing a whole-corpus run |
| [Crates](development/crates.md) | Every workspace crate and whether it is on crates.io |
| [Releases](development/releases.md) | release-plz, tags, binary archives |
