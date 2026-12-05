<p align="center"><img src="docs/assets/banner.jpg" alt="Lactea" width="100%"></p>

<h1 align="center">Lactea</h1>

<p align="center">
  <b>A pure-Rust MilkDrop 2/3 and projectM-compatible music visualizer.</b><br>
  Built on wgpu: a standalone app, a Rust crate, WebAssembly and a C/C++ library.
</p>

<p align="center">
  <a href="https://github.com/M0Rf30/lactea/actions/workflows/ci.yml"><img src="https://github.com/M0Rf30/lactea/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://crates.io/crates/lactea"><img src="https://img.shields.io/crates/v/lactea.svg" alt="crates.io"></a>
  <a href="https://docs.rs/lactea"><img src="https://img.shields.io/docsrs/lactea" alt="docs.rs"></a>
  <a href="https://github.com/M0Rf30/lactea/releases"><img src="https://img.shields.io/github/v/release/M0Rf30/lactea" alt="release"></a>
  <img src="https://img.shields.io/badge/rust-1.88%2B-orange.svg" alt="MSRV 1.88">
  <a href="#contributing-security-license"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg" alt="MIT OR Apache-2.0"></a>
  <a href="https://ko-fi.com/W7W61U8IUL"><img src="https://img.shields.io/badge/Ko--fi-Support%20Me-ff5e5b?logo=ko-fi&logoColor=white" alt="Ko-fi"></a>
</p>

<p align="center">
  <a href="https://m0rf30.github.io/lactea/"><b>Live demo</b></a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#features">Features</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="docs/fidelity.md">Fidelity</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a> ·
  <a href="#contributing-security-license">Contributing</a>
</p>

Lactea renders MilkDrop 2, MilkDrop 3 and projectM presets on wgpu (Vulkan, Metal, DX12, GL, WebGPU). It ships as a
library (`lactea`) that renders into any wgpu texture you provide, a C library (`lactea-capi`) for non-Rust hosts,
a standalone app (`lactea-app`, binary `lactea`), a [Kodi addon](https://github.com/M0Rf30/visualization.lactea)
and a [web demo](https://m0rf30.github.io/lactea/) (WebGPU required). The library opens no windows or audio devices
and never touches the filesystem, so it also builds for the web.

## Features

- Reads the whole `.milk` format with MilkDrop 2, MilkDrop 3 or projectM semantics ([details](docs/overview/features.md)).
- MilkDrop 3 (3.37): `.milk2` double presets, 30 blend patterns, sprites, `get_fft` / mouse shader inputs ([`md3.md`](docs/md3.md)).
- Native expression engine, HLSL-to-WGSL translator and JPEG decoder: no C dependencies in the library crates.
- Soft and hard preset transitions, playlist/shuffle/history logic, projectM-style runtime parameters.
- Deterministic by construction: same preset, audio and seed give the same pixels.
- Rendering matches projectM within PSNR ≥ 40 dB / SSIM ≥ 0.98 on 99.8 % / 99.5 % of 4169 comparable presets ([`fidelity.md`](docs/fidelity.md)).
- Standalone app with PipeWire "what you hear" capture, file playback and preset browsing ([`usage/standalone.md`](docs/usage/standalone.md)).
- Embeddable from [Rust](docs/integration/rust.md), [WebAssembly](docs/integration/webassembly.md) and [C/C++](docs/integration/c-api.md), including rendering into a host `VkImage`.

## Quickstart

```sh
cargo install --path crates/lactea-app             # or a release archive, see Install
lactea --dir /usr/share/projectM/presets
lactea --audio-file song.flac --preset foo.milk
```

Keys: N/→/Space next, P/← previous, R random, L lock, F/F11 fullscreen, D dump the pipeline stages as PNG, F8 MD3
auto hard cut mode, Esc/Q quit. Linux needs Rust ≥ 1.88, `libasound2-dev` and, for the default PipeWire capture,
`libpipewire-0.3-dev` + `clang`.

As a library: `cargo add lactea`.

More: [Install](docs/getting-started/install.md) · [Standalone app](docs/usage/standalone.md) ·
[all options](docs/app.md) · [Rust](docs/integration/rust.md) · [WebAssembly](docs/integration/webassembly.md) ·
[C/C++](docs/integration/c-api.md).

## Documentation

Index of all pages: [`docs/README.md`](docs/README.md).

| Section | Contents |
|---|---|
| [Overview](docs/overview/features.md) | What Lactea ships as; the full feature list |
| [Install](docs/getting-started/install.md) | Release archives, building from source, Linux prerequisites, GPU backends |
| [Standalone app](docs/usage/standalone.md), [reference](docs/app.md) | Running `lactea`, keys, compatibility mode, all options |
| [Embedding](docs/integration/rust.md) | Rust, [WebAssembly](docs/integration/webassembly.md), [C/C++ `lactea-capi`](docs/integration/c-api.md), [C API parity](docs/parity.md) |
| [Architecture](docs/ARCHITECTURE.md) | Crates, contracts, determinism; [engine](docs/engine.md), [render](docs/render.md), [presets](docs/preset.md), [expressions](docs/eel.md), [shaders](docs/hlsl.md), [audio](docs/audio.md) |
| [MilkDrop 3](docs/md3.md), [divergences](docs/divergences.md) | MilkDrop 3 support; projectM vs MilkDrop 2 differences |
| [Fidelity](docs/fidelity.md), [corpus](docs/corpus.md) | Measured results against projectM and how to reproduce them |
| [Crates](docs/development/crates.md) | Every workspace crate and its crates.io status |
| [Releases](docs/development/releases.md) | release-plz, tags, binary archives |

## Contributing, security, license

- Contributing: [`CONTRIBUTING.md`](CONTRIBUTING.md); working on the code base: [`AGENTS.md`](AGENTS.md).
- Changes per release: [`CHANGELOG.md`](CHANGELOG.md).
- Support the project on [Ko-fi](https://ko-fi.com/W7W61U8IUL).
- License: dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. MilkDrop 2
  (BSD-3-Clause, Nullsoft) parts and other attributions: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
