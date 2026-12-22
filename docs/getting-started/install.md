# Install

| platform | how |
|---|---|
| Linux x86_64 | tarball from the [releases](https://github.com/M0Rf30/lactea/releases) (`lactea`, `lib/liblactea_capi.{so,a}`, `include/lactea.h`, C examples, `.desktop`, icon) |
| Windows x86_64 | zip from the releases |
| macOS arm64 | from source (no release binaries for now; open an issue if you need them) |
| from source | `cargo install --path crates/lactea-app` |
| Rust library | `cargo add lactea` |
| Kodi 21 (Omega) | [`visualization.lactea`](https://github.com/M0Rf30/visualization.lactea) addon |

## Build prerequisites

On Linux: Rust ≥ 1.88, `libasound2-dev` (cpal) and, for the default PipeWire
capture, `libpipewire-0.3-dev` + `clang` (CI and the release workflow also install `libspa-0.2-dev`). Without
PipeWire audio capture goes through cpal: on Windows and macOS (14.6+) it records what the default output device
plays (loopback), on Linux the default input device:

```sh
cargo build --release -p lactea-app --no-default-features --features engine
```

Any Vulkan (Linux/Windows), Metal (macOS) or DX12 (Windows) driver works; lavapipe renders in
software. The OpenGL/GLES backend is opt-in: `--features gles` on `lactea-app` / `lactea-capi`.

Next: [run the standalone app](../usage/standalone.md).
