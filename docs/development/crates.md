# Crates

| crate | role | crates.io |
|---|---|---|
| [`lactea`](../../crates/lactea) | engine: preset + expressions + audio + shaders driving the renderer | yes |
| [`lactea-render`](../../crates/lactea-render) | wgpu port of the MilkDrop 2 frame pipeline; renders into a host texture | yes |
| [`lactea-preset`](../../crates/lactea-preset) | `.milk` parser with MilkDrop 2 quirks | yes |
| [`lactea-eel`](../../crates/lactea-eel) | ns-eel2 / projectm-eval compatible expression language | yes |
| [`lactea-hlsl`](../../crates/lactea-hlsl) | MilkDrop HLSL to WGSL translator | yes |
| [`lactea-audio`](../../crates/lactea-audio) | bass/mid/treb, waveform and spectrum analysis | yes |
| [`lactea-jpeg`](../../crates/lactea-jpeg) | JPEG decoder byte-identical to `stb_image` | yes |
| [`lactea-abi`](../../crates/lactea-abi) | shared contract: shader constants, bindings, dump layout | yes |
| `lactea-host` | native host helpers: texture directories, image/media/WAV decode, GPU init, preset scan | yes |
| `lactea-testutil` | GPU helpers for tests | no |
| `lactea-preset-check` | Renders a preset collection and reports what each preset needs | no |
| `lactea-compare` | dump reader/writer, PSNR/SSIM/variable diffs, `fdcompare` CLI | no (repo tooling) |
| `lactea-capi` | C ABI (cdylib + staticlib, cbindgen header) | no, released as binaries |
| `lactea-app` | standalone app | no, released as binaries |
| `lactea-cli` | `fdrender`: deterministic dumps for fidelity work | no |
| `lactea-eel-oracle` | differential tests against projectm-eval | no |

Architecture and contracts: [`../ARCHITECTURE.md`](../ARCHITECTURE.md).
