# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.9] - 2026-12-25

### Added

- **eel:** Loop and memory budgets shared by a memory's contexts
- **hlsl:** Bound the loops of preset shaders
- **engine:** Prepare pipelines ahead of time, on any thread
- **engine:** Budgets for preset expressions, on by default
- **decode:** Configurable allocation bounds for JPEG, GIF and host images

### Changed

- **render:** Reuse uniform and vertex buffers and bind groups across frames
- **eel:** Run per-vertex code many vertices at a time

### Fixed

- **render:** Warp shaders on GLES devices without independent blend
- **render:** No panic when a frame is uploaded after the device was lost
- **eel:** Raise the ns-eel2 nesting limit so real presets compile
- Keep hostile presets within the documented limits ([#84](https://github.com/M0Rf30/lactea/pull/84))
- **engine:** Keep the audio levels across automatic mode switches
- Robustness of rendering, audio, presets and hosts ([#86](https://github.com/M0Rf30/lactea/pull/86))
- Remaining review findings in tools, playlist, C API and app ([#87](https://github.com/M0Rf30/lactea/pull/87))


## [0.3.8] - 2026-12-22

### Added

- Run MilkDrop 3 encrypted shaders from the user's shader cache ([#78](https://github.com/M0Rf30/lactea/pull/78))


## [0.3.7] - 2026-12-18

### Added

- **hlsl:** Make d3d9_float_rules match Windows D3DX9 output ([#76](https://github.com/M0Rf30/lactea/pull/76))

### Fixed

- **hlsl:** Sincos aliasing, reversed clamp bounds, loop counter scope and indexed input writes ([#75](https://github.com/M0Rf30/lactea/pull/75))
- Bound hostile preset input and repair --deterministic and pack install ([#71](https://github.com/M0Rf30/lactea/pull/71))
- Harden shader translation, BeatDrop audio input, sRGB sprites and preset parsing ([#73](https://github.com/M0Rf30/lactea/pull/73))
- Harden engine, C API and tooling against invalid input; repair sRGB sprites and CI checks ([#74](https://github.com/M0Rf30/lactea/pull/74))


## [0.3.6] - 2026-12-14

### Changed

- **render:** Rasterise emulated 1-px lines on the GPU ([#60](https://github.com/M0Rf30/lactea/pull/60))


## [0.3.5] - 2026-12-11

### Added

- **host:** More preset packs in the catalog ([#58](https://github.com/M0Rf30/lactea/pull/58))


## [0.3.4] - 2026-12-11

### Added

- **host:** Downloadable preset packs ([#56](https://github.com/M0Rf30/lactea/pull/56))


## [0.3.3] - 2026-12-06

### Fixed

- **host:** Vulkan interop tolerates missing presentation and import extensions ([#54](https://github.com/M0Rf30/lactea/pull/54))


## [0.3.2] - 2026-12-06

### Added

- **host:** Vulkan and Metal interop, non-blocking frame read-back ([#52](https://github.com/M0Rf30/lactea/pull/52))


## [0.3.1] - 2026-12-05

### Fixed

- **hlsl:** Reject include.fx sampler redeclarations under MilkDrop 2/3 ([#50](https://github.com/M0Rf30/lactea/pull/50))


### Fixed

- **hlsl:** under MilkDrop 2 / 3 a shader that redeclares an `include.fx` sampler (`sampler sampler_noise_lq;`, `sampler sampler_fc_main;`) fails to compile and falls back to the default shader, like D3DX; projectM still accepts it. New `CompatRules::reject_include_sampler_redeclaration` / `lactea_hlsl::Options::reject_include_sampler_redeclaration`.

## [0.3.0] - 2026-12-05

0.2.4 re-released as a breaking version; 0.2.4 is yanked. Same code as 0.2.4.

### Changed

- **BREAKING:** wgpu 30 -> 31 ([#42](https://github.com/M0Rf30/lactea/pull/42)). `Engine::new`, `Engine::render` and the
  rest of the API take wgpu types, so a host must use wgpu 31 too. 0.2.4 shipped this as a patch release and broke
  hosts that pass their own wgpu 30 device (eframe 0.38, for example); stay on 0.2.3 until your host moves to wgpu 31.

## [0.2.4] - 2026-12-05 [YANKED]

### Fixed

- **render:** Re-pin the projectM oracle to 9e26f5b5 and drop the blur half-pixel bias ([#46](https://github.com/M0Rf30/lactea/pull/46))
- Harden against hostile input, MD2/projectM conformity, opt-in output options ([#44](https://github.com/M0Rf30/lactea/pull/44))


## [0.2.3] - 2026-11-30

### Added

- **web:** the web sample ships the M0Rf30 presets

### Fixed

- **hlsl:** MilkDrop 2/3 shaders follow D3D9 multiply rules (`0 * x = 0`, `0 / 0 = 0`), so presets that divide by an unset `q` render instead of going black ([#35](https://github.com/M0Rf30/lactea/pull/35), [#30](https://github.com/M0Rf30/lactea/issues/30)); new `CompatRules::d3d9_float_rules` / `lactea_hlsl::Options::d3d9_float_rules`, off for projectM

## [0.2.2] - 2026-10-13

### Added

- **web:** browser showcase on GitHub Pages ([#20](https://github.com/M0Rf30/lactea/pull/20)): playlist, drag-and-drop presets and textures, file / microphone / synthetic audio

### Fixed

- **web:** the wasm32 build no longer hangs on the motion-vector UV readback under WebGPU; it uses the CPU warp UVs

## [0.2.1] - 2026-10-13

### Fixed

- **md2:** BeatDrop shader inputs ported from source: BeatDrop's `include.fx` prelude, separate `sampler_fft` (1024x2) and `sampler_wave` (480x2) textures, host vars and FFT coefficients blended over soft cuts
- **hlsl:** the remaining `include.fx` aliases (`aspect_sd`, `SAMPLER*D`, `texture*D`, `trunc`, `tex1d`, `texcube`)
- **capi:** no dead-code warning for `VulkanState::format` on Apple targets

## [0.2.0] - 2026-10-13

### Breaking

- **lactea:** `Engine::new` returns `Result<Engine, EngineError>` (it sanitises the config: mesh clamp, size and fps of at least 1); `Engine::resize` returns `Result<(), EngineError>` and `Engine::set_mesh_size` `Result<[u32; 2], EngineError>`, both keep the old size on failure
- **lactea-render:** `Renderer::new`, `resize` and `set_mesh_size` return `RenderError::Invalid` for a size beyond the device's `max_texture_dimension_2d` or a mesh beyond 300 cells
- **lactea-render:** `noise::generate` and `gen_noise_vol` take `&CompatRules`; `CompatRules` gains `max_rand_slot`, `rand_filter_raw_name`, `noisevol_row_stride`, `shader_time_wrap`, `md2_shader_inputs`, `md2_input_vars` (the struct is `#[non_exhaustive]`)
- **lactea-capi:** `LacteaCompat` is an `int32_t` with `LACTEA_COMPAT_{PROJECTM,MILKDROP2,MILKDROP3,AUTO}` constants instead of an enum; an unknown value makes `lactea_create` return NULL; `lactea_set_fps(0)` and a non-finite `preset_duration` are `InvalidArgument`
- **lactea-preset:** `ParseError` gains `TooLarge`, `BinaryData` and `NoKeys`; `Flavor::ProjectM` now rejects presets over 1 MiB, with a NUL byte, or without a key line, like projectM (the MilkDrop 2 flavour is unchanged)
- **lactea-jpeg:** the `image` fallback for JPEGs stb rejects is gone (the `jpeg` feature of the C API and the CLI is removed); such files now fail to decode, as in projectM
- **lactea-hlsl:** `Options` gains `rand_max_slot` and `rand_strict_name`
- **lactea-render, lactea-app, lactea-capi:** wgpu is built without default features (`std`, `parking_lot`, `wgsl` plus one backend per platform); the OpenGL ES / WebGL backend is the opt-in `gles` feature of `lactea-render`, `lactea-app` and `lactea-capi`
- **lactea-abi:** `serde` is an optional feature (enabled by `lactea-cli` and `lactea-compare`)
- **web example:** `resize()` returns `Result<(), JsValue>`

### Added

- **sprites:** projectM user sprites: `Engine::{sprite_create, sprite_destroy, sprite_destroy_all, sprite_count, sprite_ids, set_max_sprites, max_sprites, sprite_var, set_sprite_var}`, `lactea_preset::parse_user_sprite` and the C API `lactea_sprite_*`; during a soft cut they are drawn after the blend onto the output and `burn` goes into both presets
- **playlist:** `lactea_playlist_*`, a C API for every `projectm_playlist_*` call (a connected playlist loads files and answers the engine's switch requests); `lactea_host::PlaylistFs::{add_path, insert_path}` and `scan_presets`, `.prjm` accepted wherever presets are scanned
- **api:** `Engine::burn_texture` / `lactea_burn_texture_rgba`, `Engine::reload_textures` / `lactea_reset_textures`, `lactea::VCS_VERSION` / `lactea_vcs_version`, `lactea_set_log_callback` / `lactea_set_log_level` (a `log` facade bridge), `lactea_set_texture_load_callback`
- **md2:** BeatDrop inputs under `Compat::MilkDrop2`: `mousex mousey mousedown mouseclick`, `ctrllt ctrlrt ctrldn ctrlup` and `year .. totalseconds` expression variables, shader `_c14` / `_c15` / `_c16`, `Engine::{set_date_time, clear_date_time, set_ctrl_keys, monitor}` and their C exports, and BeatDrop's shader FFT (`lactea_audio::BeatDropShaderFft`, `sampler_fft` / `sampler_wave`, `get_fft*`, `get_wave`)
- **engine:** `PresetControl::preset_duration_sampled` and `Engine::set_loaded_preset_duration`: `progress` runs over the sampled display time once a host reports it (the C API and the app do)
- **hlsl:** `wrapped_hlsl(kind, user, md3, projectm)` and `rand_slot`
- **eel:** `Context::try_run`
- **host:** new crate `lactea-host` (directory textures with an optional decode cache, image / media / WAV decode, GPU setup, preset scanning) shared by the C API, the CLI and the app; new unpublished crate `lactea-testutil` (shared GPU test helpers)
- **render:** `readback_rgba8` is public

### Changed

- **render:** projectM-flavour shaders write alpha 1.0 (`MilkdropShader.cpp:468`); the `noisevol_*` textures use projectM's `z * size` slice stride (`noisevol_row_stride`); `_c2.x` is the raw time under MilkDrop 2 (projectM and MilkDrop 3 wrap it modulo 10000, `shader_time_wrap`)
- **engine:** one `randNN` parser for samplers and `texsize_randNN`, slot range 15 (projectM) / 99 (MilkDrop 2); the pool prefix filter reads the raw sampler name in projectM mode (a quality prefix defeats it) and the peeled name in MilkDrop 2
- **engine:** the first rendered frame has `dt = 0`; `set_fps(0)` is ignored; a transition of duration 0 reports progress 1
- **audio:** non-finite PCM samples read as 0 (MD3: ±inf saturates, NaN is 0) and a non-finite volume sensitivity is ignored
- **app:** the preset browser runs on `Playlist` and `PresetControl` (the app's Random can repeat the current preset, as `Playlist`'s pick does; seeded display-time draws differ from before); textures come from `lactea_host::DirTextures` in projectM scan order (directory order, then path) and `.dds` files are indexed; `--duration`, `--transition-duration` and `--duration-rand` must be finite and at most 1e9 s; `ResetRequired` rebuilds the audio decoder from the new default track; symphonia is built with an explicit format list
- **jpeg:** decoding is bounded to 2 GiB, allocations are fallible, and a frame without a scan is an error
- **wav:** a short `fmt` chunk is an error
- **perf:** release builds use fat LTO and strip symbols and wgpu keeps one backend per platform (the `fdrender` release binary shrinks from 87 MB to 7.3 MB); per-frame wave, overlay, motion-vector, border and vertex buffers are reused, blit and blur bind groups are cached, and the MD3 spectrum FFT is cached
- **refactor:** `lactea-render`'s `renderer.rs` is split into `renderer/{mod, pipelines, uv_readback, orchestrate, passes, fixed, burn}.rs`; the MD2 and MD3 blend patterns share `gen_plasma` (`engine/blend_patterns.rs`); wave, shader-snippet and sprite-fragment helpers are shared

### Fixed

- **engine:** `Engine::new` no longer panics on a zero size or a tiny mesh (an MD2 soft cut with mesh `[3, 5]` used to)
- **eel:** parse paths no longer panic; `Context::run` returns 0 for a foreign program and `Context::get` / `set`, `GlobalMemory::reg` / `set_reg` ignore foreign variables and out-of-range registers; `megabuf` / `gmegabuf` blocks are allocated on first write
- **render:** a zero-width `volume_alpha_mod` is a step, not NaN; the MD2 main wave and its raw geometry return nothing for fewer than 576 samples; the MD2 shape border gate is `> 0`; byte-length and read-back arithmetic uses `usize` / `u64`
- **preset:** `SpriteName=` is read after its own key, not after the first `=`
- **capi:** the read-back buffer is released on every error path; the `lactea_set_texture_dir` extension list and the `LacteaConfig::compat` documentation are corrected
- **sprites:** a user sprite over a soft cut is no longer distorted by the transition

## [0.1.2] - 2026-10-12

### Added

- **md3:** MilkDrop 3 (3.37) support behind `Compat::MilkDrop3`: `.milk2` double presets, 30 MD3 blend patterns, preset sprites (11 blend modes, layers, GIF), `get_fft` / mouse / `q33`-`q64` shader inputs, the ns-eel2 expression dialect, wave modes 0-16, 500-side shapes, `.wave` / `.shape` import and export, auto hard-cut modes 1-7 ([#7](https://github.com/M0Rf30/lactea/pull/7))
- **md3:** the `_mxd3qxa.._d` / `_mxd3qsa.._c` audio-envelope / beat-latch shader uniforms (and the `MXD3QX1..16` / `MXD3QS1..12` prelude macros) are computed per frame instead of being undeclared ([#11](https://github.com/M0Rf30/lactea/pull/11))
- **app:** `--compat auto` is the default: MD3 files are detected by content, and a preset falls back to MilkDrop 2 when projectM fails to compile its shaders ([#9](https://github.com/M0Rf30/lactea/pull/9))
- **app:** `--shader-override-warp` / `--shader-override-comp HANDLE=FILE`, as in `fdrender` ([#11](https://github.com/M0Rf30/lactea/pull/11))

### Changed

- **perf:** output-identical renderer and VM work, 22-47 % fewer instructions ([#9](https://github.com/M0Rf30/lactea/pull/9))
- **md2:** code lines are joined without a separator, as in MilkDrop 2 ([#7](https://github.com/M0Rf30/lactea/pull/7))

### Fixed

- **lactea:** in auto compat, a preset whose shader projectM cannot translate is retried under MilkDrop 2 ([#10](https://github.com/M0Rf30/lactea/pull/10))
- **md3:** robustness fixes and projectM fidelity fixes ([#9](https://github.com/M0Rf30/lactea/pull/9))

## [0.1.1] - 2026-10-12

### Fixed

- Release: the Windows archive is built again (the 0.1.0 Windows job produced no zip, so no GitHub release was published).

## [0.1.0] - 2026-10-11

First public release.

### Added

- `lactea`: embeddable MilkDrop 2 / projectM-compatible engine rendering into any host-provided wgpu
  texture, with MilkDrop 2 (`Compat::MilkDrop2`) or projectM (`Compat::ProjectM`) semantics, soft and
  hard preset transitions, playlist and preset-switch control, runtime parameters, WebAssembly support.
- `lactea-render`: wgpu port of the MilkDrop 2 frame pipeline (warp mesh, blur chain, waves, shapes,
  borders, motion vectors, composite) with exact GL line and point rasterisation.
- `lactea-preset`: `.milk` parser and serialiser with MilkDrop 2 quirks.
- `lactea-eel`: ns-eel2 / projectm-eval compatible expression language, bitwise equal to projectm-eval
  and faster.
- `lactea-hlsl`: MilkDrop HLSL (ps_2/ps_3 plus `include.fx`) to WGSL translator.
- `lactea-audio`: bass/mid/treb, attenuated values, waveform and spectrum analysis.
- `lactea-jpeg`: JPEG decoder reproducing `stb_image` byte for byte.
- `lactea-abi`: shared shader-constant, binding and dump-layout contract.
- `lactea-compare`: dump reader/writer, PSNR/SSIM and variable diffs, reports and the `fdcompare` CLI.
- `lactea-capi`: C ABI with a cbindgen header, read-back rendering and Vulkan image interop.
- `lactea-app`: standalone visualizer with PipeWire/cpal capture, file playback and preset browser.
- Fidelity tooling: instrumented projectM reference build (`oracle/`), `fdrender`, corpus runner and
  reports; method and numbers in `docs/fidelity.md`.
- Release pipeline: binaries for Linux, Windows and macOS; crates.io publishing with release-plz.
