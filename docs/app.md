# lactea standalone app (`lactea-app`, binary `lactea`)

Window + audio + preset browser around the `lactea` engine. The shell knows the renderer only
through one local trait, so it can be developed (and tested) without the engine:

```rust
trait Visualizer {
    fn load_preset(&mut self, bytes: &[u8], name: &str, change: Change) -> Result<(), String>; // Change::{Cut, Soft{seconds}}
    fn push_pcm(&mut self, interleaved: &[f32], channels: usize);
    fn render(&mut self, encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, time: f64, frame: u32);
    fn resize(&mut self, w: u32, h: u32);
    fn take_auto_cuts(&mut self) -> u32 { 0 }                       // default-implemented (MD3 auto hard cuts)
    fn set_auto_hard_cut_mode(&mut self, mode: u8) {}               // default-implemented
    fn auto_hard_cut_mode(&self) -> Option<u8> { None }             // None = no such feature / compat does not support it
    fn current_compat(&self) -> Option<CompatArg> { None }          // resolved compat of the last load (never Auto); None = no compat modes
    fn set_loaded_preset_duration(&mut self, seconds: f64) {}       // default-implemented: sampled display time of the preset just loaded (`progress` runs over it)
}
```

Implementations: `EngineVisualizer` (feature `engine`, default; adapter in `src/engine_vis.rs`) and
`ScopeVisualizer` (oscilloscope of the incoming PCM, `--visualizer scope`).

```text
cargo build -p lactea-app                      # PipeWire + engine (default features)
cargo build -p lactea-app --no-default-features   # cpal capture only, scope only
cargo build -p lactea-app --features gles         # GLES backend in addition to Vulkan / DX12 / Metal
lactea --dir /usr/share/projectM/presets        # engine, PipeWire monitor capture
```

### Compat selection (`--compat`)

`--compat auto` (the default) lets the engine resolve the mode per preset from the preset bytes
(`lactea_preset::detect_compat`): MilkDrop 3 when the file uses an MD3-only feature (`.milk2`, `MD31=`/`MD32=` keys,
sprites, `get_fft`/`mouse`/`q33..q64`, ...), projectM otherwise; MilkDrop 2 is only a fallback: a preset projectM
rejects because its code does not compile (the MD2 line glueing, `docs/md3.md`) is retried once under MilkDrop 2. When
the resolved mode changes between two presets the engine rebuilds its
mode-dependent state and does a **hard cut** whatever `--transition-duration` says. `.milk2` files are listed in
`auto` as well as `milkdrop3`. `projectm`, `milkdrop2` and `milkdrop3` fix the mode for every preset (as before).
The host follows the resolved mode after every successful load (`Visualizer::current_compat`): MD3 display-time
randomisation, the F8 key, the window title and the log. `CompatArg::md3()` is true only for the fixed `milkdrop3`.

Engine inputs the app feeds: the mouse (`Visualizer::set_mouse`, every frame: MilkDrop 3's shader `mouse` / `_c14`, and
under MilkDrop 2 BeatDrop's `mousex .. mouseclick`). It does not feed the Ctrl + arrow keys (`Engine::set_ctrl_keys`)
or the wall clock (`Engine::set_date_time`): under MilkDrop 2 those variables read 0 and the time of day follows the
frame clock.

### Build

Build needs `libpipewire-0.3` headers + clang (bindgen) for the `pipewire` feature and ALSA headers
for cpal. Version choices: winit 0.30.13 (0.31 is still beta), wgpu 30, cpal 0.18, pipewire 0.10,
symphonia 0.6.1 (M0Rf30's git fork, default features off; formats mp3, flac, vorbis, ogg, wav, pcm, isomp4, aac,
alac, plus all metadata readers), rtrb 0.4. `lactea-app` is not published to crates.io (`publish = false`): it
depends on that git fork, which crates.io does not accept. The `gles` feature enables `wgpu/gles`.

## Keys

| key | action |
|---|---|
| N, Right, Space | next preset |
| P, Left | previous preset (history, then wraps) |
| R | random preset (the pick can be the current preset again) |
| L | lock / unlock auto-advance |
| F, F11, double-click | fullscreen (cursor hidden while fullscreen) |
| Esc, Q | quit |
| D | write every pipeline stage of the last frame as PNG into `$LACTEA_DEBUG_DIR` (default `$XDG_RUNTIME_DIR/lactea-debug`, else a fresh `lactea-debug-<pid>-<n>` directory under the temp dir; created mode 0700, files created exclusively without following symlinks) |
| F8 | cycle the MD3 auto hard cut mode off, 1 ... 7, off (MilkDrop 3 mode only: `--compat milkdrop3`, or `auto` on a MilkDrop 3 preset; logs `auto hard cut needs a MilkDrop 3 preset ...` otherwise) |

Auto-advance every `--duration S` (default 30, 0 = never) unless locked; `--shuffle` picks the next
preset at random. The random stream (shuffle, R) is seeded from the clock, so the order differs on every launch;
the log prints `preset order seed N`, and `--seed N` reproduces it (`--seed` also seeds the engine; `--deterministic`
without `--seed` uses 1). Every preset change after the first (auto-advance, N / P / R / arrows) is a **soft cut**:
the engine blends the old and the new preset over `--transition-duration S` seconds (default 3, projectM's
`m_softCutDuration`; 0 = hard cuts) while both keep running; the first preset appears at once. A preset that fails to
load (parse/compile error, GPU validation error, engine
panic) is logged and skipped in the direction of travel. When a whole round fails (nothing is showing yet) the app
logs it once, shows the engine's built-in idle preset and does not retry until you navigate (N / P / R / arrows);
with no presets found at all (no default directory, an empty directory) it also shows the idle preset.
An explicit `--preset FILE` or `--dir DIR` that does not exist exits 1 before a window opens. The window title shows
`preset [compat] [i/n] | LOCKED | hardcut<N> | audio status | fps` (`[compat]`, e.g. `[MilkDrop 3]`, only under `--compat auto`; `LOCKED` only while locked, `hardcut<N>` only while an auto hard cut mode is on). Every load also logs `preset <name>: compat <mode>` at info level.

### Preset browser (`src/presets.rs`)

`--dir` is scanned by `lactea_host::scan_preset_files`: recursive, each directory visited once (symlink loops and
aliases cannot recurse), sorted by path, `.milk` and `.prjm` in any case, plus `.milk2` under `--compat auto` /
`milkdrop3`. With the `engine` feature `PresetBrowser` runs on the engine's own `lactea::Playlist` (items are indices
into the entry list; history, shuffle) and `lactea::PresetControl` (display time, lock, MD3 `TimeBetweenPresetsRand`
draw from the browser's seeded stream), so the app and the C API follow one rule. Consequences: Random (`R`,
`--shuffle`) can pick the current preset again; Prev uses `Playlist::last_index` (a failed pick stays in the history);
`auto_due(&mut self, now)` is true once per preset (`commit` of the next one re-arms it). Without the `engine`
feature the older standalone implementation under `cfg(not(feature = "engine"))` is used.

After every successful load `app.rs` calls `Visualizer::set_loaded_preset_duration(PresetBrowser::loaded_duration())`;
`EngineVisualizer` forwards it to `Engine::set_loaded_preset_duration`, so the engine's `progress` variable runs over
the display time sampled for that preset, as in projectM. The scope visualizer ignores it.

### MD3 auto hard cuts (MilkDrop 3 mode)

MD3's `AutoHardCutMode` (`--auto-hard-cut N`, F8 at runtime; `hardcut1` ... `hardcut7`, `off`; behaviour in
`docs/md3.md` §Auto hard cuts) is ignored under projectM and MilkDrop 2. Modes 1..6 ask for an instant preset
change on beat/loudness triggers: after each rendered frame the shell asks the visualizer for pending cuts
(`take_auto_cuts`), and the next frame loads the next preset (random when `--shuffle`) as a **hard cut**, whatever
`--transition-duration` says; the display timer restarts. Mode 7 changes no preset: the engine injects a random
effect into the composite shader. Auto cuts are independent of projectM's `hard_cut_*` settings.
Deviation: MD3 ignores its preset lock, here a locked browser (L) also ignores auto cuts, and a single preset is not reloaded by one.

In MilkDrop 3 mode (`--compat milkdrop3`, or a MilkDrop 3 preset under `--compat auto`) the auto-advance time of a preset is MD3's `--transition-duration` + `--duration` + a
random `0 ... --duration-rand` seconds (`TimeBetweenPresetsRand`, default 10, negative = 0) drawn per preset from
the `--seed`ed stream (`--duration 0` still never advances); the other modes use `--duration` alone. Under `auto` the
host switches this on or off after each successful load, following the preset's resolved compat.

## Command line

```text
--preset FILE          show FILE first (alone unless --dir is also given)
--dir DIR              recursive *.milk / *.prjm scan (*.milk2 too under auto / milkdrop3) (repeatable); default: first existing of
                       lactea/presets and projectM/presets below each $XDG_DATA_DIRS entry (Linux, BSD),
                       /usr/share/projectM/presets, /usr/local/share/projectM/presets,
                       /opt/homebrew/share/projectM/presets (none on Windows: pass --dir), plus installed preset packs
--no-download          never download preset packs (see "Preset packs" below)
--duration S           auto-advance period (30; 0 = never)      --shuffle
--transition-duration S  soft cut length (3; 0 = hard cuts)
--auto-hard-cut N      MD3 AutoHardCutMode 0..7 (0 = off; 1..6 hard cuts, 7 composite effects; MilkDrop 3 mode only; F8 cycles)
--duration-rand S      MD3 TimeBetweenPresetsRand (10; MilkDrop 3 mode only)
                       (--duration, --transition-duration and --duration-rand must be finite and at most 1e9 s)
--fps N                frame cap (default: vsync only; --deterministic: 60)
--no-vsync             Mailbox/Immediate instead of Fifo
--size WxH [--pixels]  initial window size, logical (HiDPI) units unless --pixels
--fullscreen
--visualizer engine|scope   --seed N   --compat auto|projectm|milkdrop2|milkdrop3   --mesh WxH (both even)
--flash-limit RATE     photosensitivity: largest change per second of any colour channel of any pixel (0.6 keeps flashes of 3 Hz or more within 10 %); off by default, no guarantee
--render-scale F       render the feedback chain at F x the window size (0.25..=2, default 1) and upsample
--keep-feedback-on-resize  keep the picture (resampled) when the window is resized
--texture-dir DIR      (repeatable; searched before the defaults)
--shader-override-warp HANDLE=FILE / --shader-override-comp HANDLE=FILE
                       (repeatable) run your own HLSL for a MilkDrop 3 MD31 (warp) / MD32 (composite) shader handle
--md3-cache DIR        MilkDrop 3 shader cache (shaders3.bin + shaders3.dat) for presets with encrypted shaders; default:
                       the `cache` next to the MilkDrop 3 `presets` directory of --preset / --dir (md3.md, "Encrypted shaders")
--capture-device NAME  cpal input, or (Windows/macOS) output captured as loopback (name, substring or id)
--audio-backend auto|pipewire|cpal|cpal-loopback     --pipewire-target NODE
--list-devices         cpal inputs/outputs + PipeWire sinks (* = default, [loopback] = capturable output), then exit
--audio-file F [--loop] [--output-device NAME]   [--audio-delay-ms MS] (needs --audio-file)
--audio-wav F --deterministic                    (needs both; an unreadable WAV, like an unreadable --audio-file, exits 1)
--no-audio
--exit-after S   --frames N   --screenshot F.png [--screenshot-frame N]   (testing/captures; --screenshot-frame must be < --frames,
                       and a run that ends before the screenshot is written exits 1)
```

Logging: `RUST_LOG` (default `info`). `RUST_LOG=lactea=debug` adds per-second fps and audio
stats, `RUST_LOG=lactea::level=trace` prints `epoch_ms peak frames` per frame, `lactea::title` logs every title.

## Preset packs

With the default preset sources (no `--preset`, no `--dir`) the app also plays the packs installed in
`lactea/packs` of the user data directory (`fdrender packs install cream-of-the-crop`, see
[`integration/rust.md`](integration/rust.md#preset-packs-lactea-host-feature-packs)). When there is no preset at all
and no pack installed it downloads the default packs once (`lactea_host::packs::PackStore::ensure_defaults`,
logged at `info`); `--no-download` turns that off. The pack texture folders join the texture search path.

## Window and GPU (`src/gfx.rs`, `src/app.rs`)

* winit `ApplicationHandler`; the wgpu `Instance` is created with the event loop's
  `OwnedDisplayHandle` (needed by GLES on Wayland, harmless elsewhere). App id `lactea`.
* Surface format: first of `Bgra8Unorm`, `Rgba8Unorm`; otherwise the sRGB variant (then the
  visualizer is told the sRGB format and compensates — the engine does, see
  `EngineConfig::output_format`); user sprites included. Present mode Fifo; `--no-vsync` prefers Mailbox, then Immediate.
* Rendering is always at physical pixels (HiDPI aware); `Resized` events are coalesced into one
  reconfigure per frame and forwarded to `Visualizer::resize` (the engine clears its feedback image
  on resize, so mid-run resizes visibly restart the feedback). `Engine::resize` is fallible (a size beyond the
  device's texture limit): the adapter logs `engine resize to WxH failed: ...` at warning level and the engine keeps
  its old size.
* Surface loss: `Timeout`/`Occluded` skip the frame (and throttle to ~60 Hz), `Outdated`
  reconfigures, `Lost` recreates the surface, `Suboptimal` presents and reconfigures. Device loss
  rebuilds device + surface + visualizer and reloads the current preset (3 attempts).
* Frame cap: timer based (`ControlFlow::WaitUntil`). A cap at or above ~97% of the monitor refresh
  rate is left to vsync — a deadline timer that is almost one refresh interval beats against the
  display and halves the frame rate (measured: cap 60 on a 60 Hz panel gave 24-38 fps; caps of
  30/59/61/120 gave 30.0/59/60.5/60 fps; with the vsync rule 60 gives 60.0).
* `load_preset` runs inside a wgpu validation error scope and `catch_unwind`; the device's
  uncaptured-error handler logs instead of panicking.

## Audio (`src/audio/`)

All sources deliver **interleaved stereo f32** through an `rtrb` SPSC ring (1.5 s); the render
thread drains it once per frame (`AudioSource::poll`) and calls `Visualizer::push_pcm(.., 2)`.
The visualizer is created with the source's sample rate (`EngineConfig::sample_rate`).

### PipeWire (Linux default, `src/audio/pw.rs`)

A capture stream with `stream.capture.sink=true`, F32LE stereo at 44.1 kHz (the adapter converts),
autoconnected: WirePlumber links it to the **default sink's monitor** and re-links when the default
sink changes. A registry + `default` metadata watcher on the same loop logs which node the stream
is linked to and the `default.audio.sink` value:

```text
pipewire: capture stream node 81 <- 'Audio interno Stereo analogico' (alsa_output.pci-0000_00_1f.3.analog-stereo, node 50); default sink = alsa_output.pci-...
  (default switched to a test sink)
pipewire: capture stream node 81 <- 'lactea-test-sink' (fd_test_sink, node 84); default sink = fd_test_sink
```

If the daemon goes away the thread reconnects every second. If PipeWire is unreachable at start the
app falls back to cpal (`--audio-backend pipewire` or `--pipewire-target` make it an error instead).
`--pipewire-target NODE` sets `target.object`; NODE is an exact `node.name` or `object.serial`. An
unknown node is an error (`audio: FAILED (no PipeWire node ...)`), because WirePlumber would
silently link the default sink instead. The log line names the node actually targeted.

### cpal (fallback, other OSes) — `src/audio/cpal_input.rs`

Two kinds of capture device, chosen in `audio/devices.rs` (`default_capture_plan`):

| kind | device | meaning |
|---|---|---|
| `input` | an input device | microphone, line in; on Linux also a Pulse/PipeWire monitor *source* |
| `loopback` | an **output** device opened as an input | what that device plays |

Loopback is what cpal 0.18 does when an output device is opened with `build_input_stream`: WASAPI
sets `AUDCLNT_STREAMFLAGS_LOOPBACK` itself, CoreAudio builds a process tap plus aggregate device
(macOS 14.6 or later; the first run asks for the audio-capture permission, and without it the
stream delivers silence). ALSA and PulseAudio cannot open an output device for capture, so on Linux
the cpal path stays input-only (PipeWire covers "what you hear" there). Selection:

* `--audio-backend auto` (default) without PipeWire: **Windows/macOS** record the default output
  device (`loopback`) and fall back to the default input device if that cannot be opened (a warning
  says so); Linux records the default input device.
* `--audio-backend cpal`: input devices only (the default input device), as before.
* `--audio-backend cpal-loopback`: loopback of the default output, no fallback; an error on Linux.
* `--capture-device NAME|ID` (exact id first, then case-insensitive substring of id/name/description)
  searches the input devices, then on Windows/macOS the output devices. It cannot be combined with
  `--audio-backend pipewire`.

A duplex output device (headset, audio interface) cannot be captured as loopback on CoreAudio: cpal
would record its input side. It is not offered as `[loopback]` and the default capture reports why.

The log says which one is open: `audio: capturing Speakers [wasapi:...] (loopback; 2 ch, 48000 Hz,
f32)`, and the title tag is `cpal-loopback` or `cpal`. An input capture prefers 44.1 kHz stereo f32
when the device offers it, otherwise the default config is used and the visualizer gets that rate.
A loopback always uses the output's own format: CoreAudio applies a requested rate to the physical
device, which would reconfigure the user's speakers.

Windows and macOS behaviour is not exercised by the Linux test suite: the selection logic
(`default_capture_plan`, `loopback_unavailable`, name matching) is unit-tested, the device I/O is not.

### `--audio-file` — `src/audio/player.rs`

symphonia decodes in a thread (wav, flac, mp3, ogg/vorbis, mp4/m4a with aac or alac, raw PCM) into a ring at
the device rate (the output stream is opened at the
file's native rate when the device supports it; otherwise a windowed-sinc resampler,
`resample.rs`, converts). When the container reports `ResetRequired` (chained Ogg, changed tracks) the decoder is
rebuilt from the new default track and decoding continues; if the sample rate changed, decoding ends with an error.
The cpal output callback feeds the device and mirrors every frame it
hands out into a *tap* ring, together with `ClockSample { tapped_before, at, latency }` where
`latency = playback - callback` from cpal's timestamps. The render thread keeps the tapped frames
in a history and releases up to the **audible position**

```text
tapped_before + (now - at - latency) * rate
```

so the visualizer hears what the speakers play now, not what the decoder produced ahead.
`--audio-delay-ms` shifts that (positive = later). Measured on this machine (two instances: one
playing `synth128.wav`, one capturing the PipeWire monitor; per-frame peak series cross-correlated):
peak at **+3 ms** (±10 ms resolution), correlation 0.87; predicted output latency 35 ms; kick onset
differences median -0.1 ms, std 8 ms over 5 kicks. `RUST_LOG=lactea=debug` prints
`playback sync: pos 6.02s / 20.0s | visualizer fed to 6.02s | device runs 35 ms ahead of audible`.

### `--audio-wav F --deterministic` — `src/audio/deterministic.rs`

No clock, no device: frame `n` is rendered at time `n / fps` and receives exactly the sample frames
`lactea_abi::pcm_range(n, sr, fps)` of the decoded WAV (the oracle's feeding rule); the frame
counter is `n`. `--fps` defaults to 60; pacing is real time only for watching. Past the end of the
file each frame still gets `pcm_range(n)` sample frames of silence (the headless renderer's padding),
and a frame the swapchain skipped is retried without pushing its PCM twice. Preset rotation and the
lock timer run on the frame clock (`n / fps` from the start), not the wall clock, so `--duration` counts
rendered frames. Two runs produce byte-identical frames (checked: sha256 of two `--screenshot` PNGs equal).

### Silence vs broken capture — `src/audio/monitor.rs`

The monitor watches two things per frame: do **frames arrive** (source counter) and is the PCM
**non-silent** (peak > -80 dBFS):

| status | meaning | title / log |
|---|---|---|
| `Starting` | waiting for the first signal | `audio: starting` |
| `Active` | signal within the last 3 s | `audio: ok -12 dB` |
| `Silent` | frames arrive, digital silence ≥ 3 s: capture works, nothing plays | `audio: SILENT 12s (capture works, nothing playing)`, WARN once |
| `NoData` | no frames for ≥ 2 s: capture stalled / not linked | `audio: NO DATA 5s (capture stalled)`, ERROR once with the PipeWire stream state |
| `Failed` | the source reported an error (device lost, PipeWire connection lost, decode error) | `audio: FAILED (...)` |
| `Ended` | `--audio-file` finished | `audio: end of file` |

If the input cannot be opened at all the app still starts and shows `audio: FAILED (reason)`.

## Textures — `lactea_host::DirTextures`, `src/textures.rs`

The app's `--texture-dir` entries followed by `textures::default_dirs()` (`oracle/build/texpack` of the repository,
found from the cwd, the executable's location or the build-time source tree, then `/usr/share/projectM/textures`;
only existing directories) go to `lactea_host::DirTextures::new(..).with_cache()`; `default_dirs()` is the only
texture code left in `src/textures.rs`. `DirTextures` mirrors projectM's scan: recursive to depth 8, one entry per
file with a plain-texture extension (`jpg`, `jpeg`, `dds`, `png`, `tga`, `bmp`, `dib`), priority = directory order,
then path order within a directory (no extension ranking). `load(name)` lowercases the name, strips a directory
prefix and a known extension, and returns the first indexed file of that stem that decodes (the result, including a
miss, is cached). `random_pool()` returns the lowercase stem of every indexed file, sorted, one entry per file.
Decoding is `lactea_host::decode_image`: JPEG (by content) only through the stb-exact `lactea-jpeg` decoder, and one
it rejects is an error with no fallback; png, tga and bmp through the `image` crate. A `dds` file is indexed but
cannot be decoded. MD3 sprites, GIFs and shader textures come from the same directories (`MediaFiles` index).

## Testing

`cargo test -p lactea-app` — unit tests for the ring/stereo conversion, resampler (SNR,
alias rejection, identity), symphonia decode, audible-position maths and tap history,
monitor state machine, `pcm_range` tiling, key bindings, preset navigation/lock/skip/scan
(`.prjm` / `.milk2` listing, symlink loops, 20k-entry dedupe, the Playlist/PresetControl timing, MD3 display-time
draws), default texture directories, surface format/present-mode choice, CLI (including the rejection of non-finite
or huge durations). Texture lookup and decoding are tested in `lactea-host`.

Visual checks never touch the desktop: `--screenshot F.png --screenshot-frame N` reads the
swapchain image back (`COPY_SRC`) and exits. With `--audio-wav ... --deterministic --pixels
--size 640x360` it reproduces the oracle's configuration; frame 0/1/10 of
`Aderrasi - Antidote` against `out/ref/starter/.../final` currently gives PSNR 35.5/31.1/24.3 dB
(engine-side differences, see `docs/render.md`; the shell feeds identical PCM, time and frame
counters).

Hidden `--inject-keys "30:n,60:p,90:l,120:esc"` scripts key actions by frame for end-to-end tests
of navigation and locking.

## Known limitations

* A preset is prepared on a worker (`start_prefetch` / `take_prefetch`); only committing it happens on the render
  thread, so a preset that was not prefetched in time (navigation away from the predicted next one) still stalls one
  frame while it compiles.
* Surface-texture readback (`--screenshot`) supports 8-bit RGBA/BGRA surfaces only.
* The audible-position estimate uses the latency cpal reports for the *callback* stream; extra
  latency inside PipeWire after the ALSA plugin (a few ms) or in the display chain is not known —
  use `--audio-delay-ms`.
* Resizing the window resets the engine's feedback image (engine behaviour).
* Soft cuts need a second renderer: the first soft cut after start-up allocates it (`Renderer::sibling`; pipelines and noise
  textures are shared, so it is cheap compared to start-up) and later cuts recycle the idle one.
