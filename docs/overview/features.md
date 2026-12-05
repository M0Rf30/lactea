# Features and distribution

Lactea is a pure-Rust MilkDrop 2/3 and projectM-compatible music visualizer built on wgpu (Vulkan, Metal, DX12,
GL, WebGPU). It ships as:

- **a library** (`lactea`) that renders into any wgpu texture the host provides. It opens no
  windows or audio devices and never touches the filesystem, so it also builds for the web;
- **a C library** (`lactea-capi`) for non-Rust hosts, including rendering into a host `VkImage`;
- **a standalone app** (`lactea-app`, binary `lactea`) with PipeWire "what you hear" capture, file
  playback and preset browsing;
- **a Kodi visualization addon** ([`visualization.lactea`](https://github.com/M0Rf30/visualization.lactea),
  built on the C library; the Lactea counterpart of `visualization.projectm`);
- **a web demo** ([try it in your browser](https://m0rf30.github.io/lactea/), WebGPU required; see
  [WebAssembly](../integration/webassembly.md)).

## Features

- Reads the whole `.milk` format (versions 1 and 2, custom waves and shapes, per-frame and
  per-vertex code, warp and composite shaders) with MilkDrop 2, MilkDrop 3 or projectM semantics
  (`Compat::{ProjectM, MilkDrop2, MilkDrop3}`, see [`md3.md`](../md3.md)).
- MilkDrop 3 (3.37) support behind `Compat::MilkDrop3`: `.milk2` double presets with the 30 blend patterns, preset
  sprites (11 blend modes, GIF), ns-eel2 expressions, `get_fft` / mouse / `q1..q64` shader inputs, wave modes 0..16
  and auto hard cuts; the whole MD3 pack loads (details and gaps: [`md3.md`](../md3.md)).
- Native expression engine, HLSL-to-WGSL shader translator and JPEG decoder: the library crates have
  no C dependencies.
- Soft and hard preset transitions, playlist/shuffle/history logic, projectM-style runtime parameters.
- Deterministic by construction: same preset, audio and seed give the same pixels.
- Rendering matches projectM within PSNR ≥ 40 dB / SSIM ≥ 0.98 on 99.8 % (single step) and 99.5 %
  (free run) of its 4169 comparable bundled presets (320×180, 30 frames), measured rather than
  eyeballed. Method, numbers and open issues: [`fidelity.md`](../fidelity.md).
