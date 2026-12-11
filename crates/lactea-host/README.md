# lactea-host

Host-side helpers for embedding lactea: directory texture provider, image decoding, headless GPU setup, non-blocking frame read-back (`FrameReader`), rendering on the host's own Vulkan (`vulkan`) or Metal (`metal`) device through raw handles, WAV reading. With the `packs` feature (`packs-ureq` adds an HTTPS downloader): a catalog of pinned, checksummed MilkDrop preset packs and a store that installs them.

Part of [Lactea](https://github.com/M0Rf30/lactea), a pure-Rust MilkDrop 2/3 and projectM-compatible music visualizer on wgpu. See the repository for documentation and the other crates.

Licensed under either of MIT or Apache-2.0 at your option.
