# C / C++ (`lactea-capi`)

`crates/lactea-capi` builds `liblactea_capi.{so,dylib,dll}` + `.a`; its build script regenerates the header
`crates/lactea-capi/include/lactea.h` with cbindgen whenever the crate's sources change.

```c
#include "lactea.h"

LacteaConfig cfg;
lactea_config_default(&cfg);
cfg.width = 1280; cfg.height = 720;
LacteaEngine *e = lactea_create(&cfg);            /* own wgpu device; NULL on failure */
lactea_set_texture_dir(e, "/usr/share/projectM/textures");
lactea_load_preset(e, milk_bytes, milk_len, "name");
/* each frame: */
lactea_push_pcm_f32(e, pcm, frames, 2);           /* interleaved f32 */
lactea_render_to_buffer(e, time_s, frame_no, rgba, w * h * 4);  /* tight RGBA8, row 0 = top */
/* lactea_render(e, t, n) renders without read-back; lactea_resize(); lactea_destroy(e); */
fprintf(stderr, "%s\n", lactea_last_error());    /* thread-local message of the last failure */
```

Fallible calls return `LacteaStatus` (`0` ok, negative on error). Nothing unwinds across the C
boundary. An engine handle must be used from one thread at a time. A complete host is
`crates/lactea-capi/examples/c/minimal.c`; `cargo test -p lactea-capi` compiles it with the system
`cc`, renders 10 frames and fails if the last one is black.

```sh
cc minimal.c -Iinclude -Ltarget/release -llactea_capi -lm -Wl,-rpath,target/release -o minimal
```

**Header and library must match.** The structs the host passes by pointer (`LacteaConfig`,
`LacteaSwitchSettings`, `LacteaImage`, `LacteaVulkanHost`, `LacteaMetalHost`) have no size or version
field, and a release may add fields to them (`lactea_config_default` and `lactea_get_switch_settings`
write the library's whole struct). Compile against the `lactea.h` that ships with the library you load;
`lactea_version()` / `lactea_version_components()` report which release that is, so a host that loads the
library dynamically can compare it with the version it was built against and refuse a mismatch.

Playlist strings (paths, item names, filter expressions) are UTF-8: one that is not is rejected (`0` / `false` /
no change, with `lactea_last_error` set) rather than converted lossily into the name of another file. `lactea_playlist_add_path` skips files
whose own path is not UTF-8. Durations are range-checked: `preset_duration` is finite and `> 0`,
`soft_cut_duration` finite and `>= 0` (`LacteaConfig`, `LacteaSwitchSettings`).

projectM-equivalent calls (`lactea_push_pcm_i16/u8`, `lactea_set_mesh_size`, `lactea_set_fps`,
`lactea_set_texel_offset`, `lactea_{get,set}_switch_settings`, `lactea_poll_switch_request`,
`lactea_load_idle_preset`, `lactea_playlist_*`, `lactea_sprite_*`, `lactea_set_texture_load_callback`,
`lactea_reset_textures`, `lactea_burn_texture_rgba`, `lactea_set_log_callback`, `lactea_vcs_version`, ...)
and their mapping to `projectm_*` are listed in [`parity.md`](../parity.md). The compatibility
mode is `cfg.compat = LACTEA_COMPAT_{PROJECTM,MILKDROP2,MILKDROP3,AUTO}`.
`lactea_set_md3_shader_cache` (no projectM equivalent) hands the engine the bytes of the user's MilkDrop 3 shader
cache for presets with encrypted shaders under the MilkDrop 3 rules; see [`md3.md`](../md3.md).

## Preset changes

`lactea_load_preset` cuts at once; `lactea_load_preset_ex(e, bytes, len, name,
seconds)` is the soft cut: `seconds > 0` blends the running and the new preset over that time
(projectM's default is 3 s; `0` cuts; negative or non-finite is `LACTEA_STATUS_INVALID_ARGUMENT`). A failed
load leaves the running preset alone. The host learns *when* to change by polling
`lactea_poll_switch_request(e, &is_hard_cut)` or through a callback, and *that a load failed*
through a second one. Both run on the calling thread, inside the C call that caused them (a request
from `lactea_render*`, a failure from `lactea_load_*`) once that call has finished its work, so a
callback may call back into the same handle, for example to load the next preset. Calls made from a
callback only queue their own events; those arrive after the callback returns, never nested.
`lactea_destroy(e)` from a callback is allowed and takes effect when the call that fired the
callback returns; do not use the handle afterwards:

```c
static void on_request(bool is_hard_cut, void *user) { /* pick the next preset, then: */
    /* lactea_load_preset_ex(engine, next, next_len, "next", 3.0);  (allowed here) */
}
static void on_failed(const char *preset, const char *message, void *user) { /* log, skip */ }
lactea_set_switch_requested_callback(e, on_request, user);   /* fired from lactea_render*() */
lactea_set_switch_failed_callback(e, on_failed, user);       /* fired from lactea_load_*() */
lactea_load_preset_ex(e, next, next_len, "next", 3.0);       /* soft cut over 3 s */
```

## Vulkan interop

A Vulkan host can let lactea render into its own `VkImage` instead of reading
pixels back. The engine then runs on the *host's* `VkDevice` (a foreign image cannot be used from
another device), so the host asks lactea what that device must enable, creates it, and hands it
over (`crates/lactea-capi/src/vulkan.rs` has the full contract, `examples/c/vulkan.c` is a working
host):

```c
LacteaVulkanHost host = { .get_instance_proc_addr = (const void *)vkGetInstanceProcAddr,
    .instance = instance, .physical_device = pd, .queue_family_index = family, .api_version = api,
    .instance_extensions = inst_exts, .instance_extension_count = n,
    .image_format = VK_FORMAT_R8G8B8A8_UNORM };        /* or B8G8R8A8_UNORM */
LacteaVulkanRequirements *req;
lactea_vulkan_requirements(&host, &req);               /* extensions + feature chain for vkCreateDevice */
/* vkCreateDevice(.. pNext = req->device_pnext, pEnabledFeatures = req->enabled_features,
                     extensions = req->device_extensions ..) */
host.device = device; host.device_extensions = req->device_extensions;
host.device_extension_count = req->device_extension_count;
LacteaEngine *e = lactea_create_vulkan(&cfg, &host);   /* cfg.width/height = image size */
lactea_render_to_vk_image(e, (uint64_t)image, time_s, frame_no, /*wait=*/true);
/* image is now in COLOR_ATTACHMENT_OPTIMAL; destroy the engine before the VkDevice */
```

Requirements: the instance's `apiVersion` must be at least 1.1 and at least the physical device's (use
`vkEnumerateInstanceVersion`; lactea checks and refuses otherwise) and `VK_KHR_get_physical_device_properties2`
enabled; the image needs `COLOR_ATTACHMENT` usage and the engine's size. lactea submits to the
queue the host names, so ordering on that queue plus a `COLOR_ATTACHMENT_OUTPUT` barrier is enough;
`wait = true` blocks until the GPU is done (any queue may then use the image). Vulkan engines have no
internal target (`lactea_render*` refuse). `cargo test -p lactea-capi` builds and runs the host
(RGBA8 and BGRA8) when the Vulkan headers are installed (`vulkan-headers` / `libvulkan-dev`, or
`VULKAN_INCLUDE_DIR`); it renders into an image on the first device the loader offers and fails on a
black read-back. On Apple targets the entry points exist and report `LACTEA_STATUS_GPU`; Metal and
Direct3D hosts use the Rust `wgpu` API directly.
