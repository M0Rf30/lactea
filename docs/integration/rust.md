# Embedding in Rust

```rust
use lactea::{Engine, EngineConfig, FrameClock, Transition};

let mut engine = Engine::new(&device, &queue, EngineConfig {
    width: 1280, height: 720, output_format: surface_format, ..Default::default()
})?;                                                // Err(EngineError), e.g. size beyond the device limit
// engine.resize(1920, 1080)?;                      // fallible too, keeps the old size on error
engine.set_texture_provider(Box::new(my_textures)); // trait TextureProvider { load, random_pool }
engine.load_preset(&std::fs::read("preset.milk")?, "preset", Transition::Cut)?;
// later: blend into the next preset over 3 s (both keep running; projectM's soft cut)
// engine.load_preset(&next_bytes, "next", Transition::Soft { seconds: 3.0 })?;
// each frame:
engine.push_pcm_f32(&interleaved_f32, 2);
let mut enc = device.create_command_encoder(&Default::default());
engine.render(&mut enc, &target_view, FrameClock { time, frame });
queue.submit([enc.finish()]);
```

See also [`../ARCHITECTURE.md`](../ARCHITECTURE.md) and [`../engine.md`](../engine.md).
