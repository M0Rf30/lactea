// SPDX-FileCopyrightText: 2026 Gianluca Boiano
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The passes of user warp and composite shaders, and the ones built before, which every renderer sharing a set of
//! [`Pipelines`] reuses. A pass is up to four render pipelines: on a slow device building them is most of a preset
//! load, so [`ShaderPassBuilder`] lets a host build them ahead of the load, on any thread.

use super::*;
use std::collections::VecDeque;
use std::sync::{Arc, PoisonError};

/// Passes kept: about the presets of a few minutes of switching back and forth.
const PASSES_KEPT: usize = 32;

/// Everything a pass is built from.
#[derive(PartialEq)]
struct PassKey {
    kind: PassKind,
    md2_preset_blend: bool,
    md2_shader_inputs: bool,
    wgsl: String,
    folds: Vec<String>,
    interface: ShaderInterface,
}

impl PassKey {
    fn new(rules: &CompatRules, s: &CompiledShader, kind: PassKind) -> Self {
        PassKey {
            kind,
            md2_preset_blend: rules.md2_preset_blend,
            md2_shader_inputs: rules.md2_shader_inputs,
            wgsl: s.wgsl.clone(),
            folds: s.folds.clone(),
            interface: s.interface.clone(),
        }
    }
}

/// The passes built last, the most recently used last.
#[derive(Default)]
pub(super) struct PassCache {
    entries: VecDeque<(PassKey, ShaderPass)>,
}

impl PassCache {
    fn get(&mut self, key: &PassKey) -> Option<ShaderPass> {
        let i = self.entries.iter().position(|(k, _)| k == key)?;
        let entry = self.entries.remove(i)?;
        let pass = entry.1.clone();
        self.entries.push_back(entry);
        Some(pass)
    }

    fn insert(&mut self, key: PassKey, pass: ShaderPass) {
        self.entries.retain(|(k, _)| *k != key);
        self.entries.push_back((key, pass));
        while self.entries.len() > PASSES_KEPT {
            self.entries.pop_front();
        }
    }
}

/// The pass of shader `s`: built before, or built now and kept. Pipelines are immutable, so renderers can share
/// them, also while a blend draws two presets with the same shader.
pub(super) fn shader_pass(
    device: &wgpu::Device,
    pipes: &Pipelines,
    rules: &CompatRules,
    s: &CompiledShader,
    kind: PassKind,
) -> Result<ShaderPass, RenderError> {
    let key = PassKey::new(rules, s, kind);
    let passes = || pipes.passes.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(pass) = passes().get(&key) {
        return Ok(pass);
    }
    // built without the lock: a renderer installing another pass meanwhile does not wait for this one
    let label = match kind {
        PassKind::Warp => "warp",
        PassKind::Comp => "comp",
    };
    let pass = build(device, pipes, rules, s, label)?;
    passes().insert(key, pass.clone());
    Ok(pass)
}

/// Builds the passes of user shaders before a renderer installs them, on any thread: the
/// [`Renderer::set_warp_shader`] / [`Renderer::set_comp_shader`] of the renderer it came from, and of its siblings,
/// then take them ready. Failures are not kept: the install builds the pass again and reports them.
#[derive(Clone)]
pub struct ShaderPassBuilder {
    device: wgpu::Device,
    pipes: Arc<Pipelines>,
}

impl ShaderPassBuilder {
    /// Build the pass of `shader` for a renderer of mode `compat`, unless it is built already.
    pub fn prepare(
        &self,
        compat: Compat,
        kind: PassKind,
        shader: &CompiledShader,
    ) -> Result<(), RenderError> {
        shader_pass(&self.device, &self.pipes, &compat.rules(), shader, kind).map(|_| ())
    }

    /// Number of passes kept (for tests).
    #[doc(hidden)]
    pub fn kept(&self) -> usize {
        let passes = self.pipes.passes.lock();
        passes.unwrap_or_else(PoisonError::into_inner).entries.len()
    }
}

impl Renderer {
    /// A [`ShaderPassBuilder`] for this renderer and its siblings.
    pub fn pass_builder(&self) -> ShaderPassBuilder {
        ShaderPassBuilder {
            device: self.device.clone(),
            pipes: Arc::clone(&self.pipes),
        }
    }
}

/// Whether the renderer binds a texture of its own, which is not filterable, to `source`
/// ([`Renderer::engine_wave`]: BeatDrop's wave texture, which exists exactly under `md2_shader_inputs`).
fn engine_wave(rules: &CompatRules, source: &TexSource) -> bool {
    rules.md2_shader_inputs && matches!(source, TexSource::User(name) if name == "wave")
}

/// Build the pass of `s`: the group(1) layout of its interface and its pipelines.
fn build(
    device: &wgpu::Device,
    pipes: &Pipelines,
    rules: &CompatRules,
    s: &CompiledShader,
    label: &str,
) -> Result<ShaderPass, RenderError> {
    if s.interface.textures.len() > lactea_abi::MAX_PASS_TEXTURES {
        return Err(RenderError::Invalid(format!(
            "{} textures > {}",
            s.interface.textures.len(),
            lactea_abi::MAX_PASS_TEXTURES
        )));
    }
    // group(1) layout from the interface
    // the fold functions read `pu` in the vertex stage
    let pass_ubo_stages = if s.folds.is_empty() {
        wgpu::ShaderStages::FRAGMENT
    } else {
        wgpu::ShaderStages::VERTEX_FRAGMENT
    };
    let mut entries = vec![ubo_entry(
        lactea_abi::BINDING_PASS_UNIFORMS,
        pass_ubo_stages,
    )];
    for (i, t) in s.interface.textures.iter().enumerate() {
        let dim = match t.dim {
            TexDim::D2 => wgpu::TextureViewDimension::D2,
            TexDim::D3 => wgpu::TextureViewDimension::D3,
        };
        // R32Float is not filterable: the translated shader only `textureLoad`s the FFT and BeatDrop's wave
        // textures (the sampler entry stays `Filtering` and is never paired with it in a `textureSample`)
        let filterable = !matches!(t.source, TexSource::Fft) && !engine_wave(rules, &t.source);
        entries.push(tex_entry(
            lactea_abi::texture_binding(i as u32),
            dim,
            filterable,
        ));
        entries.push(samp_entry(lactea_abi::sampler_binding(i as u32)));
    }

    // projectM's user warp shader also writes the interpolated warp UV to a second attachment (`texCoords`,
    // read back by the motion-vector pass). That second use of `uv` keeps Mesa's NIR from folding constants
    // into the varying's plane equation (`uv - 0.5` becomes `plane(uv) - 0.5` instead of the folded
    // `plane(uv - 0.5)`, which rounds differently); projectM's driver compiles the shader unfolded, so ours must too.
    let (wgsl, uv_sink) = match (label == "warp").then(|| with_uv_output(&s.wgsl)).flatten() {
        Some(w) => (w, true),
        None => (s.wgsl.clone(), false), // not a recognisable entry: let the shader validation report it
    };
    let fold_vs_src = (!s.folds.is_empty()).then(|| shaders::mesh_vs_folds(&s.folds));
    let warp_vs_src = (label == "warp").then(|| {
        if s.folds.is_empty() {
            shaders::warp_vs(2)
        } else {
            shaders::warp_vs_folds(2, &s.folds)
        }
    });
    // The web backend reports module errors asynchronously and has no synchronous error scope (native has, below),
    // so a bad user shader is turned into an `Err` by validating it on the CPU first.
    #[cfg(target_arch = "wasm32")]
    for src in [Some(&wgsl), fold_vs_src.as_ref(), warp_vs_src.as_ref()]
        .into_iter()
        .flatten()
    {
        validate_wgsl(label, src)?;
    }

    #[cfg(not(target_arch = "wasm32"))]
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pass_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    });
    let fs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.as_str().into()),
    });
    let fold_vs = fold_vs_src.as_ref().map(|src| {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(src.as_str().into()),
        })
    });
    let mesh_vs = fold_vs.as_ref().unwrap_or(&pipes.mesh_vs);
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&pipes.bgl_mu), Some(&pass_bgl)],
        immediate_size: 0,
    });
    let make_pipeline = |layout: &wgpu::PipelineLayout,
                         vs: &wgpu::ShaderModule,
                         buffers: &[Option<wgpu::VertexBufferLayout>],
                         blend: Option<wgpu::BlendState>| {
        let targets = super::shader_targets(blend);
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: vs,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers,
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &fs,
                entry_point: Some(FRAGMENT_ENTRY),
                compilation_options: Default::default(),
                targets: &targets[..if uv_sink { 2 } else { 1 }],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let pipeline = make_pipeline(&layout, mesh_vs, &[Some(mesh_layout())], None);
    // MD2's preset blend draws the second pass of a shader pair alpha-blended over the first
    let alpha_pipelines = rules.md2_preset_blend.then(|| {
        [Blend::SrcAlpha, Blend::InvSrcAlpha]
            .map(|b| make_pipeline(&layout, mesh_vs, &[Some(mesh_layout())], blend_state(b)))
    });
    let warp_pipeline = if let Some(src) = &warp_vs_src {
        let warp_vs_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("warp_vs"),
            source: wgpu::ShaderSource::Wgsl(src.as_str().into()),
        });
        let warp_layout_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("warp gpu"),
            bind_group_layouts: &[
                Some(&pipes.bgl_mu),
                Some(&pass_bgl),
                Some(&pipes.bgl_warp_vs),
            ],
            immediate_size: 0,
        });
        Some(make_pipeline(
            &warp_layout_pl,
            &warp_vs_sm,
            &[Some(warp_layout())],
            None,
        ))
    } else {
        None
    };
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(err) = pollster::block_on(scope.pop()) {
        return Err(RenderError::Shader(err.to_string()));
    }
    Ok(ShaderPass {
        pipeline,
        warp_pipeline,
        pass_bgl,
        interface: s.interface.clone(),
        uv_sink,
        alpha_pipelines,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RenderConfig;

    fn shader(red: f32) -> CompiledShader {
        CompiledShader {
            wgsl: format!(
                "{}\n@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {{ return vec4<f32>({red}, 0.0, 0.0, 1.0); }}\n",
                lactea_abi::WGSL_COMMON
            ),
            interface: ShaderInterface::default(),
            folds: Vec::new(),
        }
    }

    fn kept(r: &Renderer) -> usize {
        r.pipes.passes.lock().unwrap().entries.len()
    }

    #[test]
    fn a_pass_built_ahead_on_another_thread_is_installed_without_building_it_again() {
        let (device, queue) = lactea_testutil::gpu_or_skip!();
        let cfg = RenderConfig {
            width: 32,
            height: 24,
            mesh: [8, 6],
            ..RenderConfig::default()
        };
        let mut r = Renderer::new(&device, &queue, cfg).unwrap();
        let builder = r.pass_builder();
        std::thread::spawn(move || {
            builder
                .prepare(Compat::ProjectM, PassKind::Comp, &shader(0.5))
                .unwrap();
        })
        .join()
        .unwrap();
        assert_eq!(kept(&r), 1);
        let ahead = r.pipes.passes.lock().unwrap().entries[0].1.pipeline.clone();

        // the renderer and its siblings take it as it is
        let mut sibling = r.sibling_with_compat(Compat::ProjectM);
        r.set_comp_shader(Some(shader(0.5))).unwrap();
        sibling.set_comp_shader(Some(shader(0.5))).unwrap();
        assert_eq!(kept(&r), 1);
        assert!(r.comp_shader.as_ref().unwrap().pipeline == ahead);
        assert!(sibling.comp_shader.as_ref().unwrap().pipeline == ahead);

        // another shader, mode or pass is another pass; a failure is not kept
        r.set_comp_shader(Some(shader(0.25))).unwrap();
        r.set_warp_shader(Some(shader(0.25))).unwrap();
        let md2 = r.sibling_with_compat(Compat::MilkDrop2);
        md2.pass_builder()
            .prepare(Compat::MilkDrop2, PassKind::Comp, &shader(0.5))
            .unwrap();
        assert_eq!(kept(&r), 4);
        let bad = CompiledShader {
            wgsl: "not wgsl".into(),
            ..shader(0.5)
        };
        assert!(r.set_comp_shader(Some(bad)).is_err());
        assert_eq!(kept(&r), 4);
    }

    /// projectM's noise volumes differ from MilkDrop 2's: a sibling in another mode must not sample this mode's.
    #[test]
    fn siblings_share_the_noise_of_their_mode() {
        let (device, queue) = lactea_testutil::gpu_or_skip!();
        let cfg = |compat| RenderConfig {
            width: 32,
            height: 32,
            compat,
            ..Default::default()
        };
        let volume = |r: &Renderer| r.noise[NoiseTex::VolHq.index()].texture.clone();
        let pm = Renderer::new(&device, &queue, cfg(Compat::ProjectM)).unwrap();
        let md2 = pm.sibling_with_compat(Compat::MilkDrop2);
        assert!(volume(&md2) != volume(&pm));
        // back in the first mode, and between modes with the same volumes, nothing is generated again
        assert!(volume(&md2.sibling_with_compat(Compat::ProjectM)) == volume(&pm));
        assert!(volume(&md2.sibling_with_compat(Compat::MilkDrop3)) == volume(&md2));
    }

    #[test]
    fn only_the_passes_used_last_are_kept() {
        let (device, queue) = lactea_testutil::gpu_or_skip!();
        let cfg = RenderConfig {
            width: 32,
            height: 24,
            mesh: [8, 6],
            ..RenderConfig::default()
        };
        let mut r = Renderer::new(&device, &queue, cfg).unwrap();
        let builder = r.pass_builder();
        for i in 0..PASSES_KEPT {
            builder
                .prepare(Compat::ProjectM, PassKind::Comp, &shader(i as f32))
                .unwrap();
        }
        // using the oldest makes it the newest: the next one pushes out the second oldest
        r.set_comp_shader(Some(shader(0.0))).unwrap();
        builder
            .prepare(Compat::ProjectM, PassKind::Comp, &shader(100.0))
            .unwrap();
        assert_eq!(kept(&r), PASSES_KEPT);
        let wgsl = |p: &PassKey| p.wgsl.clone();
        let kept_wgsl: Vec<String> = r
            .pipes
            .passes
            .lock()
            .unwrap()
            .entries
            .iter()
            .map(|(k, _)| wgsl(k))
            .collect();
        assert!(kept_wgsl.contains(&shader(0.0).wgsl));
        assert!(!kept_wgsl.contains(&shader(1.0).wgsl));
    }
}
