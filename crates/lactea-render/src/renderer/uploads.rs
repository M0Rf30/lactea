// SPDX-FileCopyrightText: 2026 Gianluca Boiano
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Per-frame GPU data without per-frame GPU objects.
//!
//! A frame's uniforms and vertices go into a few buffers that live as long as the renderer. Their contents are
//! copied in from a staging belt by commands recorded into the frame's encoder, so every pass reads the data
//! recorded just before it: one buffer serves all passes of a frame and all frames recorded into one encoder,
//! in whatever order the host submits them. Bind groups over these buffers and the renderer's images are
//! cached, so a frame normally creates no buffer and no bind group at all.

use std::num::NonZeroU64;

/// Size of a staging chunk: a frame's uploads (the largest is the warp mesh) fit into one.
const CHUNK_SIZE: wgpu::BufferAddress = 1 << 20;

/// Largest batch kept in a slot: the slot and its staging chunk never shrink, so one frame with an absurd amount of
/// geometry must not pin that much memory for the renderer's life.
pub(super) const MAX_SLOT_BYTES: u64 = 16 << 20;

/// Frames a cached bind group survives without being used: the ping-pong images alternate every frame, and a
/// cached group keeps the images it binds alive, so dropped images are released a few frames later.
const KEEP_FRAMES: u64 = 4;

/// The buffers frames are uploaded into. One slot serves every pass that uploads that kind of data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Slot {
    /// `MilkUniforms` of a shader pass.
    Milk,
    /// The MilkDrop 3 extension uniforms of a shader pass.
    MilkExt,
    /// `PassUniforms` of a shader pass.
    Pass,
    /// Uniforms of the GPU warp vertex stage.
    WarpVs,
    /// Parameters of the first blur pass.
    Blur,
    /// Vertices of a shader or GPU warp pass.
    PassVerts,
    /// Untextured vertices of a fixed-function batch.
    BatchFlat,
    /// Textured vertices of a fixed-function batch.
    BatchMesh,
    /// Line segments of a fixed-function batch, one instance each.
    BatchStroke,
}

impl Slot {
    const COUNT: usize = 9;

    fn usage(self) -> wgpu::BufferUsages {
        let kind = match self {
            Slot::Milk | Slot::MilkExt | Slot::Pass | Slot::WarpVs | Slot::Blur => {
                wgpu::BufferUsages::UNIFORM
            }
            Slot::PassVerts | Slot::BatchFlat | Slot::BatchMesh | Slot::BatchStroke => {
                wgpu::BufferUsages::VERTEX
            }
        };
        kind | wgpu::BufferUsages::COPY_DST
    }
}

/// A resource of a cached bind group, compared by identity.
#[derive(PartialEq)]
enum Res {
    Buffer(wgpu::Buffer, u64, Option<NonZeroU64>),
    View(wgpu::TextureView),
    Sampler(wgpu::Sampler),
    /// A resource kind the renderer does not bind; never equal, so such a group is never cached.
    Other,
}

impl Res {
    fn of(r: &wgpu::BindingResource<'_>) -> Res {
        match r {
            wgpu::BindingResource::Buffer(b) => Res::Buffer(b.buffer.clone(), b.offset, b.size),
            wgpu::BindingResource::TextureView(v) => Res::View((*v).clone()),
            wgpu::BindingResource::Sampler(s) => Res::Sampler((*s).clone()),
            _ => Res::Other,
        }
    }

    fn is(&self, r: &wgpu::BindingResource<'_>) -> bool {
        match (self, r) {
            (Res::Buffer(buf, offset, size), wgpu::BindingResource::Buffer(b)) => {
                buf == b.buffer && *offset == b.offset && *size == b.size
            }
            (Res::View(view), wgpu::BindingResource::TextureView(v)) => view == *v,
            (Res::Sampler(sampler), wgpu::BindingResource::Sampler(s)) => sampler == *s,
            _ => false,
        }
    }
}

struct CachedGroup {
    layout: wgpu::BindGroupLayout,
    entries: Vec<(u32, Res)>,
    group: wgpu::BindGroup,
    last_used: u64,
}

impl CachedGroup {
    fn matches(
        &self,
        layout: &wgpu::BindGroupLayout,
        entries: &[wgpu::BindGroupEntry<'_>],
    ) -> bool {
        self.layout == *layout
            && self.entries.len() == entries.len()
            && self
                .entries
                .iter()
                .zip(entries)
                .all(|((binding, res), e)| *binding == e.binding && res.is(&e.resource))
    }
}

/// Data [`Uploads::write`] recorded into a slot's buffer.
pub(super) struct Uploaded {
    buffer: wgpu::Buffer,
    size: u64,
}

impl Uploaded {
    /// A buffer of its own, outside the slots.
    pub(super) fn whole(buffer: wgpu::Buffer) -> Self {
        let size = buffer.size();
        Self { buffer, size }
    }

    pub(super) fn slice(&self) -> wgpu::BufferSlice<'_> {
        self.buffer.slice(..self.size)
    }

    pub(super) fn binding(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.buffer,
            offset: 0,
            size: NonZeroU64::new(self.size),
        })
    }
}

/// See the module docs.
pub(super) struct Uploads {
    device: wgpu::Device,
    belt: wgpu::util::StagingBelt,
    /// Whether the belt holds writes that `finish` has not closed yet.
    pending: bool,
    buffers: [Option<wgpu::Buffer>; Slot::COUNT],
    groups: Vec<CachedGroup>,
    frame: u64,
    /// Buffers and bind groups created so far.
    created: u64,
}

impl Uploads {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            device: device.clone(),
            belt: wgpu::util::StagingBelt::new(device.clone(), CHUNK_SIZE),
            pending: false,
            buffers: Default::default(),
            groups: Vec::new(),
            frame: 0,
            created: 0,
        }
    }

    /// The slot's buffer, at least `size` bytes large. A larger one replaces it (bind groups over the old one
    /// age out of the cache).
    fn buffer(&mut self, slot: Slot, size: u64) -> &wgpu::Buffer {
        let b = &mut self.buffers[slot as usize];
        if b.as_ref().is_none_or(|b| b.size() < size) {
            self.created += 1;
            *b = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("frame upload"),
                // vertex slots grow with the mesh and the waves; doubling keeps that to a few times
                size: size.max(256).next_power_of_two(),
                usage: slot.usage(),
                mapped_at_creation: false,
            }));
        }
        b.as_ref().expect("just created")
    }

    /// Record a copy of `data` into the slot's buffer: what the next pass recorded into `encoder` reads. An empty
    /// `data` yields 16 bytes of whatever the slot holds (bindings and slices cannot be empty).
    pub(super) fn write<T: bytemuck::Pod>(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        slot: Slot,
        data: &[T],
    ) -> Uploaded {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let Some(size) = NonZeroU64::new(bytes.len() as u64) else {
            let buffer = self.buffer(slot, 16).clone();
            return Uploaded { buffer, size: 16 };
        };
        let buffer = self.buffer(slot, size.get()).clone();
        let align = NonZeroU64::new(wgpu::COPY_BUFFER_ALIGNMENT).expect("constant");
        let slice = self.belt.allocate(size, align);
        // a lost device maps nothing: the frame draws stale data and the host rebuilds the renderer
        if let Ok(mut view) = slice.get_mapped_range_mut() {
            view.copy_from_slice(bytes);
            encoder.copy_buffer_to_buffer(slice.buffer(), slice.offset(), &buffer, 0, size.get());
        }
        self.pending = true;
        Uploaded {
            buffer,
            size: size.get(),
        }
    }

    /// Stage `data` for a texture copy: the staging buffer and the offset of `data` in it, aligned for
    /// `copy_buffer_to_texture`.
    pub(super) fn stage<T: bytemuck::Pod>(&mut self, data: &[T]) -> (wgpu::Buffer, u64) {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let size = NonZeroU64::new(bytes.len() as u64).unwrap_or(NonZeroU64::MIN.saturating_add(3));
        let align = NonZeroU64::new(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT.into()).expect("constant");
        let slice = self.belt.allocate(size, align);
        let (buffer, offset) = (slice.buffer().clone(), slice.offset());
        if let Ok(mut view) = slice.get_mapped_range_mut() {
            view.slice(..bytes.len()).copy_from_slice(bytes);
        }
        self.pending = true;
        (buffer, offset)
    }

    /// A bind group over `entries`, from the cache when the same resources were bound in the last few frames.
    pub(super) fn bind_group(
        &mut self,
        label: &str,
        layout: &wgpu::BindGroupLayout,
        entries: &[wgpu::BindGroupEntry<'_>],
    ) -> wgpu::BindGroup {
        let frame = self.frame;
        if let Some(c) = self.groups.iter_mut().find(|c| c.matches(layout, entries)) {
            c.last_used = frame;
            return c.group.clone();
        }
        self.created += 1;
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries,
        });
        let keyed: Vec<(u32, Res)> = entries
            .iter()
            .map(|e| (e.binding, Res::of(&e.resource)))
            .collect();
        if !keyed.iter().any(|(_, r)| matches!(r, Res::Other)) {
            self.groups.push(CachedGroup {
                layout: layout.clone(),
                entries: keyed,
                group: group.clone(),
                last_used: frame,
            });
        }
        group
    }

    /// Close the frame recorded into `encoder`: its staging chunks are unmapped (the host may submit now) and
    /// return for reuse once the GPU has run it; bind groups unused for [`KEEP_FRAMES`] frames are dropped.
    pub(super) fn finish(&mut self, encoder: &wgpu::CommandEncoder) {
        if self.pending {
            self.belt.finish_and_recall_on_submit(encoder);
            self.pending = false;
        }
        let frame = self.frame;
        self.groups
            .retain(|c| frame.saturating_sub(c.last_used) < KEEP_FRAMES);
        self.frame += 1;
    }

    /// Buffers and bind groups created so far: constant once a steady run of frames is under way.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) fn created(&self) -> u64 {
        self.created
    }

    /// Drop every cached bind group, e.g. when the images they bind are replaced.
    pub(super) fn forget_groups(&mut self) {
        self.groups.clear();
    }
}
