// SPDX-FileCopyrightText: 2026 Gianluca Boiano
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The GPU stroke rasteriser (`Kind::Stroke`, `shaders::STROKE_SRC`) against the CPU reference
//! (`stroke::raster_segments`, every lit pixel a 1-px point), and the chunked upload of oversized batches.

use super::*;
use crate::rng::Rng;

fn renderer(device: &wgpu::Device, queue: &wgpu::Queue, w: u32, h: u32) -> Renderer {
    let cfg = RenderConfig {
        width: w,
        height: h,
        mesh: [16, 12],
        ..RenderConfig::default()
    };
    Renderer::new(device, queue, cfg).unwrap()
}

/// `batch` drawn over a grey image, read back.
fn draw(r: &Renderer, batch: &Batch) -> Vec<u8> {
    let mut enc = r.device.create_command_encoder(&Default::default());
    let grey = wgpu::Color {
        r: 0.25,
        g: 0.5,
        b: 0.75,
        a: 1.0,
    };
    r.run_batch(
        &mut enc,
        batch,
        &r.main[0].view,
        wgpu::LoadOp::Clear(grey),
        None,
        None,
        "stroke test",
    );
    r.uploads.borrow_mut().finish(&enc);
    r.queue.submit(Some(enc.finish()));
    r.read_texture(&r.main[0]).unwrap().2
}

fn vert(pos: [f32; 2], color: [f32; 4]) -> WfVertex {
    WfVertex { pos, color }
}

/// Segments that exercise every branch of both rules: random lines inside the frame, end points and slopes on the
/// 1/256 grid's ties (pixel centres, pixel edges, 45 degrees, axis-parallel), lines far beyond the guard band (clipped,
/// reversed for smooth lines), constant and interpolated colours (with alpha, so overlaps show the blend order).
fn segments(rng: &mut Rng, w: u32, h: u32) -> Vec<WfVertex> {
    let (wf, hf) = (w as f32, h as f32);
    let px = |x: f32, y: f32| [x / wf * 2.0 - 1.0, 1.0 - y / hf * 2.0];
    let col = |rng: &mut Rng| [rng.frand(), rng.frand(), rng.frand(), rng.frand()];
    let mut v = Vec::new();
    for k in 0..1200 {
        let c0 = col(rng);
        let c1 = if k % 3 == 0 { c0 } else { col(rng) };
        let (a, b) = match k % 6 {
            // anywhere in (and a little beyond) the frame
            0 | 1 => (
                px(
                    rng.frand() * 1.2 * wf - 0.1 * wf,
                    rng.frand() * 1.2 * hf - 0.1 * hf,
                ),
                px(
                    rng.frand() * 1.2 * wf - 0.1 * wf,
                    rng.frand() * 1.2 * hf - 0.1 * hf,
                ),
            ),
            // short, on quarter / half pixel positions: centre, edge and diamond-boundary ties
            2 => {
                let q = |rng: &mut Rng, n: f32| (rng.below((n * 4.0) as u32) as f32) * 0.25;
                let (x, y) = (q(rng, wf), q(rng, hf));
                let (dx, dy) = (q(rng, 8.0) - 4.0, q(rng, 8.0) - 4.0);
                (px(x, y), px(x + dx, y + dy))
            }
            // axis-parallel and 45 degree lines on integer / half-integer coordinates
            3 => {
                let x = rng.below(w * 2) as f32 * 0.5;
                let y = rng.below(h * 2) as f32 * 0.5;
                let l = rng.below(80) as f32 * 0.5 - 20.0;
                match rng.below(4) {
                    0 => (px(x, y), px(x + l, y)),
                    1 => (px(x, y), px(x, y + l)),
                    2 => (px(x, y), px(x + l, y + l)),
                    _ => (px(x, y), px(x + l, y - l)),
                }
            }
            // one end in the frame, the other up to 1e7 px away: clipped to the guard band
            4 => {
                let a = px(rng.frand() * wf, rng.frand() * hf);
                let s = [1.0e2, 1.0e4, 1.0e6][rng.below(3) as usize];
                let b = [
                    a[0] + (rng.frand() - 0.5) * s,
                    a[1] + (rng.frand() - 0.5) * s,
                ];
                if rng.below(2) == 0 { (a, b) } else { (b, a) }
            }
            // crossing the whole frame from far outside on both ends
            _ => (
                [-3.0e3 * rng.frand() - 1.0, rng.frand() * 2.0 - 1.0],
                [3.0e3 * rng.frand() + 1.0, rng.frand() * 2.0 - 1.0],
            ),
        };
        v.push(vert(a, c0));
        v.push(vert(b, c1));
    }
    v
}

/// Regression for the per-lit-pixel cost of `StrokeRaster::Emulated` (one point vertex per pixel: 1.8 M vertices and
/// 62 ms per frame for 2925 long motion vectors at 1280x720, an invalid buffer at 7680x1440): the per-segment GPU
/// rasteriser must light exactly the pixels of the CPU reference, with the same colours, in the same blend order.
#[test]
fn gpu_strokes_match_the_cpu_reference() {
    let (device, queue) = lactea_testutil::gpu_or_skip!();
    let mut rng = Rng::new(0x5eed_1e55);
    for (w, h) in [(320u32, 180u32), (257, 131)] {
        let r = renderer(&device, &queue, w, h);
        for rule in [LineRule::Strip, LineRule::Diamond] {
            let segs = segments(&mut rng, w, h);
            let mut cpu = Batch::default();
            cpu.flat_extend(Prim::Point, Blend::SrcAlpha, |out| {
                stroke::raster_segments(&segs, w, h, rule, out);
            });
            let mut gpu = Batch::default();
            gpu.segments(
                StrokeRaster::Emulated,
                rule,
                Blend::SrcAlpha,
                w as f32,
                h as f32,
                &segs,
            );
            assert!(gpu.wf.is_empty() && !gpu.strokes.is_empty());
            let (a, b) = (draw(&r, &cpu), draw(&r, &gpu));
            let differ = a
                .chunks_exact(4)
                .zip(b.chunks_exact(4))
                .filter(|(p, q)| p != q)
                .count();
            assert!(
                cpu.wf.len() > 20_000,
                "{rule:?} {w}x{h}: {} px",
                cpu.wf.len()
            );
            assert_eq!(differ, 0, "{rule:?} {w}x{h}: {differ} pixels differ");
        }
    }
}

/// Every primitive of a draw is drawn once, in order, from the chunk it starts in, and lies wholly inside it.
#[test]
fn chunk_pieces_cover_each_primitive_once() {
    for stride in [6u64, 7, 10, 64] {
        for unit in [1u32, 2, 3] {
            for (start, count) in [(0u32, 0u32), (0, 1), (5, 13), (11, 60), (3, 200), (1, 5)] {
                let mut next = u64::from(start);
                for (k, first, n) in chunk_pieces(start, count, unit, stride) {
                    let g = k as u64 * stride + u64::from(first);
                    assert_eq!(g, next, "order / gaps");
                    assert!(n > 0 && n % unit == 0);
                    assert!(u64::from(first) < stride, "starts in its chunk");
                    assert!(
                        u64::from(first + n) <= stride + CHUNK_OVERLAP,
                        "ends in its chunk"
                    );
                    next = g + u64::from(n);
                }
                let whole = u64::from(count / unit * unit);
                assert_eq!(next, u64::from(start) + whole);
            }
        }
    }
}

/// Regression for the panic on a frame whose flat vertex data exceeded `max_buffer_size` (7680x1440, 1.8 M
/// motion-vector pixels: "Buffer with 'wf' label is invalid"): oversized batches are split over several buffers and
/// draw the same image.
#[test]
fn batches_beyond_the_buffer_limit_are_split() {
    let (device, queue) = lactea_testutil::gpu_or_skip!();
    let (w, h) = (160u32, 90u32);
    let mut r = renderer(&device, &queue, w, h);
    let mut rng = Rng::new(7);
    let segs = segments(&mut rng, w, h);
    let mut b = Batch::default();
    // points, lines, triangles and stroke instances, each run longer than a chunk
    b.flat_extend(Prim::Point, Blend::SrcAlpha, |out| {
        stroke::raster_segments(&segs[..400], w, h, LineRule::Strip, out);
    });
    b.segments(
        StrokeRaster::Emulated,
        LineRule::Diamond,
        Blend::SrcAlpha,
        w as f32,
        h as f32,
        &segs,
    );
    b.segments(
        StrokeRaster::Native,
        LineRule::Strip,
        Blend::Add,
        w as f32,
        h as f32,
        &segs[..300],
    );
    b.segments(
        StrokeRaster::Quads,
        LineRule::Strip,
        Blend::SrcAlpha,
        w as f32,
        h as f32,
        &segs[..301],
    );
    let whole = draw(&r, &b);
    // 7 * 24 bytes: chunks of 12 vertices (6 + overlap) / 6 stroke instances, so every run straddles chunks
    r.max_buffer_bytes = 7 * 24;
    let split = draw(&r, &b);
    assert!(whole == split, "split batch draws a different image");
}

/// The pixels of `segs` from the GPU rasteriser and from the CPU reference (points through the flat shader), both
/// written unblended into an `Rgba32Float` target, so the colours compare bit for bit.
fn draw_f32(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    w: u32,
    h: u32,
    segs: &[WfVertex],
    rule: LineRule,
) -> [Vec<u32>; 2] {
    let fmt = wgpu::TextureFormat::Rgba32Float;
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("f32 target"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: fmt,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&Default::default());
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    let pipe = |src: &str, buffer: wgpu::VertexBufferLayout<'static>, topology| {
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &sm,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(buffer)],
            },
            primitive: wgpu::PrimitiveState {
                topology,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &sm,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: fmt,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let stroke_pipe = pipe(
        shaders::STROKE_SRC,
        stroke_layout(),
        wgpu::PrimitiveTopology::TriangleList,
    );
    let point_pipe = pipe(
        shaders::FLAT_SRC,
        wf_layout(),
        wgpu::PrimitiveTopology::PointList,
    );
    let mut inst = Vec::new();
    stroke::segment_instances(segs, w, h, rule, &mut inst);
    let mut pts = Vec::new();
    stroke::raster_segments(segs, w, h, rule, &mut pts);
    let bpr = w * 16;
    assert_eq!(bpr % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
    let mut out = [Vec::new(), Vec::new()];
    for (k, o) in out.iter_mut().enumerate() {
        let mut enc = device.create_command_encoder(&Default::default());
        let vb = buffer_init(
            device,
            "f32 test",
            &if k == 0 {
                bytemuck::cast_slice::<StrokeSeg, u8>(&inst).to_vec()
            } else {
                bytemuck::cast_slice::<WfVertex, u8>(&pts).to_vec()
            },
            wgpu::BufferUsages::VERTEX,
        );
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_vertex_buffer(0, vb.slice(..));
            if k == 0 {
                pass.set_pipeline(&stroke_pipe);
                pass.draw(0..24, 0..inst.len() as u32);
            } else {
                pass.set_pipeline(&point_pipe);
                pass.draw(0..pts.len() as u32, 0..1);
            }
        }
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(bpr * h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(enc.finish()));
        buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        *o = bytemuck::pod_collect_to_vec(&buf.slice(..).get_mapped_range().unwrap()[..]);
    }
    out
}

/// Interpolated stroke colours equal the CPU's f32 values bit for bit (an 8-bit target hides most ulp errors until a
/// blend lands on a rounding boundary).
#[test]
fn gpu_stroke_colours_are_bit_identical() {
    let (device, queue) = lactea_testutil::gpu_or_skip!();
    let (w, h) = (64u32, 48u32);
    let mut rng = Rng::new(3);
    for rule in [LineRule::Strip, LineRule::Diamond] {
        // one segment per draw keeps every pixel's writer unique: no ordering question in an unblended target
        let mut differ = 0;
        let mut lit = 0;
        for _ in 0..200 {
            let segs = segments(&mut rng, w, h);
            let one = &segs[2..4]; // index 1 of `segments`: random, interpolated colours
            let [g, c] = draw_f32(&device, &queue, w, h, one, rule);
            lit += c.chunks_exact(4).filter(|p| p[3] != 0).count();
            differ += g
                .chunks_exact(4)
                .zip(c.chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count();
        }
        assert!(lit > 1000, "{rule:?}: {lit}");
        assert_eq!(differ, 0, "{rule:?}: {differ} of {lit} pixels differ");
    }
    // many pixels: one long interpolated segment per row (rows do not overlap)
    let (w, h) = (640u32, 360u32);
    let px = |x: f32, y: f32| [x / w as f32 * 2.0 - 1.0, 1.0 - y / h as f32 * 2.0];
    let col = |rng: &mut Rng| [rng.frand(), rng.frand(), rng.frand(), rng.frand()];
    let mut segs = Vec::new();
    for y in 0..h {
        let y = y as f32 + 0.25 + 0.5 * rng.frand();
        segs.push(vert(px(0.3, y), col(&mut rng)));
        segs.push(vert(px(w as f32 - 0.3, y), col(&mut rng)));
    }
    let [g, c] = draw_f32(&device, &queue, w, h, &segs, LineRule::Strip);
    assert!(g == c, "row segments: colours differ");
}

/// Regression: AMD RDNA (RADV) blends a 2x2 pixel quad of one primitive as a unit, so a near-opaque pixel
/// (alpha >= 1 - 3 * 2^-11) next to a less opaque one of the same triangle blends differently from the same pixel
/// drawn as a lone point (1 in ~10^4 near-opaque pixels of interpolated-alpha waves were off by one). Each stroke
/// quad is therefore drawn once per pixel parity class, lighting at most one pixel per 2x2 quad, like the points.
#[test]
fn gpu_strokes_blend_like_single_pixel_points() {
    let (device, queue) = lactea_testutil::gpu_or_skip!();
    let (w, h) = (640u32, 360u32);
    let r = renderer(&device, &queue, w, h);
    let px = |x: f32, y: f32| [x / w as f32 * 2.0 - 1.0, 1.0 - y / h as f32 * 2.0];
    let mut rng = Rng::new(11);
    let mut differ = 0;
    for _ in 0..4 {
        // one horizontal segment per row, alpha interpolated between near-opaque values
        let mut segs = Vec::new();
        for y in 0..h {
            let c0 = [
                rng.frand(),
                rng.frand(),
                rng.frand(),
                0.995 + 0.005 * rng.frand(),
            ];
            let mut c1 = c0;
            c1[3] = 0.995 + 0.005 * rng.frand();
            segs.push(vert(px(0.3, y as f32 + 0.5), c0));
            segs.push(vert(px(w as f32 - 0.3, y as f32 + 0.5), c1));
        }
        let mut cpu = Batch::default();
        cpu.flat_extend(Prim::Point, Blend::SrcAlpha, |out| {
            stroke::raster_segments(&segs, w, h, LineRule::Strip, out);
        });
        let mut gpu = Batch::default();
        gpu.segments(
            StrokeRaster::Emulated,
            LineRule::Strip,
            Blend::SrcAlpha,
            w as f32,
            h as f32,
            &segs,
        );
        let (a, b) = (draw(&r, &cpu), draw(&r, &gpu));
        differ += a
            .chunks_exact(4)
            .zip(b.chunks_exact(4))
            .filter(|(p, q)| p != q)
            .count();
    }
    assert_eq!(differ, 0, "{differ} pixels differ");
}
