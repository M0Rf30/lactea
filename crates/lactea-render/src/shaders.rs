// SPDX-FileCopyrightText: 2026 Gianluca Boiano
// SPDX-FileCopyrightText: 2005-2013 Nullsoft, Inc.
// SPDX-License-Identifier: (MIT OR Apache-2.0) AND BSD-3-Clause

//! Built-in WGSL: fixed-function replacements, blur passes, final blit, and the vertex shader
//! shared with user warp / composite shaders.

/// A GLSL-style full-screen triangle for modules that draw one without vertex buffers: WGSL `fullscreen_tri(vi)`
/// gives the clip-space corner of vertex `vi` (0..3). Expands to a string literal so it can be `concat!`ed.
macro_rules! fullscreen_tri_fn {
    () => {
        r#"
fn fullscreen_tri(vi: u32) -> vec2<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return p[vi];
}
"#
    };
}
pub(crate) use fullscreen_tri_fn;

/// Vertex shader for every `MeshVertex` pass (warp, composite, textured fills). Output layout
/// matches `lactea_abi::WGSL_COMMON`'s `VsOut` (locations 0..2 + position).
pub fn mesh_vs() -> String {
    mesh_vs_src(String::new(), String::new())
}

/// The mesh vertex stage: `members` / `stmts` add the fold varyings (see [`fold_members`], [`fold_stmts`]).
fn mesh_vs_src(members: String, stmts: String) -> String {
    format!(
        r#"
struct VOut {{
    @builtin(position) position: vec4<f32>,
    @location(0) diffuse: vec4<f32>,
    @location(1) uv: vec4<f32>,
    @location(2) rad_ang: vec2<f32>,
{members}}};
@vertex
fn vs_main(@location(0) pos: vec2<f32>, @location(1) diffuse: vec4<f32>,
           @location(2) uv: vec4<f32>, @location(3) rad_ang: vec2<f32>) -> VOut {{
    var o: VOut;
    o.position = vec4<f32>(pos, 0.0, 1.0);
    o.diffuse = diffuse;
    o.uv = uv;
    o.rad_ang = rad_ang;
{stmts}    return o;
}}
"#
    )
}

/// projectM's warp vertex shader (`PresetWarpVertexShaderGlsl330.vert`), statement for statement, so the GPU's own
/// `pow` / `sin` / `cos` and its multiply-add fusion produce the same UVs as projectM's GL driver.
/// `group` is the bind group of [`WarpVsUniforms`]. Output layout = [`mesh_vs`] (`VsOut`).
pub fn warp_vs(group: u32) -> String {
    warp_vs_src(group, false, 0)
}

/// The same vertex stage, but every vertex is drawn as a point into texel `(i % (gx+1), i / (gx+1))` of a
/// `(gx+1) x (gy+1)` target (`wu.diffuse.xy` = `(gx+1, gy+1)`), with the fragment stage `fs_probe` writing
/// `uv.xy`: reads the GPU's own per-vertex UVs back (what projectM's `RG16F` UV map interpolates).
pub fn warp_uv_readback(group: u32) -> String {
    warp_vs_src(group, true, 0)
}

/// `lactea_abi::WGSL_COMMON` followed by every fold function: the declarations a fold vertex stage shares with the
/// user fragment shader (`mu` / `mx` / `pu`, `fold_k`).
fn fold_prelude(folds: &[String]) -> String {
    let mut s = String::from(lactea_abi::WGSL_COMMON);
    for f in folds {
        s.push('\n');
        s.push_str(f);
    }
    s.push('\n');
    s
}

/// `@location(3 + j) fold{j}: vec4<f32>,` members of a vertex output struct, `ceil(n / 4)` of them.
fn fold_members(n: usize) -> String {
    (0..n.div_ceil(4))
        .map(|j| format!("    @location({}) fold{j}: vec4<f32>,\n", 3 + j))
        .collect()
}

/// Statements filling `o.fold{j}` from `o.uv`, `o.rad_ang`, `o.diffuse`: component `k % 4` of `fold{k / 4}` is
/// `fold_k(..)`, the unused components of the last vec4 are 0.
fn fold_stmts(n: usize) -> String {
    let mut s = String::new();
    for j in 0..n.div_ceil(4) {
        let comps: Vec<String> = (0..4)
            .map(|c| {
                let k = 4 * j + c;
                if k < n {
                    format!("fold_{k}(o.uv, o.rad_ang, o.diffuse)")
                } else {
                    "0.0".into()
                }
            })
            .collect();
        s.push_str(&format!(
            "    o.fold{j} = vec4<f32>({});\n",
            comps.join(", ")
        ));
    }
    s
}

/// [`mesh_vs`] plus the fold varyings: module text = `WGSL_COMMON`, the fold functions and a vertex stage with the
/// same attributes, entry name and varyings 0..2 whose output also carries `fold{j}` (locations `3 + j`).
pub fn mesh_vs_folds(folds: &[String]) -> String {
    format!(
        "{}{}",
        fold_prelude(folds),
        mesh_vs_src(fold_members(folds.len()), fold_stmts(folds.len()))
    )
}

/// [`warp_vs`] plus the fold varyings (see [`mesh_vs_folds`]); the warp math is the same text. `group` must not be
/// 0 or 1, which `WGSL_COMMON` uses.
pub fn warp_vs_folds(group: u32, folds: &[String]) -> String {
    format!(
        "{}{}",
        fold_prelude(folds),
        warp_vs_src(group, false, folds.len())
    )
}

/// `n_folds` extra `fold{j}` outputs (see [`warp_vs_folds`]); the module must then declare the fold functions.
fn warp_vs_src(group: u32, probe: bool, n_folds: usize) -> String {
    let (vid_param, position) = if probe {
        (
            ", @builtin(vertex_index) vid: u32",
            "let gw = u32(wu.diffuse.x);\n    \
             o.position = vec4<f32>((f32(vid % gw) + 0.5) / wu.diffuse.x * 2.0 - 1.0, \
             1.0 - (f32(vid / gw) + 0.5) / wu.diffuse.y * 2.0, 0.0, 1.0);",
        )
    } else {
        (
            "",
            "// glm::ortho(-1, 1, 1, -1): y is flipped\n    o.position = vec4<f32>(pos.x, -pos.y, 0.0, 1.0);",
        )
    };
    let fs = if probe {
        r#"
@fragment
fn fs_probe(in: VOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.uv.xy, 0.0, 0.0);
}
"#
    } else {
        ""
    };
    format!(
        r#"
struct WarpVsUniforms {{
    aspect: vec4<f32>,     // aspectX, aspectY, invAspectX, invAspectY
    timing: vec4<f32>,     // warpTime, warpScaleInverse, texelOffset.x, texelOffset.y
    factors: vec4<f32>,    // warpFactors
    diffuse: vec4<f32>,    // frag_COLOR (decay or 1)
}};
@group({group}) @binding(0) var<uniform> wu: WarpVsUniforms;

struct VOut {{
    @builtin(position) position: vec4<f32>,
    @location(0) diffuse: vec4<f32>,
    @location(1) uv: vec4<f32>,
    @location(2) rad_ang: vec2<f32>,
{members}}};

@vertex
fn vs_main(@location(0) pos: vec2<f32>, @location(1) rad_ang: vec2<f32>, @location(2) transforms: vec4<f32>,
           @location(3) warp_center: vec2<f32>, @location(4) warp_distance: vec2<f32>,
           @location(5) stretch: vec2<f32>{vid_param}) -> VOut {{
    let radius = rad_ang.x;
    let zoom = transforms.x;
    let zoom_exp = transforms.y;
    let rot = transforms.z;
    let warp = transforms.w;
    let aspect_x = wu.aspect.x;
    let aspect_y = wu.aspect.y;
    let inv_aspect_x = wu.aspect.z;
    let inv_aspect_y = wu.aspect.w;
    let warp_time = wu.timing.x;
    let warp_scale_inverse = wu.timing.y;
    let texel_offset = wu.timing.zw;
    let wf = wu.factors;

    var o: VOut;
    {position}

    let zoom2 = pow(zoom, pow(zoom_exp, radius * 2.0 - 1.0));
    let zoom2_inverse = 1.0 / zoom2;

    var u = pos.x * aspect_x * 0.5 * zoom2_inverse + 0.5;
    var v = pos.y * aspect_y * 0.5 * zoom2_inverse + 0.5;

    let uv_original = vec2<f32>(pos.x * 0.5 + 0.5 + texel_offset.x,
                                pos.y * 0.5 + 0.5 + texel_offset.y);

    u = (u - warp_center.x) / stretch.x + warp_center.x;
    v = (v - warp_center.y) / stretch.y + warp_center.y;

    u += warp * 0.0035 * sin(warp_time * 0.333 + warp_scale_inverse * (pos.x * wf.x - pos.y * wf.w));
    v += warp * 0.0035 * cos(warp_time * 0.375 - warp_scale_inverse * (pos.x * wf.z + pos.y * wf.y));
    u += warp * 0.0035 * cos(warp_time * 0.753 - warp_scale_inverse * (pos.x * wf.y - pos.y * wf.z));
    v += warp * 0.0035 * sin(warp_time * 0.825 + warp_scale_inverse * (pos.x * wf.x + pos.y * wf.w));

    let u2 = u - warp_center.x;
    let v2 = v - warp_center.y;

    let cos_rotation = cos(rot);
    let sin_rotation = sin(rot);
    u = u2 * cos_rotation - v2 * sin_rotation + warp_center.x;
    v = u2 * sin_rotation + v2 * cos_rotation + warp_center.y;

    u -= warp_distance.x;
    v -= warp_distance.y;

    u = (u - 0.5) * inv_aspect_x + 0.5;
    v = (v - 0.5) * inv_aspect_y + 0.5;

    u += texel_offset.x;
    v += texel_offset.y;

    o.diffuse = wu.diffuse;
    o.uv = vec4<f32>(u, v, uv_original);
    o.rad_ang = rad_ang;
{stmts}    return o;
}}
{fs}"#,
        members = fold_members(n_folds),
        stmts = fold_stmts(n_folds),
    )
}

/// Fixed-function "texture modulate diffuse" (D3DTOP_MODULATE colour, alpha = diffuse alpha).
pub const TEX_MOD_FS: &str = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
struct FIn {
    @builtin(position) position: vec4<f32>,
    @location(0) diffuse: vec4<f32>,
    @location(1) uv: vec4<f32>,
    @location(2) rad_ang: vec2<f32>,
};
@fragment
fn fs_main(in: FIn) -> @location(0) vec4<f32> {
    let t = textureSample(tex, samp, in.uv.xy);
    return vec4<f32>(t.rgb * in.diffuse.rgb, in.diffuse.a);
}
// projectM (`TexturedDrawFragmentShader`): colour = diffuse * texel, alpha included.
@fragment
fn fs_main_ta(in: FIn) -> @location(0) vec4<f32> {
    return in.diffuse * textureSample(tex, samp, in.uv.xy);
}
"#;

/// Flat coloured geometry (`WFVERTEX`).
pub const FLAT_SRC: &str = r#"
struct VOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
};
@vertex
fn vs_main(@location(0) pos: vec2<f32>, @location(1) color: vec4<f32>) -> VOut {
    var o: VOut;
    o.position = vec4<f32>(pos, 0.0, 1.0);
    o.color = color;
    return o;
}
@fragment
fn fs_main(in: VOut) -> @location(0) vec4<f32> {
    return in.color;
}
"#;

/// GPU rasteriser of 1-px strokes (`StrokeRaster::Emulated`): one instance per `stroke::StrokeSeg`, a quad covering
/// every pixel whose centre is within half a pixel of the segment along its minor axis (plus half a pixel of slack),
/// whose fragment shader lights its pixel exactly when `stroke::raster_segments` would and gives it the same colour.
/// The quad is drawn four times (24 vertices per instance), each copy lighting one pixel parity class `(i & 1, j & 1)`:
/// AMD RDNA blends the covered pixels of one primitive in a 2x2 quad together, and a near-opaque pixel next to a less
/// opaque one then blends differently from the lone 1-px point of the CPU reference (`stroke_tests`).
///
/// The rules need products of up to 50 bits (end points up to 2^24 in 1/256 px), WGSL has 32-bit integers only:
/// they are evaluated on two's complement 64-bit integers built from `vec2<u32>` (`x` = low word). The colour is
/// `stroke::lerp_color`: `t` is the f64 quotient of two exact integers rounded to f32, reproduced by a bit-serial
/// division with f64 rounding then f32 rounding, and the product is kept out of an FMA (Rust does not contract).
pub const STROKE_SRC: &str = r#"
struct SOut {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) p: vec4<i32>,
    @location(1) @interpolate(flat) c0: vec4<f32>,
    @location(2) @interpolate(flat) c1: vec4<f32>,
    @location(3) @interpolate(flat) flags: u32,
    @location(4) @interpolate(flat) parity: u32,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vi: u32,
    @location(0) p: vec4<i32>,
    @location(1) c0: vec4<f32>,
    @location(2) c1: vec4<f32>,
    @location(3) size: vec2<u32>,
    @location(4) flags: u32,
) -> SOut {
    // four copies of the quad, one per pixel parity class; each is two triangles (0 1 2) (2 1 3) over the corners
    // 0 = (start, -), 1 = (end, -), 2 = (start, +), 3 = (end, +)
    let v = vi % 6u;
    let along = v == 1u || v == 4u || v == 5u;
    let side = select(-1.0, 1.0, v == 2u || v == 3u || v == 5u);
    let a = vec2<f32>(p.xy) / 256.0;
    let b = vec2<f32>(p.zw) / 256.0;
    let d = b - a;
    var q: vec2<f32>;
    // Lit pixel centres are within 1/2 px of the segment's extent on the major axis and within 1/2 px of the line on
    // the minor axis; the quad reaches 1 px further on both, so f32 rounding cannot drop one.
    if abs(d.x) >= abs(d.y) {
        let lo = select(a, b, b.x < a.x);
        let hi = select(b, a, b.x < a.x);
        let s = (hi.y - lo.y) / (hi.x - lo.x);
        let e = select(lo - vec2<f32>(1.0, s), hi + vec2<f32>(1.0, s), along);
        q = e + vec2<f32>(0.0, side);
    } else {
        let lo = select(a, b, b.y < a.y);
        let hi = select(b, a, b.y < a.y);
        let s = (hi.x - lo.x) / (hi.y - lo.y);
        let e = select(lo - vec2<f32>(s, 1.0), hi + vec2<f32>(s, 1.0), along);
        q = e + vec2<f32>(side, 0.0);
    }
    let sz = vec2<f32>(size);
    var o: SOut;
    o.position = vec4<f32>(q.x / sz.x * 2.0 - 1.0, 1.0 - q.y / sz.y * 2.0, 0.0, 1.0);
    o.p = p;
    o.c0 = c0;
    o.c1 = c1;
    o.flags = flags;
    o.parity = vi / 6u;
    return o;
}

// ---- two's complement 64-bit integers: vec2<u32>(low, high) ----

fn i64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}

fn i64_neg(a: vec2<u32>) -> vec2<u32> {
    let lo = ~a.x + 1u;
    return vec2<u32>(lo, ~a.y + select(0u, 1u, lo == 0u));
}

fn i64_is_neg(a: vec2<u32>) -> bool {
    return bitcast<i32>(a.y) < 0;
}

fn i64_abs(a: vec2<u32>) -> vec2<u32> {
    return select(a, i64_neg(a), i64_is_neg(a));
}

/// a < b, signed
fn i64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    let ah = bitcast<i32>(a.y);
    let bh = bitcast<i32>(b.y);
    return ah < bh || (ah == bh && a.x < b.x);
}

fn i64_eq(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.x == b.x && a.y == b.y;
}

/// Exact product of two unsigned 32-bit values.
fn u32_mul_wide(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = p01 + p10;
    let mid_carry = select(0u, 0x10000u, mid < p01);
    let lo = p00 + (mid << 16u);
    let hi = p11 + (mid >> 16u) + mid_carry + select(0u, 1u, lo < p00);
    return vec2<u32>(lo, hi);
}

/// Exact product of two i32 values with |v| < 2^31.
fn i64_mul(a: i32, b: i32) -> vec2<u32> {
    let m = u32_mul_wide(bitcast<u32>(abs(a)), bitcast<u32>(abs(b)));
    return select(m, i64_neg(m), (a < 0) != (b < 0));
}

// ---- unsigned 64-bit helpers of the division ----

fn u64_shl1(a: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x << 1u, (a.y << 1u) | (a.x >> 31u));
}

fn u64_ge(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y > b.y || (a.y == b.y && a.x >= b.x);
}

fn u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}

/// `(n as f64 / d as f64) as f32` for integers `0 < n < 2^52`, `0 < d < 2^50`: the quotient rounded to 53
/// significant bits (nearest even), then to 24 (nearest even), exactly like the CPU's double rounding.
fn quotient_f64_f32(n: vec2<u32>, d: vec2<u32>) -> f32 {
    var r = vec2<u32>(0u, 0u);
    var q = vec2<u32>(0u, 0u);
    var first = -1;
    var bits = 0u;
    // quotient bit `step` has weight 2^(51 - step); the first set one comes by step 101, 53 more follow
    for (var step = 0; step < 160; step++) {
        let k = 51 - step;
        var nb = 0u;
        if k >= 32 {
            nb = (n.y >> u32(k - 32)) & 1u;
        } else if k >= 0 {
            nb = (n.x >> u32(k)) & 1u;
        }
        r = u64_shl1(r);
        r.x = r.x | nb;
        var qb = 0u;
        if u64_ge(r, d) {
            r = u64_sub(r, d);
            qb = 1u;
        }
        if first < 0 && qb == 1u {
            first = step;
        }
        if first >= 0 {
            q = u64_shl1(q);
            q.x = q.x | qb;
            bits = bits + 1u;
            if bits == 54u {
                break;
            }
        }
    }
    // q: 54 significant bits, the last one is the round bit for 53; r != 0 is the sticky bit
    var m = vec2<u32>((q.x >> 1u) | (q.y << 31u), q.y >> 1u);
    if (q.x & 1u) == 1u && (r.x != 0u || r.y != 0u || (m.x & 1u) == 1u) {
        m = i64_add(m, vec2<u32>(1u, 0u));
    }
    // 53 -> 24 bits (m may be 2^53 after the carry: then the low 29 bits are zero)
    var m24 = (m.x >> 29u) | (m.y << 3u);
    let rest = m.x & 0x1fffffffu;
    if rest > 0x10000000u || (rest == 0x10000000u && (m24 & 1u) == 1u) {
        m24 = m24 + 1u;
    }
    return ldexp(f32(m24), 28 - first);
}

// ---- the rules of stroke.rs ----

/// `strip_segment`: does the non-smooth segment light pixel (i, j)?
fn strip_lit(x0: i32, y0: i32, x1: i32, y1: i32, i: i32, j: i32) -> bool {
    let dx = x1 - x0;
    let dy = y1 - y0;
    if abs(dx) >= abs(dy) {
        // column centre c in [lo, hi); row = floor(y(c) / 256), `ceil - 1` for a segment rising to the right.
        // With E = num - j * den = dx (y0 - 256 j) + dy (c - x0), sign-normalised by dx:
        // floor: 0 <= E < 256 |dx|, ceil - 1: 0 < E <= 256 |dx|.
        let c = i * 256 + 128;
        if c < min(x0, x1) || c >= max(x0, x1) {
            return false;
        }
        let rising = dy != 0 && (dx > 0) != (dy > 0);
        var e = i64_add(i64_mul(dx, y0 - 256 * j), i64_mul(dy, c - x0));
        if dx < 0 {
            e = i64_neg(e);
        }
        let den = i64_mul(256, abs(dx));
        if rising {
            return i64_lt(vec2<u32>(0u, 0u), e) && !i64_lt(den, e);
        }
        return !i64_is_neg(e) && i64_lt(e, den);
    }
    // row centre c in (lo, hi]; column = ceil(x(c) / 256) - 1: 0 < E <= 256 |dy| with
    // E = dy (x0 - 256 i) + dx (c - y0), sign-normalised by dy
    let c = j * 256 + 128;
    if c <= min(y0, y1) || c > max(y0, y1) {
        return false;
    }
    var e = i64_add(i64_mul(dy, x0 - 256 * i), i64_mul(dx, c - y0));
    if dy < 0 {
        e = i64_neg(e);
    }
    let den = i64_mul(256, abs(dy));
    return i64_lt(vec2<u32>(0u, 0u), e) && !i64_lt(den, e);
}

/// n1 / d1 < n2 / d2 for d1, d2 > 0
fn frac_lt(n1: i32, d1: i32, n2: i32, d2: i32) -> bool {
    return i64_lt(i64_mul(n1, d2), i64_mul(n2, d1));
}

/// `in_diamond`: the pixel's diamond with its closed boundary half (upper edges and the right tip).
fn in_diamond(ox: i32, oy: i32) -> bool {
    let d = abs(ox) + abs(oy);
    return d < 128 || (d == 128 && (oy < 0 || (oy == 0 && ox > 0)));
}

/// `diamond_lit`: does the smooth segment light pixel (i, j) under the diamond-exit rule?
fn diamond_lit(x0: i32, y0: i32, x1: i32, y1: i32, i: i32, j: i32) -> bool {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let ox = x0 - (i * 256 + 128);
    let oy = y0 - (j * 256 + 128);
    // closed-diamond constraints a t <= b (half planes s1 (x - cx) + s2 (y - cy) <= 128); t in lo..hi as fractions
    var has_lo = false;
    var lo_n = 0;
    var lo_d = 1;
    var has_hi = false;
    var hi_n = 0;
    var hi_d = 1;
    var edge = -1; // index of the half plane whose boundary line the segment lies on
    for (var k = 0; k < 4; k++) {
        let s1 = select(1, -1, k >= 2);
        let s2 = select(1, -1, k == 1 || k == 3);
        let a = s1 * dx + s2 * dy;
        let b = 128 - (s1 * ox + s2 * oy);
        if a == 0 {
            if b < 0 {
                return false;
            }
            if b == 0 {
                edge = k;
            }
        } else {
            let n = select(-b, b, a > 0);
            let d = abs(a);
            if a > 0 {
                if !has_hi || frac_lt(n, d, hi_n, hi_d) {
                    hi_n = n;
                    hi_d = d;
                    has_hi = true;
                }
            } else if !has_lo || frac_lt(lo_n, lo_d, n, d) {
                lo_n = n;
                lo_d = d;
                has_lo = true;
            }
        }
    }
    if !has_lo || !has_hi || frac_lt(hi_n, hi_d, lo_n, lo_d) {
        return false;
    }
    // closed intersection with [0, 1]
    var tlo_n = 0;
    var tlo_d = 1;
    if frac_lt(0, 1, lo_n, lo_d) {
        tlo_n = lo_n;
        tlo_d = lo_d;
    }
    var thi_n = 1;
    var thi_d = 1;
    if frac_lt(hi_n, hi_d, 1, 1) {
        thi_n = hi_n;
        thi_d = hi_d;
    }
    if frac_lt(thi_n, thi_d, tlo_n, tlo_d) {
        return false;
    }
    var intersects: bool;
    if edge >= 0 {
        // along the boundary: in D only on the closed upper edges, (1, -1) and (-1, -1)
        intersects = edge == 1 || edge == 3;
    } else if frac_lt(lo_n, lo_d, hi_n, hi_d) && frac_lt(0, 1, hi_n, hi_d) && frac_lt(lo_n, lo_d, 1, 1) {
        intersects = true;
    } else {
        // tangent: the touching point belongs to D only on the closed half
        let ex = i64_add(i64_mul(ox, tlo_d), i64_mul(tlo_n, dx));
        let ey = i64_add(i64_mul(oy, tlo_d), i64_mul(tlo_n, dy));
        let on_boundary = i64_eq(i64_add(i64_abs(ex), i64_abs(ey)), i64_mul(128, tlo_d));
        let ey_zero = ey.x == 0u && ey.y == 0u;
        intersects = on_boundary
            && (i64_is_neg(ey) || (ey_zero && i64_lt(vec2<u32>(0u, 0u), ex)));
    }
    return intersects && !in_diamond(x1 - (i * 256 + 128), y1 - (j * 256 + 128));
}

// experiment: round a value in [0, 1] to the nearest f16 (ties even), as f32
fn dbg_rte16(x: f32) -> f32 {
    if x < 6.103515625e-05 {
        // f16 subnormal range: multiples of 2^-24
        return round(x * 16777216.0) / 16777216.0;
    }
    let b = bitcast<u32>(x);
    let drop = 13u;
    let half = 1u << (drop - 1u);
    let rem = b & ((1u << drop) - 1u);
    var r = b & ~((1u << drop) - 1u);
    if rem > half || (rem == half && ((r >> drop) & 1u) == 1u) {
        r = r + (1u << drop);
    }
    return bitcast<f32>(r);
}

@fragment
fn fs_main(in: SOut) -> @location(0) vec4<f32> {
    let i = i32(floor(in.position.x));
    let j = i32(floor(in.position.y));
    if u32(i & 1) != (in.parity & 1u) || u32(j & 1) != (in.parity >> 1u) {
        discard;
    }
    let x0 = in.p.x;
    let y0 = in.p.y;
    let x1 = in.p.z;
    let y1 = in.p.w;
    var lit: bool;
    if (in.flags & 1u) != 0u {
        lit = diamond_lit(x0, y0, x1, y1, i, j);
    } else {
        lit = strip_lit(x0, y0, x1, y1, i, j);
    }
    if !lit {
        discard;
    }
    return seg_color(in, i, j);
}

fn seg_color(in: SOut, i: i32, j: i32) -> vec4<f32> {
    let x0 = in.p.x;
    let y0 = in.p.y;
    let x1 = in.p.z;
    let y1 = in.p.w;
    if (in.flags & 2u) != 0u {
        return in.c0;
    }
    // lerp_color: t = ((px - x0) dx + (py - y0) dy) / (dx^2 + dy^2), exact integers divided in f64, then f32
    let dx = x1 - x0;
    let dy = y1 - y0;
    let num = i64_add(i64_mul(i * 256 + 128 - x0, dx), i64_mul(j * 256 + 128 - y0, dy));
    let den = i64_add(i64_mul(dx, dx), i64_mul(dy, dy));
    var t = 0.0;
    if num.x != 0u || num.y != 0u {
        t = quotient_f64_f32(i64_abs(num), den);
        if i64_is_neg(num) {
            t = -t;
        }
    }
    // the flag word's top bit is always clear: OR-ing it in keeps the compiler from fusing the product into an FMA
    let opaque_zero = vec4<u32>(in.flags & 0x80000000u);
    let prod = bitcast<vec4<f32>>(bitcast<vec4<u32>>((in.c1 - in.c0) * t) | opaque_zero);
    let sum = bitcast<vec4<f32>>(bitcast<vec4<u32>>(in.c0 + prod) | opaque_zero);
    return clamp(sum, vec4<f32>(0.0), vec4<f32>(1.0));
}
"#;

/// Blur passes (milkdropfs.cpp `BlurPasses`, blur1_ps.fx / blur2_ps.fx). One uniform block:
/// `c0` = source texsize + inverse, `c1` = w1..w4, `c2` = d1..d4, `c3` = (scale, bias, w_div, source offset),
/// `c5` = (w1, w2, d1, d2), `c6` = (w_div, edge_darken_c1, c2, c3).
pub const BLUR_SRC: &str = concat!(
    fullscreen_tri_fn!(),
    r#"
struct BlurParams {
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
    c3: vec4<f32>,
    c5: vec4<f32>,
    c6: vec4<f32>,
};
@group(0) @binding(0) var<uniform> bp: BlurParams;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

struct VOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VOut {
    // full-screen triangle; uv.y = 0 at the top of the target
    let xy = fullscreen_tri(vi);
    var o: VOut;
    o.position = vec4<f32>(xy, 0.0, 1.0);
    o.uv = vec2<f32>(xy.x * 0.5 + 0.5, 0.5 - xy.y * 0.5);
    return o;
}

@fragment
fn fs_blur_h(in: VOut) -> @location(0) vec4<f32> {
    // LONG HORIZ. PASS 1 (blur1_ps.fx). "+ moves blur UP, LEFT by 1-pixel increments".
    // c3.w is the source offset in texels along y, its magnitude is the offset along x: 0 = none
    // (`CompatRules::blur_halfpixel_bias` off), +-1 = MD2's bias (sign: see `run_blur`).
    let uv2 = in.uv + bp.c0.zw * vec2<f32>(abs(bp.c3.w), bp.c3.w);
    let dx = bp.c0.z;
    var blur =
        (textureSampleLevel(tex, samp, uv2 + vec2<f32>( bp.c2.x * dx, 0.0), 0.0).xyz +
         textureSampleLevel(tex, samp, uv2 + vec2<f32>(-bp.c2.x * dx, 0.0), 0.0).xyz) * bp.c1.x +
        (textureSampleLevel(tex, samp, uv2 + vec2<f32>( bp.c2.y * dx, 0.0), 0.0).xyz +
         textureSampleLevel(tex, samp, uv2 + vec2<f32>(-bp.c2.y * dx, 0.0), 0.0).xyz) * bp.c1.y +
        (textureSampleLevel(tex, samp, uv2 + vec2<f32>( bp.c2.z * dx, 0.0), 0.0).xyz +
         textureSampleLevel(tex, samp, uv2 + vec2<f32>(-bp.c2.z * dx, 0.0), 0.0).xyz) * bp.c1.z +
        (textureSampleLevel(tex, samp, uv2 + vec2<f32>( bp.c2.w * dx, 0.0), 0.0).xyz +
         textureSampleLevel(tex, samp, uv2 + vec2<f32>(-bp.c2.w * dx, 0.0), 0.0).xyz) * bp.c1.w;
    blur = blur * bp.c3.z;
    blur = blur * bp.c3.x + bp.c3.y;
    return vec4<f32>(blur, 1.0);
}

@fragment
fn fs_blur_v(in: VOut) -> @location(0) vec4<f32> {
    // SHORT VERTICAL PASS 2 (blur2_ps.fx)
    let uv2 = in.uv;
    let dy = bp.c0.w;
    var blur =
        (textureSampleLevel(tex, samp, uv2 + vec2<f32>(0.0,  bp.c5.z * dy), 0.0).xyz +
         textureSampleLevel(tex, samp, uv2 + vec2<f32>(0.0, -bp.c5.z * dy), 0.0).xyz) * bp.c5.x +
        (textureSampleLevel(tex, samp, uv2 + vec2<f32>(0.0,  bp.c5.w * dy), 0.0).xyz +
         textureSampleLevel(tex, samp, uv2 + vec2<f32>(0.0, -bp.c5.w * dy), 0.0).xyz) * bp.c5.y;
    blur = blur * bp.c6.x;
    // tone it down at the edges (only on the 1st vertical pass)
    var t = min(min(in.uv.x, in.uv.y), 1.0 - max(in.uv.x, in.uv.y));
    t = sqrt(t);
    t = bp.c6.y + bp.c6.z * clamp(t * bp.c6.w, 0.0, 1.0);
    blur = blur * t;
    return vec4<f32>(blur, 1.0);
}
"#
);

/// Final blit of the internal Rgba8Unorm image to the host target. Nearest `textureLoad`, so
/// equal sizes copy bit-exactly; for `*Srgb` targets the value is sRGB-decoded first so the
/// hardware's linear->sRGB encode stores the original bytes.
pub const BLIT_SRC: &str = concat!(
    fullscreen_tri_fn!(),
    r#"
struct BlitParams {
    // x,y = src size, z,w = dst size
    sizes: vec4<f32>,
    // x = 1 when the target is an sRGB format
    flags: vec4<f32>,
};
@group(0) @binding(0) var<uniform> bp: BlitParams;
@group(0) @binding(1) var tex: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(fullscreen_tri(vi), 0.0, 1.0);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let src = vec2<i32>(floor(pos.xy * bp.sizes.xy / bp.sizes.zw));
    let c = textureLoad(tex, clamp(src, vec2<i32>(0), vec2<i32>(bp.sizes.xy) - vec2<i32>(1)), 0);
    var rgb = c.rgb;
    if (bp.flags.x > 0.5) {
        rgb = srgb_to_linear(rgb);
    }
    return vec4<f32>(rgb, 1.0);
}

// Bilinear resample for sizes that differ (`textureLoad` x4: the source may not be filterable). `flags.y` > 0.5 keeps
// the source alpha (a feedback image), otherwise the output is opaque.
@fragment
fn fs_linear(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let hi = vec2<i32>(bp.sizes.xy) - vec2<i32>(1);
    let p = pos.xy * bp.sizes.xy / bp.sizes.zw - vec2<f32>(0.5);
    let p0 = floor(p);
    let f = p - p0;
    let i0 = vec2<i32>(p0);
    let a = textureLoad(tex, clamp(i0, vec2<i32>(0), hi), 0);
    let b = textureLoad(tex, clamp(i0 + vec2<i32>(1, 0), vec2<i32>(0), hi), 0);
    let c = textureLoad(tex, clamp(i0 + vec2<i32>(0, 1), vec2<i32>(0), hi), 0);
    let d = textureLoad(tex, clamp(i0 + vec2<i32>(1, 1), vec2<i32>(0), hi), 0);
    let m = mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
    var rgb = m.rgb;
    if (bp.flags.x > 0.5) {
        rgb = srgb_to_linear(rgb);
    }
    return vec4<f32>(rgb, select(1.0, m.a, bp.flags.y > 0.5));
}
"#
);

/// Flash limiter: moves the previously shown frame towards the new one by at most `step.x` per colour channel
/// (`textureLoad` of both, same size). Alpha is opaque.
pub const FLASH_LIMIT_SRC: &str = concat!(
    fullscreen_tri_fn!(),
    r#"
struct LimitParams {
    // x = largest change of one channel for this frame
    step: vec4<f32>,
};
@group(0) @binding(0) var<uniform> lp: LimitParams;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var prev: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(fullscreen_tri(vi), 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let xy = vec2<i32>(pos.xy);
    let want = textureLoad(src, xy, 0).rgb;
    let shown = textureLoad(prev, xy, 0).rgb;
    let d = clamp(want - shown, vec3<f32>(-lp.step.x), vec3<f32>(lp.step.x));
    return vec4<f32>(shown + d, 1.0);
}
"#
);
