//! `decompile_d3d9_ps`: Direct3D 9 pixel-shader bytecode back to preset shader text. Programs are assembled by hand
//! here (token encoding of the D3D9 driver DDK, `d3d9types.h`), so no compiled shader from anywhere is needed.
mod common;

use common::gpu::Gpu;
use common::*;
use lactea_abi::*;
use lactea_hlsl::*;

// ---------------------------------------------------------------- a tiny assembler

const TEMP: u32 = 0;
const INPUT: u32 = 1;
const CONST: u32 = 2;
const CONSTINT: u32 = 7;
const COLOROUT: u32 = 8;
const SAMPLER: u32 = 10;

const NEG: u32 = 1;
const ABS: u32 = 11;

fn ty_bits(ty: u32) -> u32 {
    ((ty & 7) << 28) | (((ty >> 3) & 3) << 11)
}

fn dst(ty: u32, n: u32, mask: &str) -> u32 {
    let m = mask
        .chars()
        .map(|c| 1 << "xyzw".find(c).unwrap())
        .fold(0, |a, b| a | b);
    0x8000_0000 | ty_bits(ty) | (m << 16) | n
}

fn dst_sat(ty: u32, n: u32, mask: &str) -> u32 {
    dst(ty, n, mask) | (1 << 20)
}

/// A source; `swz` is 1 (replicated) or 4 letters.
fn src_mod(ty: u32, n: u32, swz: &str, modifier: u32) -> u32 {
    let s: Vec<u32> = swz
        .chars()
        .map(|c| "xyzw".find(c).unwrap() as u32)
        .collect();
    let s = if s.len() == 1 { vec![s[0]; 4] } else { s };
    let bits = s.iter().enumerate().fold(0, |a, (i, c)| a | (c << (2 * i)));
    0x8000_0000 | ty_bits(ty) | (bits << 16) | (modifier << 24) | n
}

fn src(ty: u32, n: u32, swz: &str) -> u32 {
    src_mod(ty, n, swz, 0)
}

#[derive(Default)]
struct Asm {
    tokens: Vec<u32>,
}

impl Asm {
    fn ps3() -> Self {
        Self {
            tokens: vec![0xFFFF_0300],
        }
    }

    fn op(&mut self, op: u32, control: u32, params: &[u32]) -> &mut Self {
        self.tokens
            .push(op | (control << 16) | ((params.len() as u32) << 24));
        self.tokens.extend_from_slice(params);
        self
    }

    fn def(&mut self, n: u32, v: [f32; 4]) -> &mut Self {
        let mut p = vec![dst(CONST, n, "xyzw")];
        p.extend(v.map(f32::to_bits));
        self.op(81, 0, &p)
    }

    fn defi(&mut self, n: u32, v: [i32; 4]) -> &mut Self {
        let mut p = vec![dst(CONSTINT, n, "xyzw")];
        p.extend(v.map(|i| i as u32));
        self.op(48, 0, &p)
    }

    /// `dcl_<usage><index> vN`
    fn dcl_input(&mut self, usage: u32, index: u32, n: u32) -> &mut Self {
        self.op(
            31,
            0,
            &[0x8000_0000 | usage | (index << 16), dst(INPUT, n, "xyzw")],
        )
    }

    fn dcl_2d(&mut self, n: u32) -> &mut Self {
        self.op(31, 0, &[0x8000_0000 | (2 << 27), dst(SAMPLER, n, "xyzw")])
    }

    /// A `CTAB` comment: `(name, register set, register, count)`; every float entry is a `float4` vector.
    fn ctab(&mut self, entries: &[(&str, u16, u16, u16)]) -> &mut Self {
        let mut b: Vec<u8> = Vec::new();
        let header = 28usize;
        let info = header;
        let types = info + 20 * entries.len();
        let names = types + 16 * entries.len();
        let w32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
        let w16 = |b: &mut Vec<u8>, v: u16| b.extend_from_slice(&v.to_le_bytes());
        for v in [
            header as u32,
            0,
            0xFFFF_0300,
            entries.len() as u32,
            info as u32,
            0,
            0,
        ] {
            w32(&mut b, v);
        }
        let mut name_at = names;
        for (k, (name, set, reg, count)) in entries.iter().enumerate() {
            w32(&mut b, name_at as u32);
            w16(&mut b, *set);
            w16(&mut b, *reg);
            w16(&mut b, *count);
            w16(&mut b, 0);
            w32(&mut b, (types + 16 * k) as u32);
            w32(&mut b, 0);
            name_at += name.len() + 1;
        }
        for (_, set, _, _) in entries {
            // class vector / object, type float / sampler2D, 1 row, 4 or 1 columns, 1 element
            let (class, ty, cols) = if *set == 3 { (4, 12, 1) } else { (1, 3, 4) };
            for v in [class, ty, 1, cols, 1, 0] {
                w16(&mut b, v);
            }
            w32(&mut b, 0);
        }
        for (name, ..) in entries {
            b.extend_from_slice(name.as_bytes());
            b.push(0);
        }
        while !b.len().is_multiple_of(4) {
            b.push(0);
        }
        let mut body = vec![u32::from_le_bytes(*b"CTAB")];
        body.extend(b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)));
        self.tokens.push(0xFFFE | ((body.len() as u32) << 16));
        self.tokens.extend(body);
        self
    }

    fn bytes(&mut self) -> Vec<u8> {
        self.tokens.push(0x0000_FFFF);
        self.tokens.iter().flat_map(|t| t.to_le_bytes()).collect()
    }
}

const USAGE_TEXCOORD: u32 = 5;
const USAGE_COLOR: u32 = 10;

fn md3_opts() -> Options {
    let mut o = Options::default();
    o.md3 = true;
    o.d3d9_float_rules = true;
    o
}

fn translate_ok(kind: PassKind, text: &str) -> Translated {
    let t = translate(kind, text, &md3_opts()).unwrap_or_else(|e| panic!("{e}\n{text}"));
    naga_validate(&t.wgsl).unwrap_or_else(|e| panic!("{e}\n{}", t.wgsl));
    t
}

/// The body statements of a decompiled shader (after the declarations).
fn body(text: &str) -> Vec<&str> {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines
        .iter()
        .position(|l| l.trim() == "float4 oC0 = 0;")
        .unwrap()
        + 1;
    lines[start..lines.len() - 2]
        .iter()
        .map(|l| l.trim())
        .collect()
}

/// The program of `gpu_decompiled_program_matches_its_source`: names from the constant table (`_c2` uniform,
/// `sampler_main`, an unset `stray` register), `sincos` into its own source, a scalar op broadcast, `cmp` / `lrp`
/// operand order, a `rep` loop, `ifc`, a sampler swizzle and a saturated `mad`.
fn sample_program() -> Vec<u8> {
    Asm::ps3()
        .ctab(&[
            ("_c2", 2, 1, 1),
            ("stray", 2, 3, 1),
            ("sampler_main", 3, 0, 1),
        ])
        .def(0, [0.25, -0.5, 2.0, 0.0])
        .defi(0, [3, 0, 0, 0])
        .dcl_input(USAGE_COLOR, 0, 0)
        .dcl_input(USAGE_TEXCOORD, 0, 1)
        .dcl_2d(0)
        .op(1, 0, &[dst(TEMP, 0, "xy"), src(INPUT, 1, "xyxx")])
        .op(37, 0, &[dst(TEMP, 0, "xy"), src(TEMP, 0, "x")])
        .op(6, 0, &[dst(TEMP, 1, "zw"), src(CONST, 0, "z")])
        .op(
            88,
            0,
            &[
                dst(TEMP, 2, "xyz"),
                src(CONST, 0, "yxww"),
                src(TEMP, 0, "xyxx"),
                src(TEMP, 1, "z"),
            ],
        )
        .op(
            18,
            0,
            &[
                dst(TEMP, 3, "xyz"),
                src(TEMP, 1, "w"),
                src(TEMP, 2, "xyzw"),
                src(CONST, 3, "xyzw"),
            ],
        )
        .op(38, 0, &[src(CONSTINT, 0, "xyzw")])
        .op(
            2,
            0,
            &[
                dst(TEMP, 3, "xyz"),
                src(TEMP, 3, "xyzw"),
                src(CONST, 0, "x"),
            ],
        )
        .op(39, 0, &[])
        .op(
            5,
            0,
            &[dst(TEMP, 3, "y"), src(TEMP, 3, "y"), src(CONST, 1, "w")],
        )
        // ifc_gt
        .op(41, 1, &[src(TEMP, 0, "y"), src(CONST, 0, "x")])
        .op(19, 0, &[dst(TEMP, 3, "x"), src_mod(TEMP, 3, "x", NEG)])
        .op(43, 0, &[])
        .op(
            66,
            0,
            &[
                dst(TEMP, 4, "xyzw"),
                src(TEMP, 0, "xyzw"),
                src(SAMPLER, 0, "zyxw"),
            ],
        )
        .op(
            4,
            0,
            &[
                dst_sat(COLOROUT, 0, "xyz"),
                src(TEMP, 4, "xyzw"),
                src(CONST, 0, "x"),
                src_mod(TEMP, 3, "xyzw", ABS),
            ],
        )
        .op(1, 0, &[dst(COLOROUT, 0, "w"), src(INPUT, 0, "w")])
        .bytes()
}

#[test]
fn decompiles_to_one_statement_per_instruction() {
    let text = decompile_d3d9_ps(&sample_program(), PassKind::Warp).unwrap();
    assert!(text.starts_with("shader_body\n{\n"), "{text}");
    assert!(text.contains("float4 v0 = _vDiffuse;\n"));
    assert!(text.contains("float4 v1 = _uv;\n"));
    assert!(text.contains("float4 c0 = float4(0.25, -0.5, 2.0, 0.0);\n"));
    // a register the constant table names but the prelude does not declare reads as zero
    assert!(text.contains("float4 c3 = float4(0.0, 0.0, 0.0, 0.0);\n"));
    assert!(text.ends_with("    ret = oC0.xyz;\n}\n"));
    assert_eq!(
        body(&text),
        [
            "r0.xy = v1.xy;",
            "float s0 = r0.x;",
            "r0.x = cos(s0);",
            "r0.y = sin(s0);",
            "float s1 = 1.0 / c0.z;",
            "r1.zw = float2(s1, s1);",
            "r2.xyz = (c0.yxw >= 0.0 ? r0.xyx : r1.zzz);",
            "r3.xyz = lerp(c3.xyz, r2.xyz, r1.www);",
            "for (int l0 = 0; l0 < 3; l0++) {",
            "r3.xyz = r3.xyz + c0.xxx;",
            "}",
            "r3.y = r3.y * _c2.w;",
            "if (r0.y > c0.x) {",
            "r3.x = frac((-r3.x));",
            "}",
            "r4.xyzw = tex2D(sampler_main, r0.xy).zyxw;",
            "oC0.xyz = saturate(mad(r4.xyz, c0.xxx, abs(r3.xyz)));",
            "oC0.w = v0.w;",
        ]
    );
    translate_ok(PassKind::Warp, &text);
}

#[test]
fn composite_inputs_and_rad_ang() {
    let code = Asm::ps3()
        .dcl_input(USAGE_TEXCOORD, 0, 0)
        .dcl_input(USAGE_TEXCOORD, 1, 1)
        .op(1, 0, &[dst(COLOROUT, 0, "xy"), src(INPUT, 0, "xyxx")])
        .op(1, 0, &[dst(COLOROUT, 0, "z"), src(INPUT, 1, "y")])
        .bytes();
    let text = decompile_d3d9_ps(&code, PassKind::Comp).unwrap();
    assert!(
        text.contains("float4 v0 = float4(_uv, 0.0, 0.0);\n"),
        "{text}"
    );
    assert!(text.contains("float4 v1 = float4(_rad_ang, 0.0, 0.0);\n"));
    translate_ok(PassKind::Comp, &text);
}

#[test]
fn rejects_what_it_cannot_read() {
    let vs = [0x00, 0x03, 0xfe, 0xff, 0xff, 0xff, 0x00, 0x00];
    assert!(matches!(
        decompile_d3d9_ps(&vs, PassKind::Warp),
        Err(DecompileError::Unsupported(_))
    ));
    let ps1 = [0x04, 0x01, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00];
    assert!(matches!(
        decompile_d3d9_ps(&ps1, PassKind::Warp),
        Err(DecompileError::Unsupported(_))
    ));
    // predicated mov
    let mut a = Asm::ps3();
    a.tokens.extend([
        0x1300_0001,
        dst(COLOROUT, 0, "xyzw"),
        0xB0E4_1000,
        src(TEMP, 0, "xyzw"),
    ]);
    assert!(matches!(
        decompile_d3d9_ps(&a.bytes(), PassKind::Warp),
        Err(DecompileError::Unsupported(_))
    ));
    // an input the MilkDrop pixel shader does not have
    let code = Asm::ps3().dcl_input(USAGE_TEXCOORD, 2, 0).bytes();
    assert!(matches!(
        decompile_d3d9_ps(&code, PassKind::Warp),
        Err(DecompileError::Unsupported(_))
    ));
    assert!(matches!(
        decompile_d3d9_ps(&[0; 6], PassKind::Warp),
        Err(DecompileError::Malformed(_))
    ));
}

#[test]
fn deep_nesting_is_rejected_before_the_output_grows() {
    // 100k nested `if_gt` blocks: without a cap the indented text would be quadratic in the input
    let mut a = Asm::ps3();
    for _ in 0..100_000 {
        a.op(41, 1, &[src(TEMP, 0, "x"), src(TEMP, 0, "y")]);
    }
    assert!(matches!(
        decompile_d3d9_ps(&a.bytes(), PassKind::Warp),
        Err(DecompileError::Malformed(m)) if m.contains("nested")
    ));
}

#[test]
fn every_truncation_or_corruption_is_an_error_not_a_panic() {
    let code = sample_program();
    for len in (0..code.len()).step_by(4) {
        assert!(
            decompile_d3d9_ps(&code[..len], PassKind::Warp).is_err(),
            "prefix {len}"
        );
    }
    // flip each byte of the token stream (constant table included); any result is fine, a panic is not
    for i in 4..code.len() {
        let mut c = code.clone();
        c[i] ^= 0xa5;
        let _ = decompile_d3d9_ps(&c, PassKind::Warp);
    }
}

// ---------------------------------------------------------------- GPU: same pixels as the source it came from

fn render(gpu: &Gpu, t: &Translated, kind: PassKind) -> Vec<u8> {
    let module = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(t.wgsl.clone().into()),
        });
    gpu.render(
        kind,
        &module,
        "fs_main",
        false,
        &t.interface,
        &t.interface.texsize_slots,
    )
}

#[test]
fn gpu_decompiled_program_matches_its_source() {
    let Some(gpu) = Gpu::new() else {
        eprintln!("no GPU adapter, skipping");
        return;
    };
    // `sample_program` as a MilkDrop shader author would write it
    let source = "shader_body\n{\n\
        float2 cs = float2(cos(uv.x), sin(uv.x));\n\
        float h = 1.0 / 2.0;\n\
        float3 r2 = float3(h, cs.y, cs.x);\n\
        float3 r3 = h * r2;\n\
        for (int i = 0; i < 3; i++) r3 += 0.25;\n\
        r3.y *= progress;\n\
        if (cs.y > 0.25) r3.x = frac(-r3.x);\n\
        ret = saturate(tex2D(sampler_main, cs).zyx * 0.25 + abs(r3));\n\
        }\n";
    let want = render(&gpu, &translate_ok(PassKind::Warp, source), PassKind::Warp);
    let text = decompile_d3d9_ps(&sample_program(), PassKind::Warp).unwrap();
    let got = render(&gpu, &translate_ok(PassKind::Warp, &text), PassKind::Warp);
    let worst = want
        .iter()
        .zip(&got)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    assert!(worst <= 1, "max channel difference {worst}");
    // the program is not trivially constant
    assert!(want.as_chunks::<4>().0.iter().any(|p| p[..3] != want[..3]));
}
