//! Direct3D 9 pixel-shader bytecode (`ps_2_0` / `ps_2_x` / `ps_3_0`) to MilkDrop preset shader text.
//!
//! MilkDrop 3 ships the shaders of some presets only in compiled form (its encrypted shader cache, see
//! `lactea_preset::Md3ShaderCache`). [`decompile_d3d9_ps`] turns such a compiled pixel shader back into the text form
//! of a preset shader (`shader_body { ... }`) so it goes through the normal translation path ([`crate::translate`]).
//!
//! The output is a register-level transcription, one statement per instruction, with each instruction written as
//! the HLSL intrinsic the D3D9 compiler lowers to it (`mad` for `mad`, `lerp` for `lrp`, `exp2` for `exp`, ...), so
//! the translator's D3D9 rules apply to it as to preset text:
//! * temporaries are `float4 rN`, inputs `vN` (`tN` for `ps_2_x` texture coordinates) bound to the MilkDrop 2 pixel
//!   shader parameters (`_vDiffuse`, `_uv`, `_rad_ang`), the colour output `oC0`, whose `xyz` becomes `ret`;
//! * a constant register named in the shader's constant table (`CTAB`) is the uniform of that name when the
//!   MilkDrop prelude declares it; `def` literals and registers the program never had uploaded (constants the
//!   application does not set, like a stray global of the preset) are local `float4 cN`, the latter zero;
//! * samplers are the names from the constant table, read with `tex2D` / `tex3D` / `texCUBE` by declared dimension.
//!
//! Predication, relative addressing, subroutines and the `ps_1_x` modifiers are rejected with
//! [`DecompileError::Unsupported`]; MilkDrop shaders compiled for `ps_2_0`..`ps_3_0` do not use them.

use lactea_abi::PassKind;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};

/// Why bytecode could not be decompiled.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecompileError {
    /// The bytes are not a well-formed shader (truncated, bad token, inconsistent constant table).
    Malformed(String),
    /// A well-formed shader using something this decompiler does not handle (vertex shader, predication, ...).
    Unsupported(String),
}

impl fmt::Display for DecompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed(m) => write!(f, "malformed shader bytecode: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported shader bytecode: {m}"),
        }
    }
}

impl std::error::Error for DecompileError {}

fn malformed<T>(m: impl Into<String>) -> Result<T, DecompileError> {
    Err(DecompileError::Malformed(m.into()))
}

fn unsupported<T>(m: impl Into<String>) -> Result<T, DecompileError> {
    Err(DecompileError::Unsupported(m.into()))
}

// register types (D3DSHADER_PARAM_REGISTER_TYPE)
const REG_TEMP: u32 = 0;
const REG_INPUT: u32 = 1;
const REG_CONST: u32 = 2;
const REG_TEXTURE: u32 = 3;
const REG_COLOROUT: u32 = 8;
const REG_CONSTINT: u32 = 7;
const REG_SAMPLER: u32 = 10;
const REG_CONSTBOOL: u32 = 14;

// declaration usages (D3DDECLUSAGE)
const USAGE_TEXCOORD: u32 = 5;
const USAGE_COLOR: u32 = 10;

/// The `float4` uniforms of `include.fx` and the MilkDrop 3 prelude: a constant-table entry with one of these names is
/// the uniform itself.
const FLOAT4_UNIFORMS: &[&str] = &[
    "rand_frame",
    "rand_preset",
    "_c0",
    "_c1",
    "_c2",
    "_c3",
    "_c4",
    "_c5",
    "_c6",
    "_c7",
    "_c8",
    "_c9",
    "_c10",
    "_c11",
    "_c12",
    "_c13",
    "_c14",
    "_qa",
    "_qb",
    "_qc",
    "_qd",
    "_qe",
    "_qf",
    "_qg",
    "_qh",
    "_qi",
    "_qj",
    "_qk",
    "_ql",
    "_qm",
    "_qn",
    "_qo",
    "_qp",
    "_mxd3qxa",
    "_mxd3qxb",
    "_mxd3qxc",
    "_mxd3qxd",
    "_mxd3qsa",
    "_mxd3qsb",
    "_mxd3qsc",
];

/// The `float4x3` rotation uniforms of `include.fx` (`rot_s1` .. `rot_rand4`).
fn is_rot_matrix(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("rot_") else {
        return false;
    };
    let Some(group) = rest.strip_suffix(['1', '2', '3', '4']) else {
        return false;
    };
    matches!(group, "s" | "d" | "f" | "vf" | "uf" | "rand")
}

fn is_float4_uniform(name: &str) -> bool {
    FLOAT4_UNIFORMS.contains(&name) || name.starts_with("texsize_")
}

const COMP: [char; 4] = ['x', 'y', 'z', 'w'];

/// A destination parameter.
#[derive(Clone, Copy, Debug)]
struct Dst {
    ty: u32,
    num: u32,
    mask: u8,
    sat: bool,
}

/// A source parameter.
#[derive(Clone, Copy, Debug)]
struct Src {
    ty: u32,
    num: u32,
    swz: [u8; 4],
    modifier: u32,
}

fn reg_type(tok: u32) -> u32 {
    ((tok >> 28) & 7) | (((tok >> 11) & 3) << 3)
}

fn parse_dst(tok: u32) -> Result<Dst, DecompileError> {
    if tok & (1 << 13) != 0 {
        return unsupported("relative addressing of a destination");
    }
    let shift = (tok >> 24) & 0xf;
    if shift != 0 {
        return unsupported("result shift modifier (ps_1_x)");
    }
    Ok(Dst {
        ty: reg_type(tok),
        num: tok & 0x7ff,
        mask: ((tok >> 16) & 0xf) as u8,
        sat: (tok >> 20) & 1 != 0,
    })
}

fn parse_src(tok: u32) -> Result<Src, DecompileError> {
    if tok & (1 << 13) != 0 {
        return unsupported("relative addressing of a source");
    }
    let s = (tok >> 16) & 0xff;
    Ok(Src {
        ty: reg_type(tok),
        num: tok & 0x7ff,
        swz: [
            (s & 3) as u8,
            ((s >> 2) & 3) as u8,
            ((s >> 4) & 3) as u8,
            ((s >> 6) & 3) as u8,
        ],
        modifier: (tok >> 24) & 0xf,
    })
}

/// One instruction: opcode, control bits (`D3DSI_OPCODE_SPECIFICCONTROL`) and parameter tokens.
struct Insn<'a> {
    op: u32,
    control: u32,
    params: &'a [u32],
}

/// A float constant register's meaning.
#[derive(Clone, Debug)]
enum ConstReg {
    /// A `float4` uniform of the prelude.
    Uniform(String),
    /// Column `col` of a column-major `float4x3` rotation uniform.
    MatrixColumn(String, u8),
    /// Row `row` of a row-major `float4x3` rotation uniform.
    MatrixRow(String, u8),
    /// `def` literal or a register nothing uploads: a local `float4 cN`.
    Local([f32; 4]),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SamplerDim {
    D2,
    Cube,
    Volume,
}

struct Program<'a> {
    major: u32,
    insns: Vec<Insn<'a>>,
    consts: BTreeMap<u32, ConstReg>,
    ints: BTreeMap<u32, [i32; 4]>,
    bools: BTreeMap<u32, bool>,
    samplers: BTreeMap<u32, String>,
    sampler_dims: BTreeMap<u32, SamplerDim>,
    /// Input register (type, number) -> HLSL initialiser.
    inputs: BTreeMap<(u32, u32), String>,
}

fn words(bytes: &[u8]) -> Result<Vec<u32>, DecompileError> {
    if !bytes.len().is_multiple_of(4) {
        return malformed(format!(
            "{} bytes is not a whole number of tokens",
            bytes.len()
        ));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect())
}

/// The constant table of a `CTAB` comment (`body` = the bytes after the fourcc).
fn parse_ctab(body: &[u8], prog: &mut Program<'_>) -> Result<(), DecompileError> {
    let u32_at = |o: usize| -> Result<u32, DecompileError> {
        o.checked_add(4)
            .and_then(|e| body.get(o..e))
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .ok_or_else(|| DecompileError::Malformed("constant table truncated".into()))
    };
    let u16_at = |o: usize| -> Result<u16, DecompileError> {
        o.checked_add(2)
            .and_then(|e| body.get(o..e))
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .ok_or_else(|| DecompileError::Malformed("constant table truncated".into()))
    };
    let name_at = |o: usize| -> Result<String, DecompileError> {
        let tail = body
            .get(o..)
            .ok_or_else(|| DecompileError::Malformed("constant name out of bounds".into()))?;
        let end = tail
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| DecompileError::Malformed("unterminated constant name".into()))?;
        let name = std::str::from_utf8(&tail[..end])
            .map_err(|_| DecompileError::Malformed("constant name is not UTF-8".into()))?;
        if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return malformed(format!("constant name {name:?} is not an identifier"));
        }
        Ok(name.to_string())
    };
    let count = u32_at(12)? as usize;
    // one entry per uniform or sampler: ps_3_0 has 224 float registers and 16 samplers
    if count > 256 {
        return malformed(format!("constant table claims {count} entries"));
    }
    let info = u32_at(16)? as usize;
    for i in 0..count {
        let at = info.saturating_add(i.saturating_mul(20));
        let name = name_at(u32_at(at)? as usize)?;
        let set = u16_at(at.saturating_add(4))?;
        let index = u32::from(u16_at(at.saturating_add(6))?);
        let regs = u32::from(u16_at(at.saturating_add(8))?);
        let ti = u32_at(at.saturating_add(12))? as usize;
        let class = u16_at(ti)?;
        let rows = u16_at(ti.saturating_add(4))?;
        let elements = u16_at(ti.saturating_add(8))?;
        // ps_3_0 has 224 float constant registers and 16 samplers
        if index + regs > 256 {
            return malformed(format!("constant {name} spans registers {index}+{regs}"));
        }
        match set {
            // D3DXRS_SAMPLER
            3 => {
                prog.samplers.insert(index, name);
            }
            // D3DXRS_FLOAT4
            2 => {
                for k in 0..regs {
                    let k8 = k as u8;
                    let reg = match class {
                        // scalar / vector
                        0 | 1 if elements <= 1 && k == 0 && is_float4_uniform(&name) => {
                            ConstReg::Uniform(name.clone())
                        }
                        // D3DXPC_MATRIX_ROWS: register k holds row k
                        2 if elements <= 1 && rows == 4 && k < 4 && is_rot_matrix(&name) => {
                            ConstReg::MatrixRow(name.clone(), k8)
                        }
                        // D3DXPC_MATRIX_COLUMNS: register k holds column k
                        3 if elements <= 1 && rows == 4 && k < 3 && is_rot_matrix(&name) => {
                            ConstReg::MatrixColumn(name.clone(), k8)
                        }
                        _ => ConstReg::Local([0.0; 4]),
                    };
                    prog.consts.entry(index + k).or_insert(reg);
                }
            }
            // D3DXRS_BOOL / D3DXRS_INT4: uniforms MilkDrop never declares
            _ => {
                return unsupported(format!("bool / int uniform {name} (register set {set})"));
            }
        }
    }
    Ok(())
}

/// The shader model major version from the version token (pixel shaders 2.x and 3.0 only).
fn shader_model(w: &[u32]) -> Result<u32, DecompileError> {
    let Some(&version) = w.first() else {
        return malformed("empty");
    };
    match version >> 16 {
        0xffff => {}
        0xfffe => return unsupported("vertex shader"),
        _ => return malformed(format!("version token {version:#010x}")),
    }
    let (major, minor) = ((version >> 8) & 0xff, version & 0xff);
    if !(major == 2 || (major == 3 && minor == 0)) {
        return unsupported(format!("pixel shader model {major}.{minor}"));
    }
    Ok(major)
}

const OP_DCL: u32 = 31;
const OP_DEF: u32 = 81;
const OP_DEFI: u32 = 48;
const OP_DEFB: u32 = 47;
const OP_COMMENT: u32 = 0xfffe;
const OP_END: u32 = 0xffff;

/// Split the token stream into instructions and read declarations, definitions and the constant table.
fn scan<'a>(w: &'a [u32], prog: &mut Program<'a>, kind: PassKind) -> Result<(), DecompileError> {
    let mut i = 1;
    let mut ended = false;
    while i < w.len() {
        let tok = w[i];
        let op = tok & 0xffff;
        if op == OP_END {
            ended = true;
            break;
        }
        if op == OP_COMMENT {
            let len = ((tok >> 16) & 0x7fff) as usize;
            let body = w
                .get(i + 1..i + 1 + len)
                .ok_or_else(|| DecompileError::Malformed("comment runs past the end".into()))?;
            if body.first() == Some(&u32::from_le_bytes(*b"CTAB")) {
                let bytes: Vec<u8> = body[1..].iter().flat_map(|t| t.to_le_bytes()).collect();
                parse_ctab(&bytes, prog)?;
            }
            i += 1 + len;
            continue;
        }
        if tok & (1 << 28) != 0 {
            return unsupported("predicated instruction");
        }
        let len = ((tok >> 24) & 0xf) as usize;
        let params = w
            .get(i + 1..i + 1 + len)
            .ok_or_else(|| DecompileError::Malformed("instruction runs past the end".into()))?;
        let control = (tok >> 16) & 0xff;
        match op {
            OP_DCL => declare(params, prog, kind)?,
            OP_DEF => {
                let [d, a, b, c, e] = params else {
                    return malformed("def needs 5 tokens");
                };
                let d = parse_dst(*d)?;
                let v = [a, b, c, e].map(|t| f32::from_bits(*t));
                if v.iter().any(|f| !f.is_finite()) {
                    return unsupported("non-finite def literal");
                }
                prog.consts.insert(d.num, ConstReg::Local(v));
            }
            OP_DEFI => {
                let [d, a, b, c, e] = params else {
                    return malformed("defi needs 5 tokens");
                };
                prog.ints
                    .insert(parse_dst(*d)?.num, [a, b, c, e].map(|t| *t as i32));
            }
            OP_DEFB => {
                let [d, v] = params else {
                    return malformed("defb needs 2 tokens");
                };
                prog.bools.insert(parse_dst(*d)?.num, *v != 0);
            }
            _ => prog.insns.push(Insn {
                op,
                control,
                params,
            }),
        }
        i += 1 + len;
    }
    if !ended {
        return malformed("no end token");
    }
    Ok(())
}

/// A `dcl` instruction: input semantics and sampler dimensions.
fn declare(params: &[u32], prog: &mut Program<'_>, kind: PassKind) -> Result<(), DecompileError> {
    let [usage_tok, dst] = params else {
        return malformed("dcl needs 2 tokens");
    };
    let d = parse_dst(*dst)?;
    match d.ty {
        REG_SAMPLER => {
            let dim = match (usage_tok >> 27) & 0xf {
                2 => SamplerDim::D2,
                3 => SamplerDim::Cube,
                4 => SamplerDim::Volume,
                t => return unsupported(format!("sampler type {t}")),
            };
            prog.sampler_dims.insert(d.num, dim);
        }
        REG_INPUT | REG_TEXTURE => {
            // ps_3_0 declares the semantic; ps_2_x inputs are colours (v#) and texture coordinates (t#)
            let (usage, index) = if prog.major >= 3 {
                (usage_tok & 0x1f, (usage_tok >> 16) & 0xf)
            } else if d.ty == REG_INPUT {
                (USAGE_COLOR, d.num)
            } else {
                (USAGE_TEXCOORD, d.num)
            };
            let init = match (usage, index, kind) {
                (USAGE_COLOR, 0, _) => "_vDiffuse",
                (USAGE_TEXCOORD, 0, PassKind::Warp) => "_uv",
                (USAGE_TEXCOORD, 0, PassKind::Comp) => "float4(_uv, 0.0, 0.0)",
                (USAGE_TEXCOORD, 1, _) => "float4(_rad_ang, 0.0, 0.0)",
                _ => {
                    return unsupported(format!(
                        "input semantic {usage}/{index} is not a MilkDrop pixel shader parameter"
                    ));
                }
            };
            if prog
                .inputs
                .insert((d.ty, d.num), init.to_string())
                .is_some()
            {
                // two semantics packed into one register (`dcl_texcoord0 v0.xy`, `dcl_texcoord1 v0.zw`)
                return unsupported(format!("input register {}/{} declared twice", d.ty, d.num));
            }
        }
        t => return unsupported(format!("declaration of register type {t}")),
    }
    Ok(())
}

/// HLSL float literal that reads back as exactly `v`.
fn lit(v: f32) -> String {
    let s = format!("{v:?}");
    if s.contains(['.', 'e']) {
        s
    } else {
        format!("{s}.0")
    }
}

struct Emitter<'p, 'a> {
    prog: &'p Program<'a>,
    out: String,
    depth: usize,
    temps: BTreeSet<u32>,
    locals: BTreeSet<u32>,
    loops: usize,
    scratch: usize,
}

const MAX_DEPTH: usize = 64;

const CMP_OPS: [&str; 7] = ["", ">", "==", ">=", "<", "!=", "<="];

impl Emitter<'_, '_> {
    fn line(&mut self, s: &str) {
        for _ in 0..=self.depth {
            self.out.push_str("    ");
        }
        self.out.push_str(s);
        self.out.push('\n');
    }

    /// The register a source / destination names, as an HLSL `float4` expression.
    fn reg(&mut self, ty: u32, num: u32) -> Result<String, DecompileError> {
        Ok(match ty {
            REG_TEMP => {
                self.temps.insert(num);
                format!("r{num}")
            }
            REG_INPUT | REG_TEXTURE => {
                if !self.prog.inputs.contains_key(&(ty, num)) {
                    return malformed(format!("undeclared input register {ty}/{num}"));
                }
                format!("{}{num}", if ty == REG_INPUT { 'v' } else { 't' })
            }
            REG_CONST => match self.prog.consts.get(&num) {
                Some(ConstReg::Uniform(n)) => n.clone(),
                Some(ConstReg::MatrixColumn(n, col)) => {
                    let c = COMP[usize::from(*col)];
                    format!("float4({n}[0].{c}, {n}[1].{c}, {n}[2].{c}, {n}[3].{c})")
                }
                Some(ConstReg::MatrixRow(n, row)) => format!("float4({n}[{row}], 0.0)"),
                Some(ConstReg::Local(_)) | None => {
                    self.locals.insert(num);
                    format!("c{num}")
                }
            },
            REG_COLOROUT if num == 0 => "oC0".to_string(),
            t => return unsupported(format!("register type {t} as an operand")),
        })
    }

    fn modify(&self, base: String, modifier: u32) -> Result<String, DecompileError> {
        Ok(match modifier {
            0 => base,
            1 => format!("(-{base})"),
            11 => format!("abs({base})"),
            12 => format!("(-abs({base}))"),
            m => return unsupported(format!("source modifier {m}")),
        })
    }

    /// A source read through the components `sel` (indices into its swizzle), with its modifier applied.
    fn src_sel(&mut self, s: Src, sel: &[usize]) -> Result<String, DecompileError> {
        let base = self.reg(s.ty, s.num)?;
        let swz: String = sel.iter().map(|&c| COMP[usize::from(s.swz[c])]).collect();
        // `(expr).sw` keeps a swizzle on a constructed matrix column valid
        let base = if base.contains('(') {
            format!("({base}).{swz}")
        } else {
            format!("{base}.{swz}")
        };
        self.modify(base, s.modifier)
    }

    /// A source read component-wise for the destination mask `mask`.
    fn src_masked(&mut self, s: Src, mask: &[usize]) -> Result<String, DecompileError> {
        self.src_sel(s, mask)
    }

    /// A scalar source of a replicate-swizzle instruction (`rcp`, `exp`, `ifc`, ...): its `w` selector, which equals
    /// the other three in valid code.
    fn src_scalar(&mut self, s: Src) -> Result<String, DecompileError> {
        self.src_sel(s, &[3])
    }

    fn dst_target(&mut self, d: Dst) -> Result<(String, Vec<usize>), DecompileError> {
        let mask: Vec<usize> = (0..4).filter(|c| d.mask & (1 << c) != 0).collect();
        if mask.is_empty() {
            return malformed("empty write mask");
        }
        let base = match d.ty {
            REG_TEMP => {
                self.temps.insert(d.num);
                format!("r{}", d.num)
            }
            REG_COLOROUT if d.num == 0 => "oC0".to_string(),
            t => return unsupported(format!("register type {t} as a destination")),
        };
        let sw: String = mask.iter().map(|&c| COMP[c]).collect();
        Ok((format!("{base}.{sw}"), mask))
    }

    fn assign(&mut self, d: Dst, target: &str, expr: String) {
        let e = if d.sat {
            format!("saturate({expr})")
        } else {
            expr
        };
        self.line(&format!("{target} = {e};"));
    }

    /// `dst = f(src...)` component-wise.
    fn vector(
        &mut self,
        insn: &Insn<'_>,
        n: usize,
        f: impl Fn(&[String]) -> String,
    ) -> Result<(), DecompileError> {
        let (d, srcs) = self.operands(insn, n)?;
        let (target, mask) = self.dst_target(d)?;
        let args = srcs
            .iter()
            .map(|s| self.src_masked(*s, &mask))
            .collect::<Result<Vec<_>, _>>()?;
        self.assign(d, &target, f(&args));
        Ok(())
    }

    /// `dst = f(scalar src...)` broadcast to the mask.
    fn scalar(
        &mut self,
        insn: &Insn<'_>,
        n: usize,
        f: impl Fn(&[String]) -> String,
    ) -> Result<(), DecompileError> {
        let (d, srcs) = self.operands(insn, n)?;
        let (target, mask) = self.dst_target(d)?;
        let args = srcs
            .iter()
            .map(|s| self.src_scalar(*s))
            .collect::<Result<Vec<_>, _>>()?;
        let e = self.broadcast(f(&args), mask.len());
        self.assign(d, &target, e);
        Ok(())
    }

    /// A scalar expression widened to `n` components (through a local so it is evaluated once).
    fn broadcast(&mut self, e: String, n: usize) -> String {
        if n == 1 {
            return e;
        }
        let t = format!("s{}", self.scratch);
        self.scratch += 1;
        self.line(&format!("float {t} = {e};"));
        format!("float{n}({})", vec![t.as_str(); n].join(", "))
    }

    fn operands(&self, insn: &Insn<'_>, n: usize) -> Result<(Dst, Vec<Src>), DecompileError> {
        if insn.params.len() != n + 1 {
            return malformed(format!(
                "opcode {} has {} parameters, expected {}",
                insn.op,
                insn.params.len(),
                n + 1
            ));
        }
        let d = parse_dst(insn.params[0])?;
        let s = insn.params[1..]
            .iter()
            .map(|t| parse_src(*t))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((d, s))
    }

    fn sources(&self, insn: &Insn<'_>, n: usize) -> Result<Vec<Src>, DecompileError> {
        if insn.params.len() != n {
            return malformed(format!(
                "opcode {} has {} parameters, expected {n}",
                insn.op,
                insn.params.len()
            ));
        }
        insn.params.iter().map(|t| parse_src(*t)).collect()
    }

    /// `src.xyz` / `src.xyzw` / `src.xy` (dot products read a fixed component count).
    fn src_n(&mut self, s: Src, n: usize) -> Result<String, DecompileError> {
        let sel: Vec<usize> = (0..n).collect();
        self.src_sel(s, &sel)
    }

    /// `mNxM`: `dst.c = dot(src0, src1 register + c)` for `rows` components.
    fn matrix(&mut self, insn: &Insn<'_>, n: usize, rows: usize) -> Result<(), DecompileError> {
        let (d, s) = self.operands(insn, 2)?;
        let (target, mask) = self.dst_target(d)?;
        let v = self.src_n(s[0], n)?;
        let mut parts = Vec::new();
        for &c in &mask {
            if c >= rows {
                return malformed("matrix multiply writes past its row count");
            }
            let row = Src {
                num: s[1].num + c as u32,
                ..s[1]
            };
            let m = self.src_n(row, n)?;
            parts.push(format!("dot({v}, {m})"));
        }
        let e = if parts.len() == 1 {
            parts.remove(0)
        } else {
            format!("float{}({})", parts.len(), parts.join(", "))
        };
        self.assign(d, &target, e);
        Ok(())
    }

    fn compare(&mut self, control: u32, a: Src, b: Src) -> Result<String, DecompileError> {
        let op = CMP_OPS
            .get(control as usize)
            .filter(|o| !o.is_empty())
            .ok_or_else(|| DecompileError::Malformed(format!("comparison {control}")))?;
        let a = self.src_scalar(a)?;
        let b = self.src_scalar(b)?;
        Ok(format!("{a} {op} {b}"))
    }

    fn texld(
        &mut self,
        insn: &Insn<'_>,
        func_suffix: &str,
        extra: usize,
    ) -> Result<(), DecompileError> {
        let (d, s) = self.operands(insn, 2 + extra)?;
        let (target, mask) = self.dst_target(d)?;
        let samp = s[1];
        if samp.ty != REG_SAMPLER {
            return malformed("texture load without a sampler");
        }
        let name = self.prog.samplers.get(&samp.num).cloned().ok_or_else(|| {
            DecompileError::Unsupported(format!("sampler s{} has no name", samp.num))
        })?;
        let dim = self
            .prog
            .sampler_dims
            .get(&samp.num)
            .copied()
            .unwrap_or(SamplerDim::D2);
        let (func, n) = match dim {
            SamplerDim::D2 => ("tex2D", 2),
            SamplerDim::Volume => ("tex3D", 3),
            SamplerDim::Cube => ("texCUBE", 3),
        };
        // projected / biased / lod lookups take the whole coordinate, gradient lookups the sampler's dimension
        let coord = if matches!(func_suffix, "" | "grad") {
            self.src_n(s[0], n)?
        } else {
            self.src_n(s[0], 4)?
        };
        let mut args = vec![name, coord];
        for g in &s[2..] {
            args.push(self.src_n(*g, n)?);
        }
        let sw: String = mask
            .iter()
            .map(|&c| COMP[usize::from(samp.swz[c])])
            .collect();
        self.assign(
            d,
            &target,
            format!("{func}{func_suffix}({}).{sw}", args.join(", ")),
        );
        Ok(())
    }

    fn insn(&mut self, insn: &Insn<'_>) -> Result<(), DecompileError> {
        match insn.op {
            0 => {}
            1 => self.vector(insn, 1, |a| a[0].clone())?,
            2 => self.vector(insn, 2, |a| format!("{} + {}", a[0], a[1]))?,
            3 => self.vector(insn, 2, |a| format!("{} - {}", a[0], a[1]))?,
            4 => self.vector(insn, 3, |a| format!("mad({}, {}, {})", a[0], a[1], a[2]))?,
            5 => self.vector(insn, 2, |a| format!("{} * {}", a[0], a[1]))?,
            6 => self.scalar(insn, 1, |a| format!("1.0 / {}", a[0]))?,
            7 => self.scalar(insn, 1, |a| format!("rsqrt({})", a[0]))?,
            8 | 9 => {
                let n = if insn.op == 8 { 3 } else { 4 };
                let (d, s) = self.operands(insn, 2)?;
                let (target, mask) = self.dst_target(d)?;
                let a = self.src_n(s[0], n)?;
                let b = self.src_n(s[1], n)?;
                let e = self.broadcast(format!("dot({a}, {b})"), mask.len());
                self.assign(d, &target, e);
            }
            10 => self.vector(insn, 2, |a| format!("min({}, {})", a[0], a[1]))?,
            11 => self.vector(insn, 2, |a| format!("max({}, {})", a[0], a[1]))?,
            12 => self.vector(insn, 2, |a| format!("({} < {} ? 1.0 : 0.0)", a[0], a[1]))?,
            13 => self.vector(insn, 2, |a| format!("({} >= {} ? 1.0 : 0.0)", a[0], a[1]))?,
            14 => self.scalar(insn, 1, |a| format!("exp2({})", a[0]))?,
            15 => self.scalar(insn, 1, |a| format!("log2({})", a[0]))?,
            18 => self.vector(insn, 3, |a| format!("lerp({}, {}, {})", a[2], a[1], a[0]))?,
            19 => self.vector(insn, 1, |a| format!("frac({})", a[0]))?,
            20 => self.matrix(insn, 4, 4)?,
            21 => self.matrix(insn, 4, 3)?,
            22 => self.matrix(insn, 3, 4)?,
            23 => self.matrix(insn, 3, 3)?,
            24 => self.matrix(insn, 3, 2)?,
            32 => self.scalar(insn, 2, |a| format!("pow({}, {})", a[0], a[1]))?,
            33 => {
                // crs: dst.xyz = cross(src0, src1)
                let (d, s) = self.operands(insn, 2)?;
                let (target, mask) = self.dst_target(d)?;
                if mask.contains(&3) {
                    return malformed("crs writes w");
                }
                let a = self.src_n(s[0], 3)?;
                let b = self.src_n(s[1], 3)?;
                let sw: String = mask.iter().map(|&c| COMP[c]).collect();
                self.assign(d, &target, format!("cross({a}, {b}).{sw}"));
            }
            35 => self.vector(insn, 1, |a| format!("abs({})", a[0]))?,
            36 => {
                // nrm: every component times rsq(dot(src.xyz, src.xyz))
                let (d, s) = self.operands(insn, 1)?;
                let (target, mask) = self.dst_target(d)?;
                let v3 = self.src_n(s[0], 3)?;
                let f = format!("s{}", self.scratch);
                self.scratch += 1;
                self.line(&format!("float {f} = rsqrt(dot({v3}, {v3}));"));
                let v = self.src_masked(s[0], &mask)?;
                self.assign(d, &target, format!("{v} * {f}"));
            }
            37 => {
                // sincos (ps_2_x takes two extra constant operands, ps_3_0 none): .x = cos, .y = sin
                let n = insn.params.len().saturating_sub(1);
                if n != 1 && n != 3 {
                    return malformed("sincos operand count");
                }
                let (d, s) = self.operands(insn, n)?;
                let (_, mask) = self.dst_target(d)?;
                if mask.iter().any(|&c| c > 1) {
                    return malformed("sincos writes z / w");
                }
                let a = self.src_scalar(s[0])?;
                let t = format!("s{}", self.scratch);
                self.scratch += 1;
                self.line(&format!("float {t} = {a};"));
                let base = self.reg(d.ty, d.num)?;
                for c in mask {
                    let f = if c == 0 { "cos" } else { "sin" };
                    let target = format!("{base}.{}", COMP[c]);
                    self.assign(d, &target, format!("{f}({t})"));
                }
            }
            38 | 27 => {
                // rep i# / loop aL, i#: the trip count is the integer constant's x (D3D9 caps it at 255)
                let s = self.sources(insn, if insn.op == 38 { 1 } else { 2 })?;
                let i = s[s.len() - 1];
                if i.ty != REG_CONSTINT {
                    return malformed("loop count is not an integer constant");
                }
                let count = self.prog.ints.get(&i.num).ok_or_else(|| {
                    DecompileError::Unsupported(format!("loop count i{} is not a literal", i.num))
                })?[0]
                    .clamp(0, 255);
                let v = format!("l{}", self.loops);
                self.loops += 1;
                self.line(&format!("for (int {v} = 0; {v} < {count}; {v}++) {{"));
                self.open()?;
            }
            39 | 29 | 43 => self.close()?,
            40 => {
                let s = self.sources(insn, 1)?;
                if s[0].ty != REG_CONSTBOOL {
                    return unsupported("if on a non-boolean register");
                }
                let b = *self.prog.bools.get(&s[0].num).ok_or_else(|| {
                    DecompileError::Unsupported(format!("b{} is not a literal", s[0].num))
                })?;
                self.line(&format!("if ({b}) {{"));
                self.open()?;
            }
            41 => {
                let s = self.sources(insn, 2)?;
                let c = self.compare(insn.control, s[0], s[1])?;
                self.line(&format!("if ({c}) {{"));
                self.open()?;
            }
            42 => {
                self.close()?;
                self.line("else {");
                self.open()?;
            }
            44 => self.line("break;"),
            45 => {
                let s = self.sources(insn, 2)?;
                let c = self.compare(insn.control, s[0], s[1])?;
                self.line(&format!("if ({c}) break;"));
            }
            66 => match insn.control {
                0 => self.texld(insn, "", 0)?,
                1 => self.texld(insn, "proj", 0)?,
                2 => self.texld(insn, "bias", 0)?,
                c => return malformed(format!("texld control {c}")),
            },
            88 => self.vector(insn, 3, |a| {
                format!("({} >= 0.0 ? {} : {})", a[0], a[1], a[2])
            })?,
            90 => {
                // dp2add: dot(src0.xy, src1.xy) + src2 (replicate)
                let (d, s) = self.operands(insn, 3)?;
                let (target, mask) = self.dst_target(d)?;
                let a = self.src_n(s[0], 2)?;
                let b = self.src_n(s[1], 2)?;
                let c = self.src_scalar(s[2])?;
                let e = self.broadcast(format!("dot({a}, {b}) + {c}"), mask.len());
                self.assign(d, &target, e);
            }
            91 => self.vector(insn, 1, |a| format!("ddx({})", a[0]))?,
            92 => self.vector(insn, 1, |a| format!("ddy({})", a[0]))?,
            93 => self.texld(insn, "grad", 2)?,
            95 => self.texld(insn, "lod", 0)?,
            op => return unsupported(format!("opcode {op}")),
        }
        Ok(())
    }

    /// Enter a flow-control block. D3D9 nests at most 24 `if`s and 4 loops; the cap keeps hostile bytecode from
    /// producing output quadratic in its length (every line is indented by the depth).
    fn open(&mut self) -> Result<(), DecompileError> {
        if self.depth >= MAX_DEPTH {
            return malformed(format!("flow control nested deeper than {MAX_DEPTH}"));
        }
        self.depth += 1;
        Ok(())
    }

    fn close(&mut self) -> Result<(), DecompileError> {
        if self.depth == 0 {
            return malformed("unbalanced flow control");
        }
        self.depth -= 1;
        self.line("}");
        Ok(())
    }
}

/// Decompile a Direct3D 9 pixel shader (`ps_2_0`, `ps_2_x` or `ps_3_0` bytecode) compiled from a MilkDrop warp
/// (`kind = PassKind::Warp`) or composite (`PassKind::Comp`) shader into preset shader text (`shader_body { ... }`,
/// `\n` line ends) for [`crate::translate`]. See the module docs for the form of the result.
pub fn decompile_d3d9_ps(bytecode: &[u8], kind: PassKind) -> Result<String, DecompileError> {
    let w = words(bytecode)?;
    let mut prog = Program {
        major: shader_model(&w)?,
        insns: Vec::new(),
        consts: BTreeMap::new(),
        ints: BTreeMap::new(),
        bools: BTreeMap::new(),
        samplers: BTreeMap::new(),
        sampler_dims: BTreeMap::new(),
        inputs: BTreeMap::new(),
    };
    scan(&w, &mut prog, kind)?;
    let mut e = Emitter {
        prog: &prog,
        out: String::new(),
        depth: 0,
        temps: BTreeSet::new(),
        locals: BTreeSet::new(),
        loops: 0,
        scratch: 0,
    };
    for insn in &prog.insns {
        e.insn(insn)?;
    }
    if e.depth != 0 {
        return malformed("unbalanced flow control");
    }
    let body = std::mem::take(&mut e.out);
    let mut out = String::from("shader_body\n{\n");
    for ((ty, num), init) in &prog.inputs {
        let prefix = if *ty == REG_INPUT { 'v' } else { 't' };
        let _ = writeln!(out, "    float4 {prefix}{num} = {init};");
    }
    for num in &e.locals {
        let v = match prog.consts.get(num) {
            Some(ConstReg::Local(v)) => *v,
            _ => [0.0; 4],
        };
        let _ = writeln!(
            out,
            "    float4 c{num} = float4({});",
            v.map(lit).join(", ")
        );
    }
    for num in &e.temps {
        let _ = writeln!(out, "    float4 r{num} = 0;");
    }
    out.push_str("    float4 oC0 = 0;\n");
    out.push_str(&body);
    out.push_str("    ret = oC0.xyz;\n}\n");
    Ok(out)
}
