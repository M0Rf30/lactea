//! HLSL intrinsic functions -> WGSL.

use super::expr::paren;
use super::*;

impl Tr<'_> {
    fn args_v(&mut self, args: &[Expr]) -> R<Vec<V>> {
        let refs: Vec<&Expr> = args.iter().collect();
        self.eval_args(&refs)
    }

    /// Convert all operands to one common type (scalar splat / vector truncation / kind promotion).
    fn unify_all(&mut self, vs: &[V], force_float: bool) -> R<(Vec<String>, Ty)> {
        let mut ty = vs[0].ty.clone();
        for v in &vs[1..] {
            ty = self.common(&ty, &v.ty, false)?;
        }
        if vs.len() == 1 {
            ty = self.common(&ty, &ty, false)?;
        }
        if force_float {
            ty = fl(&ty);
        }
        let mut out = Vec::new();
        for v in vs {
            out.push(self.conv(v, &ty)?);
        }
        Ok((out, ty))
    }

    fn need(&self, name: &str, args: &[Expr], n: usize) -> R<()> {
        if args.len() != n {
            return terr(format!(
                "`{name}` expects {n} arguments, got {}",
                args.len()
            ));
        }
        Ok(())
    }

    fn sampler_of(&mut self, e: &Expr, is3d: bool) -> R<String> {
        let v = self.expr(e)?;
        match v.ty {
            Ty::Sampler(_) => {
                if is3d {
                    self.used_samplers.insert(v.s.clone(), true);
                }
                Ok(v.s)
            }
            _ => terr("first argument of a texture lookup must be a sampler"),
        }
    }

    pub fn intrinsic(&mut self, name: &str, args: &[Expr]) -> R<V> {
        // texture lookups
        let tex = match name {
            "tex2D" | "tex2d" => Some((false, "")),
            "tex2Dlod" => Some((false, "lod")),
            "tex2Dbias" => Some((false, "bias")),
            "tex2Dproj" => Some((false, "proj")),
            "tex2Dgrad" => Some((false, "grad")),
            "tex3D" | "tex3d" => Some((true, "")),
            "tex3Dlod" => Some((true, "lod")),
            "tex3Dbias" => Some((true, "bias")),
            "tex3Dproj" => Some((true, "proj")),
            "tex3Dgrad" => Some((true, "grad")),
            _ => None,
        };
        if let Some((is3d, kind)) = tex {
            return self.tex_lookup(name, args, is3d, kind);
        }
        match name {
            // ---- component-wise unary ----
            "abs" | "sign" => {
                self.need(name, args, 1)?;
                let v = self.expr(&args[0])?;
                let keep_int = v.ty.sc() == Some(Sc::I);
                let ty = if keep_int {
                    Ty::vec(Sc::I, v.ty.dim())
                } else {
                    fl(&v.ty)
                };
                let s = self.conv(&v, &ty)?;
                Ok(V::new(format!("{name}({s})"), ty))
            }
            "acos" | "asin" | "atan" | "ceil" | "cos" | "cosh" | "exp" | "exp2" | "floor"
            | "log" | "log2" | "sin" | "sinh" | "sqrt" | "tan" | "tanh" | "trunc" | "degrees"
            | "radians" | "saturate" | "frac" | "rsqrt" | "ddx" | "ddy" | "fwidth" | "round"
            | "log10" | "ddx_coarse" | "ddy_coarse" | "ddx_fine" | "ddy_fine" => {
                self.need(name, args, 1)?;
                let v = self.expr(&args[0])?;
                let ty = fl(&v.ty);
                if !v.ty.is_numeric_like() {
                    return terr(format!("`{name}` on {}", v.ty.name()));
                }
                let mut s = self.conv(&v, &ty)?;
                // D3DX folds a literal argument exactly; only the run-time curve is the approximation
                let literal_arg = self.d3d9_float_rules && is_const_text(&s);
                if matches!(
                    name,
                    "acos" | "asin" | "exp" | "exp2" | "log" | "log2" | "log10" | "rsqrt" | "sqrt"
                ) {
                    s = self.runtime_args(&[s], &ty).remove(0);
                }
                let out = match name {
                    "frac" => format!("fract({s})"),
                    // asin/acos beyond [-1,1]: projectM's GLSL generator (`GLSLGenerator.cpp`, `m_asinFunction` /
                    // `m_acosFunction`) substitutes a polynomial that "qualitatively matches DX9"; inside it is the plain
                    // function. The D3D9 rules (MD2 / MD3) are what that polynomial approximates, so they use it too.
                    "asin" | "acos" if self.d3d9_float_rules => {
                        return Ok(self.asin_acos_d3d9(name, s, ty, literal_arg));
                    }
                    "log2" | "log" | "log10" if self.d3d9_float_rules => {
                        // D3DX9: `log2(0)` is -FLT_MAX, not -inf; `log` / `log10` are `log2` scaled, so they are finite too
                        let w = wgsl_ty(&ty);
                        let a = self.bind(V::new(format!("abs({s})"), ty.clone())).s;
                        let l =
                            format!("select(log2({a}), {w}(-3.4028235e38f), ({a} == {w}(0.0f)))");
                        match name {
                            "log2" => l,
                            "log" => format!("({l} * {})", fmt_f32(std::f64::consts::LN_2)),
                            _ => format!("({l} * {})", fmt_f32(std::f64::consts::LOG10_2)),
                        }
                    }
                    "asin" | "acos" if self.pm_flavor => {
                        let t = self.bind(V::new(s, ty.clone())).s;
                        let one = format!("{}(1.0f)", wgsl_ty(&ty));
                        let k = "0.39269908169872415f";
                        let outside = if name == "asin" {
                            format!("(({k} * sign({t})) * (abs({t}) - 3.0f) * (abs({t}) - 3.0f))")
                        } else {
                            format!(
                                "({k} * (4.0f - (sign({t}) * (abs({t}) - 3.0f)) * (abs({t}) - 3.0f)))"
                            )
                        };
                        format!("select({name}({t}), {outside}, (abs({t}) > {one}))")
                    }
                    // projectM's GLSL generator (hlslparser) wraps these in abs(): D3D9 sm3 takes |x| for
                    // rsqrt/sqrt/log/log2/log10 instead of returning NaN (projectM issue #724).
                    "rsqrt" => format!("inverseSqrt(abs({s}))"),
                    "sqrt" | "log" | "log2" => format!("{name}(abs({s}))"),
                    "log10" => format!("(log(abs({s})) / log(10.0f))"),
                    "ddx" | "ddx_coarse" => format!("dpdx({s})"),
                    "ddy" | "ddy_coarse" => format!("dpdy({s})"),
                    "ddx_fine" => format!("dpdxFine({s})"),
                    "ddy_fine" => format!("dpdyFine({s})"),
                    // D3D9 round() is floor(x + 0.5) (half rounds up), unlike WGSL's round-half-even
                    "round" => format!("floor({s} + {}(0.5f))", wgsl_ty(&ty)),
                    _ => format!("{name}({s})"),
                };
                Ok(V::new(out, ty))
            }
            "isnan" | "isinf" | "isfinite" => {
                self.need(name, args, 1)?;
                let v = self.expr(&args[0])?;
                let ty = Ty::vec(Sc::F, v.ty.dim());
                let s = self.conv(&v, &ty)?;
                let t = self.bind(V::new(s, ty.clone()));
                let m = format!("{}(3.4028235e38f)", wgsl_ty(&ty));
                let out = match name {
                    "isnan" => format!("({} != {})", t.s, t.s),
                    "isinf" => format!("(abs({}) > {m})", t.s),
                    _ => format!("(abs({}) <= {m})", t.s),
                };
                Ok(V::new(out, Ty::vec(Sc::B, ty.dim())))
            }
            // ---- binary / ternary component-wise ----
            "atan2" | "pow" | "fmod" | "step" | "min" | "max" => {
                self.need(name, args, 2)?;
                let vs = self.args_v(args)?;
                let keep_int =
                    matches!(name, "min" | "max") && vs.iter().all(|v| v.ty.sc() == Some(Sc::I));
                let (mut s, mut ty) = self.unify_all(&vs, !keep_int)?;
                if keep_int {
                    ty = Ty::vec(Sc::I, ty.dim());
                }
                if name == "pow"
                    && self.d3d9_float_rules
                    && let Some(n) = literal_integer(&args[1])
                    && n.abs() <= POW_EXPAND_MAX
                {
                    let base = self.runtime_args(&s[..1], &ty).remove(0);
                    return self.pow_int_d3d9(base, ty, n);
                }
                if matches!(name, "pow" | "fmod") {
                    s = self.runtime_args(&s, &ty);
                }
                if name == "atan2" && self.d3d9_float_rules {
                    // D3D9 `atan2(0, 0)` is 0 (WGSL leaves it undefined)
                    let (y, x) = (
                        self.bind(V::new(s[0].clone(), ty.clone())).s,
                        self.bind(V::new(s[1].clone(), ty.clone())).s,
                    );
                    let z = format!("{}(0.0f)", wgsl_ty(&ty));
                    return Ok(V::new(
                        format!("select(atan2({y}, {x}), {z}, (({y} == {z}) & ({x} == {z})))"),
                        ty,
                    ));
                }
                let out = match name {
                    "fmod" if self.floor_mod && ty.sc() == Some(Sc::F) => {
                        return Ok(self.floor_mod_expr(s[0].clone(), s[1].clone(), ty));
                    }
                    "fmod" => format!("({} % {})", s[0], s[1]),
                    // hlslparser: `pow(abs(x), y)`, except a literal exponent of 1 which returns x unchanged
                    // (also for negative x, where an unoptimised pow would be NaN).
                    "pow" if exponent_is_one(&args[1]) => s[0].clone(),
                    "pow" => format!("pow(abs({}), {})", s[0], s[1]),
                    _ => format!("{name}({}, {})", s[0], s[1]),
                };
                Ok(V::new(out, ty))
            }
            "lerp" | "smoothstep" | "clamp" | "mad" => {
                self.need(name, args, 3)?;
                let vs = self.args_v(args)?;
                let keep_int = name == "clamp" && vs.iter().all(|v| v.ty.sc() == Some(Sc::I));
                let (mut s, mut ty) = self.unify_all(&vs, !keep_int)?;
                if keep_int {
                    ty = Ty::vec(Sc::I, ty.dim());
                }
                if name == "clamp" {
                    s = self.runtime_args(&s, &ty);
                }
                if name == "smoothstep" && self.d3d9_float_rules {
                    return self.smoothstep_d3d9(&s, ty);
                }
                if self.d3d9_float_rules && matches!(name, "lerp" | "mad") {
                    // D3D9 `lrp` is `x + a * (y - x)` and `mad` `a * b + c`, both with the D3D9 product
                    let [a, b, c] = [0, 1, 2].map(|i| V::new(s[i].clone(), ty.clone()));
                    return if name == "lerp" {
                        let x = self.bind(a);
                        let d = self.binary(BinOp::Sub, b, x.clone())?;
                        let p = self.binary(BinOp::Mul, c, d)?;
                        self.binary(BinOp::Add, x, p)
                    } else {
                        let p = self.binary(BinOp::Mul, a, b)?;
                        self.binary(BinOp::Add, p, c)
                    };
                }
                let out = match name {
                    "lerp" => format!("mix({}, {}, {})", s[0], s[1], s[2]),
                    "mad" => format!("({} * {} + {})", s[0], s[1], s[2]),
                    // WGSL `clamp` is undefined for lo > hi; D3D is `min(max(x, lo), hi)`
                    "clamp" => format!("min(max({}, {}), {})", s[0], s[1], s[2]),
                    _ => format!("{name}({}, {}, {})", s[0], s[1], s[2]),
                };
                Ok(V::new(out, ty))
            }
            // ---- vector math ----
            "length" => {
                self.need(name, args, 1)?;
                let v = self.expr(&args[0])?;
                let ty = Ty::vec(Sc::F, v.ty.dim());
                let s = self.conv(&v, &ty)?;
                let s = self.runtime_args(&[s], &ty).remove(0);
                Ok(V::new(
                    if ty.dim() == 1 {
                        format!("abs({s})")
                    } else {
                        format!("length({s})")
                    },
                    Ty::F,
                ))
            }
            "normalize" => {
                self.need(name, args, 1)?;
                let v = self.expr(&args[0])?;
                let ty = fl(&v.ty);
                let s = self.conv(&v, &ty)?;
                let s = self.runtime_args(&[s], &ty).remove(0);
                if ty.dim() > 1 && self.d3d9_float_rules {
                    // D3D9 `normalize(0)` is the zero vector, not NaN
                    let t = self.bind(V::new(s, ty.clone())).s;
                    let z = format!("{}(0.0f)", wgsl_ty(&ty));
                    return Ok(V::new(
                        format!("select(normalize({t}), {z}, (dot({t}, {t}) == 0.0f))"),
                        ty,
                    ));
                }
                Ok(V::new(
                    if ty.dim() == 1 {
                        format!("sign({s})")
                    } else {
                        format!("normalize({s})")
                    },
                    ty,
                ))
            }
            "distance" | "dot" => {
                self.need(name, args, 2)?;
                let vs = self.args_v(args)?;
                let (s, ty) = self.unify_all(&vs, true)?;
                let s = if name == "distance" {
                    self.runtime_args(&s, &ty)
                } else {
                    s
                };
                if name == "dot" && self.d3d9_float_rules {
                    let [a, b] = [0, 1].map(|i| V::new(s[i].clone(), ty.clone()));
                    if ty.dim() == 1 {
                        return self.binary(BinOp::Mul, a, b);
                    }
                    // D3D9 `dp*`: a component meeting a zero in the other operand contributes 0
                    let (a, b) = (self.bind(a).s, self.bind(b).s);
                    let zero = format!("{}(0.0f)", wgsl_ty(&ty));
                    return Ok(V::new(
                        format!(
                            "dot(select({a}, {zero}, ({b} == {zero})), select({b}, {zero}, ({a} == {zero})))"
                        ),
                        Ty::F,
                    ));
                }
                let out = match (name, ty.dim()) {
                    ("dot", 1) => format!("({} * {})", s[0], s[1]),
                    ("distance", 1) => format!("abs({} - {})", s[0], s[1]),
                    _ => format!("{name}({}, {})", s[0], s[1]),
                };
                Ok(V::new(out, Ty::F))
            }
            "cross" | "reflect" => {
                self.need(name, args, 2)?;
                let vs = self.args_v(args)?;
                let (s, ty) = self.unify_all(&vs, true)?;
                if name == "cross" && ty != Ty::vec(Sc::F, 3) {
                    return terr("cross() needs float3 arguments");
                }
                Ok(V::new(format!("{name}({}, {})", s[0], s[1]), ty))
            }
            "refract" => {
                self.need(name, args, 3)?;
                let vs = self.args_v(args)?;
                let (s, ty) = self.unify_all(&vs[..2], true)?;
                let eta = self.conv(&vs[2], &Ty::F)?;
                Ok(V::new(format!("refract({}, {}, {eta})", s[0], s[1]), ty))
            }
            "rcp" => {
                self.need(name, args, 1)?;
                let v = self.expr(&args[0])?;
                let ty = fl(&v.ty);
                let s = self.conv(&v, &ty)?;
                if self.d3d9_float_rules {
                    return Ok(self.div_d3d9("1.0f".into(), s, &Ty::F, &ty, ty.clone(), false));
                }
                self.binary(BinOp::Div, V::new("1.0f", Ty::F), V::new(s, ty))
            }
            "ldexp" => {
                self.need(name, args, 2)?;
                let vs = self.args_v(args)?;
                let (s, ty) = self.unify_all(&vs, true)?;
                let s = self.runtime_args(&s, &ty);
                let p = V::new(format!("exp2({})", s[1]), ty.clone());
                self.binary(BinOp::Mul, V::new(s[0].clone(), ty), p)
            }
            "faceforward" => {
                self.need(name, args, 3)?;
                let vs = self.args_v(args)?;
                let (s, ty) = self.unify_all(&vs, true)?;
                // n * sign(-dot(i, ng)), with 0 counting as "not facing" like `dot(ng, i) < 0 ? n : -n`
                let out = if ty.dim() == 1 {
                    let (n, i, g) = (&s[0], &s[1], &s[2]);
                    format!("select(-({n}), {n}, (({g} * {i}) < 0.0f))")
                } else {
                    format!("faceForward({}, {}, {})", s[0], s[1], s[2])
                };
                Ok(V::new(out, ty))
            }
            "any" | "all" => {
                self.need(name, args, 1)?;
                let v = self.expr(&args[0])?;
                let bt = Ty::vec(Sc::B, v.ty.dim());
                let s = self.conv(&v, &bt)?;
                Ok(V::new(
                    if bt.dim() == 1 {
                        s
                    } else {
                        format!("{name}({s})")
                    },
                    Ty::B,
                ))
            }
            "transpose" => {
                self.need(name, args, 1)?;
                let v = self.expr(&args[0])?;
                match v.ty {
                    Ty::Mat(r, c) => Ok(V::new(format!("transpose({})", v.s), Ty::Mat(c, r))),
                    _ => terr("transpose() needs a matrix"),
                }
            }
            "mul" => {
                self.need(name, args, 2)?;
                let vs = self.args_v(args)?;
                self.mul(vs[0].clone(), vs[1].clone())
            }
            "sincos" => {
                self.need(name, args, 3)?;
                let x = self.expr(&args[0])?;
                let ty = Ty::vec(Sc::F, x.ty.dim());
                let xs = self.conv(&x, &ty)?;
                // out arguments are written on return: both results read the incoming `x`, even if it aliases one
                let t = self.freeze(V::new(xs, ty.clone()));
                let (ls, lc) = (self.lvalue(&args[1])?, self.lvalue(&args[2])?);
                let s = self.conv(&V::new(format!("sin({})", t.s), ty.clone()), &ls.ty)?;
                self.store(&ls, &s)?;
                let c = self.conv(&V::new(format!("cos({})", t.s), ty), &lc.ty)?;
                self.store(&lc, &c)?;
                Ok(V::new("", Ty::Void))
            }
            "modf" => {
                self.need(name, args, 2)?;
                let x = self.expr(&args[0])?;
                let mut ty = fl(&x.ty);
                let xs = self.conv(&x, &ty)?;
                let mut t = self.freeze(V::new(xs, ty.clone()));
                let lv = self.lvalue(&args[1])?;
                if self.d3d9_float_rules && ty.dim() > 1 && matches!(lv.ty, Ty::Vec(_, 1)) {
                    // D3DX: a `float1` integral part makes the whole call one component wide
                    ty = Ty::Vec(Sc::F, 1);
                    t = V::new(format!("{}.x", mp(&t.s)), ty.clone());
                }
                let ip = self.conv(&V::new(format!("trunc({})", t.s), ty.clone()), &lv.ty)?;
                self.store(&lv, &ip)?;
                Ok(V::new(format!("({} - trunc({}))", t.s, t.s), ty))
            }
            "clip" => {
                self.need(name, args, 1)?;
                let v = self.expr(&args[0])?;
                let ty = Ty::vec(Sc::F, v.ty.dim());
                let s = self.conv(&v, &ty)?;
                let cond = if ty.dim() == 1 {
                    format!("{s} < 0.0f")
                } else {
                    format!("any({s} < {}(0.0f))", wgsl_ty(&ty))
                };
                self.open(format!("if ({cond}) {{"));
                self.line("discard;");
                self.close();
                Ok(V::new("", Ty::Void))
            }
            _ => Err(TranslateError::Unsupported(format!(
                "unknown function or intrinsic `{name}`"
            ))),
        }
    }

    /// D3DX9 `asin` / `acos` of a run-time value: the runtime curve over the whole range,
    /// `t = |x|; a = (((-0.0187293 t + 0.0742610) t - 0.2121144) t + 1.5707288) sqrt(|1 - t|)`,
    /// `acos = x < 0 ? pi - a : a`, `asin = pi/2 - acos`. A literal argument inside `[-1, 1]` is folded exactly.
    fn asin_acos_d3d9(&mut self, name: &str, s: String, ty: Ty, literal: bool) -> V {
        use std::f64::consts::{FRAC_PI_2, PI};
        let w = wgsl_ty(&ty);
        let x = self.bind(V::new(s, ty.clone())).s;
        let t = self.bind(V::new(format!("abs({x})"), ty.clone())).s;
        let c = |v: f64| fmt_f32(v);
        let p = format!(
            "((({} * {t} + {}) * {t} - {}) * {t} + {})",
            c(-0.0187293),
            c(0.0742610),
            c(0.2121144),
            c(1.5707288)
        );
        let a = self
            .bind(V::new(
                format!("({p} * sqrt(abs({w}(1.0f) - {t})))"),
                ty.clone(),
            ))
            .s;
        let curve = if name == "acos" {
            format!("select({a}, ({} - {a}), ({x} < {w}(0.0f)))", c(PI))
        } else {
            format!(
                "({} - select({a}, ({} - {a}), ({x} < {w}(0.0f))))",
                c(FRAC_PI_2),
                c(PI)
            )
        };
        let out = if literal {
            format!("select({name}({x}), {curve}, ({t} > {w}(1.0f)))")
        } else {
            curve
        };
        V::new(out, ty)
    }

    /// D3DX9 `pow(x, n)` with a literal integer `n`: signed products (the sign of a negative base survives for odd
    /// `n`), a reciprocal for a negative `n`.
    fn pow_int_d3d9(&mut self, base: String, ty: Ty, n: i64) -> R<V> {
        if n == 0 {
            return Ok(V::new(format!("{}(1.0f)", wgsl_ty(&ty)), ty));
        }
        let x = self.bind(V::new(base, ty));
        let mut p = x.clone();
        for _ in 1..n.abs() {
            p = self.binary(BinOp::Mul, p, x.clone())?;
        }
        if n < 0 {
            p = self.binary(BinOp::Div, V::new("1.0f", Ty::F), p)?;
        }
        Ok(p)
    }

    /// WGSL const-evaluation rejects an intrinsic whose literal arguments fold to inf / NaN or leave its domain
    /// (`log(0)`, `exp(100)`, `fmod(1, 0)`, `clamp(x, 1, 0)`), while HLSL yields the IEEE value. When every argument
    /// is a constant expression each goes through a `var`, which is read at run time; with any non-constant argument
    /// the text is returned unchanged.
    fn runtime_args(&mut self, s: &[String], ty: &Ty) -> Vec<String> {
        if !s.iter().all(|a| is_const_text(a)) {
            return s.to_vec();
        }
        s.iter()
            .map(|a| {
                let v = self.fresh("rt");
                self.line(format!("var {v}: {} = {a};", wgsl_ty(ty)));
                v
            })
            .collect()
    }

    /// D3D9 `smoothstep(e0, e1, x)`: `t = saturate((x - e0) / (e1 - e0)); t * t * (3 - 2t)`, defined for `e0 > e1`
    /// too (WGSL leaves that undefined).
    fn smoothstep_d3d9(&mut self, s: &[String], ty: Ty) -> R<V> {
        let v = |i: usize| V::new(s[i].clone(), ty.clone());
        let (e0, e1, x) = (self.bind(v(0)), self.bind(v(1)), self.bind(v(2)));
        let num = self.binary(BinOp::Sub, x, e0.clone())?;
        let den = self.binary(BinOp::Sub, e1, e0)?;
        let q = self.binary(BinOp::Div, num, den)?;
        let w = wgsl_ty(&ty);
        let t = self.bind(V::new(
            format!("clamp({}, {w}(0.0f), {w}(1.0f))", q.s),
            ty.clone(),
        ));
        Ok(V::new(
            format!("({0} * {0} * (3.0f - 2.0f * {0}))", t.s),
            ty,
        ))
    }

    fn mul(&mut self, a: V, b: V) -> R<V> {
        match (&a.ty, &b.ty) {
            (Ty::Sc(_), _) | (_, Ty::Sc(_)) => {
                // hlslparser writes `mul(a, b)` as a plain `((a)*(b))`, not `mult()`
                self.plain_mul = true;
                let v = self.binary(BinOp::Mul, a, b);
                self.plain_mul = false;
                v
            }
            (Ty::Vec(..), Ty::Vec(..)) => {
                let (s, ty) = self.unify_all(&[a, b], true)?;
                if ty.dim() == 1 {
                    return Ok(V::new(format!("({} * {})", s[0], s[1]), Ty::F));
                }
                Ok(V::new(format!("dot({}, {})", s[0], s[1]), Ty::F))
            }
            (Ty::Vec(_, n), Ty::Mat(r, c)) => {
                // HLSL implicitly truncates the matrix (drops trailing rows) when the vector is shorter,
                // e.g. mul(float3, float4x3) == mul(float3, (float3x3)m)
                let (mv, r2) = if n < r {
                    (self.conv_v(&b, &Ty::Mat(*n, *c))?, *n)
                } else {
                    (b.clone(), *r)
                };
                let s = self.conv(&a, &Ty::vec(Sc::F, r2))?;
                Ok(V::new(format!("({s} * {})", mv.s), Ty::vec(Sc::F, *c)))
            }
            (Ty::Mat(r, c), Ty::Vec(_, n)) => {
                let (mv, c2) = if n < c {
                    (self.conv_v(&a, &Ty::Mat(*r, *n))?, *n)
                } else {
                    (a.clone(), *c)
                };
                let s = self.conv(&b, &Ty::vec(Sc::F, c2))?;
                Ok(V::new(format!("({} * {s})", mv.s), Ty::vec(Sc::F, *r)))
            }
            (Ty::Mat(r, k1), Ty::Mat(k2, c)) if k1 == k2 => {
                Ok(V::new(format!("({} * {})", a.s, b.s), Ty::Mat(*r, *c)))
            }
            _ => terr(format!(
                "mul({}, {}) not supported",
                a.ty.name(),
                b.ty.name()
            )),
        }
    }

    fn tex_lookup(&mut self, name: &str, args: &[Expr], is3d: bool, kind: &str) -> R<V> {
        let want = if kind == "grad" { 4 } else { 2 };
        self.need(name, args, want)?;
        let samp = self.sampler_of(&args[0], is3d)?;
        if self.is_fft_sampler(&samp) {
            if is3d {
                return terr("`sampler_fft` is a 2D texture: `tex3D` is not valid on it");
            }
            return self.fft_lookup(&samp, args, kind);
        }
        let cdim: u8 = if is3d { 3 } else { 2 };
        let t = format!("tex_{samp}");
        let s = format!("smp_{samp}");
        let out = V::new("", Ty::vec(Sc::F, 4));
        let cv = self.expr(&args[1])?;
        let res = match kind {
            "" | "grad" => {
                let c = self.conv(&cv, &Ty::vec(Sc::F, cdim))?;
                if kind == "grad" {
                    let dx = self.expr(&args[2])?;
                    let dy = self.expr(&args[3])?;
                    let dxs = self.conv(&dx, &Ty::vec(Sc::F, cdim))?;
                    let dys = self.conv(&dy, &Ty::vec(Sc::F, cdim))?;
                    format!("textureSampleGrad({t}, {s}, {c}, {dxs}, {dys})")
                } else {
                    format!("textureSample({t}, {s}, {c})")
                }
            }
            _ => {
                let c4 = self.conv(&cv, &Ty::vec(Sc::F, 4))?;
                let c = self.bind(V::new(c4, Ty::vec(Sc::F, 4)));
                let xyz = if is3d { "xyz" } else { "xy" };
                match kind {
                    "lod" => format!(
                        "textureSampleLevel({t}, {s}, {}.{xyz}, {}.w)",
                        paren(&c.s),
                        paren(&c.s)
                    ),
                    "bias" => format!(
                        "textureSampleBias({t}, {s}, {}.{xyz}, {}.w)",
                        paren(&c.s),
                        paren(&c.s)
                    ),
                    _ => format!(
                        "textureSample({t}, {s}, {}.{xyz} / {}.w)",
                        paren(&c.s),
                        paren(&c.s)
                    ),
                }
            }
        };
        Ok(V::new(res, out.ty))
    }
}

/// Largest `|n|` for which `pow(x, n)` with a literal integer exponent is expanded into products.
const POW_EXPAND_MAX: i64 = 16;

/// An integer-valued numeric literal exponent (optionally signed).
fn literal_integer(e: &Expr) -> Option<i64> {
    match e {
        Expr::Int(v) => Some(*v),
        Expr::Float(v) if v.fract() == 0.0 && v.abs() < 1e6 => Some(*v as i64),
        Expr::Unary(UnOp::Plus, e) => literal_integer(e),
        Expr::Unary(UnOp::Neg, e) => literal_integer(e).map(|v| -v),
        _ => None,
    }
}

/// `hlslparser` (projectM) replaces `pow(x, 1)` / `pow(x, 1.0)` with `x` when the exponent is a literal one.
fn exponent_is_one(e: &Expr) -> bool {
    match e {
        Expr::Float(v) => *v == 1.0,
        Expr::Int(v) => *v == 1,
        Expr::Bool(b) => *b,
        _ => false,
    }
}

/// Whether an emitted operand is built from numeric literals and `vecN<f32>` constructors only.
pub(super) fn is_const_text(s: &str) -> bool {
    let mut any = false;
    let mut tok = String::new();
    for c in s.chars().chain(std::iter::once(' ')) {
        if c.is_ascii_alphanumeric() || c == '_' || c == '.' {
            tok.push(c);
            continue;
        }
        if !tok.is_empty() {
            let first = tok.as_bytes()[0];
            if first.is_ascii_digit() || first == b'.' {
                any = true;
            } else if !matches!(tok.as_str(), "vec2" | "vec3" | "vec4" | "f32") {
                return false;
            }
            tok.clear();
        }
        if !matches!(c, ' ' | '(' | ')' | ',' | '<' | '>' | '-' | '+' | '*' | '/') {
            return false;
        }
    }
    any
}
