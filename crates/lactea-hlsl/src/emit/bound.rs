//! Static bound on the loop iterations of a shader, so `Options::max_loop_iterations` guards only the shaders that need
//! it: an extra counter in a loop changes how drivers unroll and fold it, and with that the last bit of its results.
//!
//! The analysis ignores statement order: a variable is described by all the constants assigned to it and all the
//! constant steps (`n++`, `n += 2`) applied to it. A loop is bounded when its condition compares a local counter
//! that every iteration steps towards a bounded limit; anything it cannot describe makes the loop unbounded.

use super::undef::lvalue_base;
use super::*;

/// `f32` counters (`int` is emitted as `f32` too) keep advancing while they stay below this many steps from 0.
const MAX_STEPS: f64 = (1u32 << 22) as f64;

type Range = (f64, f64);

fn widen(r: &mut Option<Range>, x: f64) {
    let (lo, hi) = r.unwrap_or((x, x));
    *r = Some((lo.min(x), hi.max(x)));
}

/// Everything that is done to a variable, in any order.
#[derive(Clone, Copy, Default)]
struct Writes {
    consts: Option<Range>,
    steps: Option<Range>,
    fractional_step: bool,
    /// Declared as an `int`-like scalar: a fractional step may be truncated away.
    int: bool,
    unknown: bool,
}

struct Bounds<'a> {
    funcs: HashMap<&'a str, Vec<&'a Func>>,
    globals: HashMap<&'a str, Writes>,
    /// Bound of each function's body; `None` = unbounded, also while it is being computed (recursion).
    costs: HashMap<&'a str, Option<f64>>,
    /// `Options::projectm_flavor`: the emitter rounds float literals to 6 digits.
    pm_flavor: bool,
    /// Statements and calls being walked, like `Tr::depth`.
    depth: usize,
}

type Vars<'a> = HashMap<&'a str, Writes>;

/// Upper bound on the loop iterations one invocation of `PS` runs, nested loops multiplied; `None` if there is none.
pub(super) fn max_iterations(prog: &Program, pm_flavor: bool) -> Option<f64> {
    let mut b = Bounds {
        funcs: HashMap::new(),
        globals: HashMap::new(),
        costs: HashMap::new(),
        pm_flavor,
        depth: 0,
    };
    for f in &prog.funcs {
        b.funcs.entry(&f.name).or_default().push(f);
    }
    let mut all = Vars::new();
    for f in &prog.funcs {
        b.scan_func(f, &mut all);
    }
    let literal = |e| literal(e, pm_flavor);
    for d in &prog.globals {
        let mut w = all.get(d.name.as_str()).copied().unwrap_or_default();
        // without an initializer the value may come from the host (`time`, `q1`)
        match d.init.as_ref().and_then(literal) {
            Some(x) if is_number(&d.ty) => widen(&mut w.consts, x),
            _ => w.unknown = true,
        }
        // of two declarations the first wins, which may be a host uniform
        w.unknown |= b.globals.contains_key(d.name.as_str());
        b.globals.insert(&d.name, w);
    }
    // `fs_main` runs the initializers before `PS`
    let inits = b.exprs(prog.globals.iter().filter_map(|d| d.init.as_ref()))?;
    Some(inits + b.call("PS")?)
}

fn is_number(t: &Ty) -> bool {
    matches!(t, Ty::Sc(s) if *s != Sc::B)
}

/// The value of a literal as the emitter writes it: an `f32`, of 6 digits with `pm_flavor`.
fn literal(e: &Expr, pm_flavor: bool) -> Option<f64> {
    let x = match e {
        Expr::Float(x) if pm_flavor => round_literal_6(*x),
        Expr::Float(x) => f64::from(*x as f32),
        Expr::Int(i) => f64::from(*i as f32),
        Expr::Unary(UnOp::Neg, a) => -literal(a, pm_flavor)?,
        Expr::Unary(UnOp::Plus, a) => literal(a, pm_flavor)?,
        _ => return None,
    };
    x.is_finite().then_some(x)
}

/// The constant `e` adds to the variable `name`.
fn step_of(e: &Expr, pm_flavor: bool) -> Option<(&str, f64)> {
    match e {
        Expr::IncDec { inc, e, .. } => match &**e {
            Expr::Ident(n) => Some((n, if *inc { 1.0 } else { -1.0 })),
            _ => None,
        },
        Expr::Assign(Some(op @ (BinOp::Add | BinOp::Sub)), l, r) => match &**l {
            Expr::Ident(n) => {
                let x = literal(r, pm_flavor)?;
                Some((n, if *op == BinOp::Add { x } else { -x }))
            }
            _ => None,
        },
        _ => None,
    }
}

/// Every statement below `s` (itself included), and every expression in them.
fn walk<'e>(s: &'e Stmt, stmt: &mut impl FnMut(&'e Stmt), expr: &mut impl FnMut(&'e Expr)) {
    let mut stack = vec![s];
    while let Some(s) = stack.pop() {
        stmt(s);
        match s {
            Stmt::Block(v) => stack.extend(v),
            Stmt::Decl(ds) => ds
                .iter()
                .filter_map(|d| d.init.as_ref())
                .for_each(|e| walk_expr(e, expr)),
            Stmt::Expr(e) | Stmt::Return(Some(e)) => walk_expr(e, expr),
            Stmt::If(c, a, b) => {
                walk_expr(c, expr);
                stack.push(a);
                stack.extend(b.as_deref());
            }
            Stmt::For(i, c, st, b) => {
                stack.extend(i.as_deref());
                c.iter().chain(st).for_each(|e| walk_expr(e, expr));
                stack.push(b);
            }
            Stmt::While(c, b) | Stmt::DoWhile(b, c) => {
                walk_expr(c, expr);
                stack.push(b);
            }
            Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Discard | Stmt::Empty => {}
        }
    }
}

fn walk_expr<'e>(e: &'e Expr, f: &mut impl FnMut(&'e Expr)) {
    let mut stack = vec![e];
    while let Some(e) = stack.pop() {
        f(e);
        e.children(|c| stack.push(c));
    }
}

fn has_continue(s: &Stmt) -> bool {
    let mut found = false;
    walk(
        s,
        &mut |s| found |= matches!(s, Stmt::Continue),
        &mut |_| {},
    );
    found
}

/// Whether every iteration of a loop applies a step to `name`.
fn always_steps(name: &str, body: &Stmt, step: Option<&Expr>, pm_flavor: bool) -> bool {
    let steps = |e: &Expr| step_of(e, pm_flavor).is_some_and(|(n, _)| n == name);
    let in_header = step.is_some_and(|e| match e {
        Expr::Comma(v) => v.iter().any(steps),
        e => steps(e),
    });
    let top = match body {
        Stmt::Block(v) => v.as_slice(),
        s => std::slice::from_ref(s),
    };
    in_header || (top.iter().any(|s| matches!(s, Stmt::Expr(e) if steps(e))) && !has_continue(body))
}

impl<'a> Bounds<'a> {
    fn literal(&self, e: &Expr) -> Option<f64> {
        literal(e, self.pm_flavor)
    }

    fn scan_func(&self, f: &'a Func, vars: &mut Vars<'a>) {
        for p in &f.params {
            vars.entry(&p.name).or_default().unknown = true;
        }
        for s in &f.body {
            self.scan(s, vars);
        }
    }

    fn scan(&self, s: &'a Stmt, vars: &mut Vars<'a>) {
        let mut decls = Vec::new();
        let mut exprs = Vec::new();
        walk(
            s,
            &mut |s| {
                if let Stmt::Decl(ds) = s {
                    decls.extend(ds);
                }
            },
            &mut |e| exprs.push(e),
        );
        for d in decls {
            let w = vars.entry(&d.name).or_default();
            w.int |= d.ty == Ty::Sc(Sc::I);
            match d.init.as_ref().map_or(Some(0.0), |e| self.literal(e)) {
                Some(x) if is_number(&d.ty) => widen(&mut w.consts, x),
                _ => w.unknown = true,
            }
        }
        for e in exprs {
            self.scan_expr(e, vars);
        }
    }

    fn scan_expr(&self, e: &'a Expr, vars: &mut Vars<'a>) {
        if let Some((n, x)) = step_of(e, self.pm_flavor) {
            let w = vars.entry(n).or_default();
            widen(&mut w.steps, x);
            w.fractional_step |= x.fract() != 0.0;
            return;
        }
        match e {
            Expr::Assign(op, l, r) => {
                if let Some(n) = lvalue_base(l) {
                    let w = vars.entry(n).or_default();
                    match self.literal(r) {
                        Some(x) if op.is_none() && matches!(**l, Expr::Ident(_)) => {
                            widen(&mut w.consts, x)
                        }
                        _ => w.unknown = true,
                    }
                }
            }
            Expr::IncDec { e, .. } => {
                if let Some(n) = lvalue_base(e) {
                    vars.entry(n).or_default().unknown = true;
                }
            }
            Expr::Call(name, args) => {
                let writes = match self.funcs.get(name.as_str()) {
                    Some(fs) => fs.iter().any(|f| f.params.iter().any(|p| p.dir != Dir::In)),
                    None => matches!(name.as_str(), "sincos" | "modf" | "frexp"),
                };
                if writes {
                    for n in args.iter().filter_map(lvalue_base) {
                        vars.entry(n).or_default().unknown = true;
                    }
                }
            }
            _ => {}
        }
    }

    fn writes(&self, name: &str, vars: &Vars) -> Writes {
        let w = self.globals.get(name).or_else(|| vars.get(name)).copied();
        w.unwrap_or(Writes {
            unknown: true,
            ..Default::default()
        })
    }

    /// The values a loop limit may take.
    fn range(&self, e: &Expr, vars: &Vars) -> Option<Range> {
        if let Some(x) = self.literal(e) {
            return Some((x, x));
        }
        match e {
            Expr::Ident(n) => {
                let w = self.writes(n, vars);
                w.consts.filter(|_| !w.unknown && w.steps.is_none())
            }
            Expr::Call(n, a)
                if n == "saturate" && a.len() == 1 && !self.funcs.contains_key("saturate") =>
            {
                Some((0.0, 1.0))
            }
            Expr::Binary(op, a, b) => {
                let ((al, ah), (bl, bh)) = (self.range(a, vars)?, self.range(b, vars)?);
                let (lo, hi) = match op {
                    BinOp::Add => (al + bl, ah + bh),
                    BinOp::Sub => (al - bh, ah - bl),
                    BinOp::Mul => {
                        let p = [al * bl, al * bh, ah * bl, ah * bh];
                        (
                            p.iter().copied().fold(f64::INFINITY, f64::min),
                            p.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                        )
                    }
                    _ => return None,
                };
                // the shader rounds to `f32`, and a driver may reorder: the error scales with the largest operand
                let largest = [al, ah, bl, bh, lo, hi]
                    .iter()
                    .fold(0.0f64, |m, x| m.max(x.abs()));
                let err = largest * 4.0 * f64::from(f32::EPSILON);
                Some((lo - err, hi + err))
            }
            _ => None,
        }
    }

    /// Bound on the iterations of a loop that runs while `cond` holds.
    fn trips(
        &self,
        cond: &'a Expr,
        body: &'a Stmt,
        step: Option<&'a Expr>,
        vars: &Vars,
    ) -> Option<f64> {
        let Expr::Binary(op, a, b) = cond else {
            return None;
        };
        let (small, large) = match op {
            BinOp::And => {
                return match (
                    self.trips(a, body, step, vars),
                    self.trips(b, body, step, vars),
                ) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (x, y) => x.or(y),
                };
            }
            BinOp::Lt | BinOp::Le => (a, b),
            BinOp::Gt | BinOp::Ge => (b, a),
            _ => return None,
        };
        let up = self.counts(small, large, 1.0, vars);
        let (name, trips) = up.or_else(|| self.counts(large, small, -1.0, vars))?;
        // a counter the loop itself sets back never arrives
        let mut inside = Vars::new();
        self.scan(body, &mut inside);
        for e in std::iter::once(cond).chain(step) {
            walk_expr(e, &mut |e| self.scan_expr(e, &mut inside));
        }
        let w = inside.get(name)?;
        (w.consts.is_none() && !w.unknown && always_steps(name, body, step, self.pm_flavor))
            .then_some(trips)
    }

    /// `counter` as a local that only moves in direction `dir`, and the steps it needs to pass `limit`.
    fn counts<'e>(
        &self,
        counter: &'e Expr,
        limit: &Expr,
        dir: f64,
        vars: &Vars,
    ) -> Option<(&'e str, f64)> {
        let Expr::Ident(name) = counter else {
            return None;
        };
        let w = self.writes(name, vars);
        if w.unknown || self.globals.contains_key(name.as_str()) || (w.int && w.fractional_step) {
            return None;
        }
        let ((s0, s1), (c0, c1)) = (w.steps?, w.consts?);
        let step = (s0 * dir).min(s1 * dir);
        let (l0, l1) = self.range(limit, vars)?;
        let (start, end) = if dir > 0.0 { (c0, l1) } else { (-c1, -l0) };
        if step <= 0.0 || start.abs().max(end.abs()) + 1.0 > step * MAX_STEPS {
            return None;
        }
        // rounding can halve a step at worst; an `int` limit or start truncates by less than 1
        Some((name, 2.0 * ((end - start).max(0.0) + 1.0) / step + 1.0))
    }

    fn call(&mut self, name: &'a str) -> Option<f64> {
        if let Some(c) = self.costs.get(name) {
            return *c;
        }
        let Some(fs) = self.funcs.get(name).cloned() else {
            return Some(0.0);
        };
        if self.depth > MAX_ENTRY_DEPTH {
            return None;
        }
        self.costs.insert(name, None);
        self.depth += ENTRY_DEPTH;
        let worst = self.worst_body(fs);
        self.depth -= ENTRY_DEPTH;
        self.costs.insert(name, worst);
        worst
    }

    /// The bound of the most expensive of the overloads `fs`.
    fn worst_body(&mut self, fs: Vec<&'a Func>) -> Option<f64> {
        let mut worst = 0.0f64;
        for f in fs {
            let mut vars = Vars::new();
            self.scan_func(f, &mut vars);
            let mut sum = 0.0;
            for s in &f.body {
                sum += self.stmt(s, &vars)?;
            }
            worst = worst.max(sum);
        }
        Some(worst)
    }

    fn exprs(&mut self, es: impl IntoIterator<Item = &'a Expr>) -> Option<f64> {
        let mut calls = Vec::new();
        for e in es {
            walk_expr(e, &mut |e| {
                if let Expr::Call(n, _) = e {
                    calls.push(n.as_str());
                }
            });
        }
        calls.into_iter().map(|n| self.call(n)).sum()
    }

    fn stmt(&mut self, s: &'a Stmt, vars: &Vars) -> Option<f64> {
        self.depth += 1;
        let n = self.stmt_inner(s, vars);
        self.depth -= 1;
        n
    }

    fn stmt_inner(&mut self, s: &'a Stmt, vars: &Vars) -> Option<f64> {
        match s {
            Stmt::Block(v) => v.iter().map(|s| self.stmt(s, vars)).sum(),
            Stmt::Decl(ds) => self.exprs(ds.iter().filter_map(|d| d.init.as_ref())),
            Stmt::Expr(e) | Stmt::Return(Some(e)) => self.exprs([e]),
            Stmt::If(c, a, b) => {
                let c = self.exprs([c])?;
                let a = self.stmt(a, vars)?;
                let b = b.as_deref().map_or(Some(0.0), |b| self.stmt(b, vars))?;
                Some(c + a.max(b))
            }
            Stmt::For(init, cond, step, body) => {
                let trips = self.trips(cond.as_ref()?, body, step.as_ref(), vars)?;
                let init = init.as_deref().map_or(Some(0.0), |i| self.stmt(i, vars))?;
                let head = self.exprs(cond.iter().chain(step))?;
                Some(init + head + trips * (1.0 + head + self.stmt(body, vars)?))
            }
            Stmt::While(cond, body) | Stmt::DoWhile(body, cond) => {
                let trips = 1.0 + self.trips(cond, body, None, vars)?;
                let head = self.exprs([cond])?;
                Some(head + trips * (1.0 + head + self.stmt(body, vars)?))
            }
            Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Discard | Stmt::Empty => {
                Some(0.0)
            }
        }
    }
}
