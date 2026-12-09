//! Lane-parallel evaluation: one program over many independent runs (mesh vertices, wave points).
//!
//! [`Context::run_lanes`] has the semantics of a loop that, for every lane, sets the input
//! variables, runs the program and reads the output variables.  When the program cannot tell
//! that loop from a parallel one it is evaluated node by node over [`W`] lanes at once, which
//! takes the per-node dispatch of the tree interpreter out of the per-lane cost and lets the
//! arithmetic vectorise.  Every lane computes exactly the `f64` operations the scalar
//! interpreter performs for that run, so the results are bit-identical.
//!
//! A program qualifies ([`Plan`]) when it only uses value-semantic nodes without effects outside
//! its context's variables (no memory, registers written, `rand`, loops or exact-tree
//! fallbacks), and at run time when no lane can observe an earlier lane: every variable that may
//! be read before the program wrote it in the same run is an input or never written, and every
//! output is an input, written on every path, or never written.  Branches are evaluated under a
//! lane mask: all lanes compute (the nodes are pure), only the active ones store.

use crate::context::{Context, Program, Var};
use crate::eval::{CLOSE, assign_op, b2f, bin, cond_true, div, if_cond, or_lhs_false};
use crate::fast::{FNode, Opd};
use crate::ns;
use crate::tree::{BinOp, Step, UnOp};
use std::collections::BTreeSet;

/// Lanes evaluated together; a lane mask is one `u64`.
const W: usize = 64;

type Col = [f64; W];

/// One input of [`Context::run_lanes`].
#[derive(Clone, Copy, Debug)]
pub enum Lane<'a> {
    /// One value per lane (at least as many values as lanes).
    Each(&'a [f64]),
    /// The same value in every lane.
    All(f64),
}

impl Lane<'_> {
    fn at(&self, i: usize) -> f64 {
        match self {
            Lane::Each(v) => v.get(i).copied().unwrap_or(0.0),
            Lane::All(x) => *x,
        }
    }
}

/// What lane-parallel evaluation needs to know about a program, from [`Plan::of`] (the default
/// is that of an empty program).
#[derive(Debug, Default)]
pub(crate) struct Plan {
    /// Every context variable the program reads or writes.
    vars: Box<[u32]>,
    /// Variables that may be read before the program wrote them in the same run.
    exposed: Box<[u32]>,
    /// Variables the program may write.
    written: Box<[u32]>,
    /// Variables the program writes on every path.
    definite: Box<[u32]>,
}

#[derive(Default)]
struct Scan {
    vars: BTreeSet<u32>,
    exposed: BTreeSet<u32>,
    written: BTreeSet<u32>,
}

impl Scan {
    fn read(&mut self, i: u32, defined: &BTreeSet<u32>) {
        self.vars.insert(i);
        if !defined.contains(&i) {
            self.exposed.insert(i);
        }
    }

    fn write(&mut self, i: u32, defined: &mut BTreeSet<u32>) {
        self.vars.insert(i);
        self.written.insert(i);
        defined.insert(i);
    }

    fn opd(&mut self, o: &Opd, d: &mut BTreeSet<u32>) -> bool {
        match o {
            Opd::C(_) => true,
            Opd::V(i) => {
                self.read(*i, d);
                true
            }
            Opd::N(n) => self.node(n, d),
        }
    }

    /// Walks `n` in evaluation order; `d` is the set of variables written on every path so far.
    /// False if the node is outside the lane-parallel subset.
    fn node(&mut self, n: &FNode, d: &mut BTreeSet<u32>) -> bool {
        match n {
            FNode::Const(_) | FNode::Reg(_) => true,
            FNode::Var(i) => {
                self.read(*i, d);
                true
            }
            FNode::Un(UnOp::Rand, _) => false,
            FNode::Un(_, a)
            | FNode::Sin(a)
            | FNode::Cos(a)
            | FNode::Sqr(a)
            | FNode::Sqrt(a)
            | FNode::Abs(a)
            | FNode::Neg(a)
            | FNode::Bnot(a)
            | FNode::Floor(a) => self.opd(a, d),
            FNode::Bin(_, a, b)
            | FNode::Add(a, b)
            | FNode::Sub(a, b)
            | FNode::Mul(a, b)
            | FNode::Div(a, b)
            | FNode::Above(a, b)
            | FNode::Below(a, b)
            | FNode::Equal(a, b)
            | FNode::Exec2(a, b) => self.opd(a, d) && self.opd(b, d),
            // every step is reached, but an `&&` / `||` operand runs only in some lanes
            FNode::Chain(first, rest) => {
                self.opd(first, d)
                    && rest.iter().all(|(step, r)| match (step, r) {
                        (Step::And(_) | Step::Or(_), Opd::N(n)) => self.node(n, &mut d.clone()),
                        _ => self.opd(r, d),
                    })
            }
            FNode::BinDeferVar(_, i, b) => {
                let ok = self.opd(b, d);
                self.read(*i, d);
                ok
            }
            FNode::BinDeferReg(_, _, b) => self.opd(b, d),
            FNode::And(a, b, _) | FNode::Or(a, b, _) => {
                let ok = self.opd(a, d);
                let mut db = d.clone();
                ok && self.opd(b, &mut db)
            }
            FNode::If(c, t, f, _) => {
                if !self.opd(c, d) {
                    return false;
                }
                let (mut dt, mut df) = (d.clone(), d.clone());
                let ok = self.opd(t, &mut dt) && self.opd(f, &mut df);
                *d = dt.intersection(&df).copied().collect();
                ok
            }
            FNode::List(stmts, last) => stmts.iter().all(|s| self.node(s, d)) && self.opd(last, d),
            FNode::SetVar(i, rhs) | FNode::SetVarF(i, rhs) => {
                let ok = self.opd(rhs, d);
                self.write(*i, d);
                ok
            }
            FNode::OpVar(_, i, rhs) => {
                let ok = self.opd(rhs, d);
                self.read(*i, d);
                self.write(*i, d);
                ok
            }
            FNode::Loop(..)
            | FNode::While(..)
            | FNode::SetReg(..)
            | FNode::SetMem { .. }
            | FNode::OpReg(..)
            | FNode::OpMem { .. }
            | FNode::MemGet { .. }
            | FNode::Slow(_) => false,
        }
    }
}

fn boxed(s: BTreeSet<u32>) -> Box<[u32]> {
    s.into_iter().collect()
}

impl Plan {
    /// `None` if the program has effects beyond its context's variables.
    pub(crate) fn of(root: &FNode) -> Option<Plan> {
        let mut scan = Scan::default();
        let mut definite = BTreeSet::new();
        if !scan.node(root, &mut definite) {
            return None;
        }
        Some(Plan {
            vars: boxed(scan.vars),
            exposed: boxed(scan.exposed),
            written: boxed(scan.written),
            definite: boxed(definite),
        })
    }
}

/// Columns and temporaries of [`Context::run_lanes`], kept between calls.
#[derive(Default)]
pub(crate) struct LaneState {
    /// Column slot per context variable (`u32::MAX`: none).
    slot_of: Vec<u32>,
    /// Variable of every slot.
    var_of: Vec<u32>,
    cols: Vec<Col>,
    /// Highest lane of the current chunk that stored into each slot (-1: none).
    last_store: Vec<i32>,
    /// Temporaries of the recursive evaluator, boxed so that its stack frames stay small (the
    /// tree may be `max_depth` deep) and taking one moves a pointer.
    #[allow(clippy::vec_box)]
    pool: Vec<Box<Col>>,
}

impl LaneState {
    fn take(&mut self) -> Box<Col> {
        self.pool.pop().unwrap_or_else(|| Box::new([0.0; W]))
    }

    fn give(&mut self, c: Box<Col>) {
        self.pool.push(c);
    }

    fn slot(&self, var: u32) -> usize {
        self.slot_of[var as usize] as usize
    }

    fn store(&mut self, var: u32, m: u64, v: &Col) {
        let s = self.slot(var);
        let col = &mut self.cols[s];
        if m == u64::MAX {
            *col = *v;
        } else {
            for (l, (c, x)) in col.iter_mut().zip(v).enumerate() {
                if m >> l & 1 != 0 {
                    *c = *x;
                }
            }
        }
        if m != 0 {
            self.last_store[s] = self.last_store[s].max(63 - m.leading_zeros() as i32);
        }
    }
}

fn map(out: &mut Col, f: impl Fn(f64) -> f64) {
    for x in out.iter_mut() {
        *x = f(*x);
    }
}

fn zip(out: &mut Col, b: &Col, f: impl Fn(f64, f64) -> f64) {
    for (x, y) in out.iter_mut().zip(b) {
        *x = f(*x, *y);
    }
}

/// Lanes of `m` whose value satisfies `p`.
fn lanes_where(m: u64, v: &Col, p: impl Fn(f64) -> bool) -> u64 {
    let mut r = 0;
    for (l, x) in v.iter().enumerate() {
        if p(*x) {
            r |= 1 << l;
        }
    }
    r & m
}

impl Context {
    /// Runs `prog` once per lane `0..lanes`, like
    ///
    /// ```text
    /// for lane in 0..lanes {
    ///     for (var, value) in inputs { set(var, value[lane]) }
    ///     run(prog)
    ///     emit(lane, [get(var) for var in outputs])
    /// }
    /// ```
    ///
    /// with the same results (bit for bit, including the variables the context holds
    /// afterwards), but evaluated many lanes at a time when the program allows it (see the
    /// module documentation of `lanes.rs`).  A program compiled by another context is not run;
    /// `emit` still sees every lane.
    pub fn run_lanes(
        &mut self,
        prog: &Program,
        lanes: usize,
        inputs: &[(Var, Lane<'_>)],
        outputs: &[Var],
        mut emit: impl FnMut(usize, &[f64]),
    ) {
        let mut vals = vec![0.0; outputs.len()];
        let input_vars: Vec<Var> = inputs.iter().map(|(v, _)| *v).collect();
        if let Some(plan) = &prog.plan
            && self.is_lane_parallel(prog, &input_vars, outputs)
        {
            let mut st = self.lanes.take().unwrap_or_default();
            self.lanes_setup(&mut st, plan, inputs, outputs);
            let out_slots: Vec<usize> = outputs.iter().map(|v| st.slot(v.0)).collect();
            let mut base = 0;
            while base < lanes {
                let n = (lanes - base).min(W);
                self.lanes_chunk(&mut st, prog.root.as_ref(), inputs, base, n);
                (0..n).for_each(|l| {
                    for (v, &s) in vals.iter_mut().zip(&out_slots) {
                        *v = st.cols[s][l];
                    }
                    emit(base + l, &vals);
                });
                base += n;
            }
            self.lanes = Some(st);
            return;
        }
        for lane in 0..lanes {
            for (var, input) in inputs {
                self.set(*var, input.at(lane));
            }
            self.run(prog);
            for (v, &var) in vals.iter_mut().zip(outputs) {
                *v = self.get(var);
            }
            emit(lane, &vals);
        }
    }

    /// Whether [`run_lanes`](Self::run_lanes) with these input and output variables evaluates
    /// `prog` many lanes at a time (no lane can observe another one, see the module
    /// documentation of `lanes.rs`) rather than lane by lane.
    pub fn is_lane_parallel(&self, prog: &Program, inputs: &[Var], outputs: &[Var]) -> bool {
        let Some(plan) = prog.plan.as_ref().filter(|_| prog.ctx_id == self.id()) else {
            return false;
        };
        let local = |v: &Var| v.reg_index().is_none() && (v.0 as usize) < self.vars.len();
        let is_input = |i: u32| inputs.iter().any(|v| v.0 == i);
        inputs.iter().all(local)
            && outputs.iter().all(local)
            && plan
                .exposed
                .iter()
                .all(|&i| is_input(i) || plan.written.binary_search(&i).is_err())
            && outputs.iter().all(|v| {
                is_input(v.0)
                    || plan.definite.binary_search(&v.0).is_ok()
                    || plan.written.binary_search(&v.0).is_err()
            })
    }

    /// Assigns column slots to the program's, the inputs' and the outputs' variables; the
    /// columns of variables that stay the same in every lane get their current value.
    fn lanes_setup(
        &self,
        st: &mut LaneState,
        plan: &Plan,
        inputs: &[(Var, Lane<'_>)],
        outputs: &[Var],
    ) {
        st.slot_of.clear();
        st.slot_of.resize(self.vars.len(), u32::MAX);
        st.var_of.clear();
        let all = plan
            .vars
            .iter()
            .copied()
            .chain(inputs.iter().map(|(v, _)| v.0))
            .chain(outputs.iter().map(|v| v.0));
        for i in all {
            if st.slot_of[i as usize] == u32::MAX {
                st.slot_of[i as usize] = st.var_of.len() as u32;
                st.var_of.push(i);
            }
        }
        st.cols.resize(st.var_of.len(), [0.0; W]);
        st.last_store.resize(st.var_of.len(), -1);
        for (s, &i) in st.var_of.iter().enumerate() {
            st.cols[s] = [self.vars[i as usize]; W];
        }
    }

    /// Lanes `base..base + n` of [`run_lanes`](Self::run_lanes) in column slots `0..n`; the
    /// context's variables end as the last of these lanes leaves them.
    fn lanes_chunk(
        &mut self,
        st: &mut LaneState,
        root: Option<&FNode>,
        inputs: &[(Var, Lane<'_>)],
        base: usize,
        n: usize,
    ) {
        st.last_store.fill(-1);
        for (var, input) in inputs {
            let s = st.slot(var.0);
            match input {
                Lane::All(x) => st.cols[s] = [*x; W],
                Lane::Each(_) => {
                    for (l, c) in st.cols[s][..n].iter_mut().enumerate() {
                        *c = input.at(base + l);
                    }
                }
            }
            st.last_store[s] = n as i32 - 1;
        }
        if let Some(root) = root {
            let m = if n == W { u64::MAX } else { (1 << n) - 1 };
            let mut out = st.take();
            self.lval(st, root, m, &mut out);
            st.give(out);
        }
        for (s, &i) in st.var_of.iter().enumerate() {
            if let Ok(l) = usize::try_from(st.last_store[s]) {
                self.vars[i as usize] = st.cols[s][l];
            }
        }
    }

    fn lopd(&mut self, st: &mut LaneState, o: &Opd, m: u64, out: &mut Col) {
        match o {
            Opd::C(c) => *out = [*c; W],
            Opd::V(i) => *out = st.cols[st.slot(*i)],
            Opd::N(n) => self.lval(st, n, m, out),
        }
    }

    /// `a` into `out`, `b` into a temporary, then `out[l] = f(out[l], b[l])`.
    fn lbin(
        &mut self,
        st: &mut LaneState,
        a: &Opd,
        b: &Opd,
        m: u64,
        out: &mut Col,
        f: impl Fn(f64, f64) -> f64,
    ) {
        self.lopd(st, a, m, out);
        let mut t = st.take();
        self.lopd(st, b, m, &mut t);
        zip(out, &t, f);
        st.give(t);
    }

    /// `out = out && b` per lane; `b` is evaluated (and stores) only where `out` is true.
    fn land(&mut self, st: &mut LaneState, b: &Opd, ns: bool, m: u64, out: &mut Col) {
        let mb = lanes_where(m, out, |x| cond_true(ns, x));
        if mb == 0 {
            *out = [0.0; W];
            return;
        }
        let mut t = st.take();
        self.lopd(st, b, mb, &mut t);
        zip(out, &t, |x, y| b2f(cond_true(ns, x) && cond_true(ns, y)));
        st.give(t);
    }

    /// `out = out || b` per lane; `b` is evaluated (and stores) only where `out` is false.
    fn lor(&mut self, st: &mut LaneState, b: &Opd, ns: bool, m: u64, out: &mut Col) {
        let mb = lanes_where(m, out, |x| or_lhs_false(ns, x));
        if mb == 0 {
            *out = [1.0; W];
            return;
        }
        let mut t = st.take();
        self.lopd(st, b, mb, &mut t);
        zip(out, &t, |x, y| {
            if or_lhs_false(ns, x) {
                b2f(cond_true(ns, y))
            } else {
                1.0
            }
        });
        st.give(t);
    }

    /// Evaluates `n` for every lane into `out`; only the lanes of `m` store into variables.
    fn lval(&mut self, st: &mut LaneState, n: &FNode, m: u64, out: &mut Col) {
        match n {
            FNode::Const(c) => *out = [*c; W],
            FNode::Var(i) => *out = st.cols[st.slot(*i)],
            FNode::Reg(i) => *out = [self.global.reg(*i as usize); W],
            FNode::Sin(a) => {
                self.lopd(st, a, m, out);
                map(out, f64::sin);
            }
            FNode::Cos(a) => {
                self.lopd(st, a, m, out);
                map(out, f64::cos);
            }
            FNode::Sqr(a) => {
                self.lopd(st, a, m, out);
                map(out, |x| x * x);
            }
            FNode::Sqrt(a) => {
                self.lopd(st, a, m, out);
                map(out, |x| x.abs().sqrt());
            }
            FNode::Abs(a) => {
                self.lopd(st, a, m, out);
                map(out, f64::abs);
            }
            FNode::Neg(a) => {
                self.lopd(st, a, m, out);
                map(out, |x| -x);
            }
            FNode::Bnot(a) => {
                self.lopd(st, a, m, out);
                map(out, |x| b2f(x.abs() < CLOSE));
            }
            FNode::Floor(a) => {
                self.lopd(st, a, m, out);
                map(out, f64::floor);
            }
            FNode::Un(op, a) => {
                self.lopd(st, a, m, out);
                for x in out.iter_mut() {
                    *x = self.un(*op, *x);
                }
            }
            FNode::Add(a, b) => self.lbin(st, a, b, m, out, |x, y| x + y),
            FNode::Sub(a, b) => self.lbin(st, a, b, m, out, |x, y| x - y),
            FNode::Mul(a, b) => self.lbin(st, a, b, m, out, |x, y| x * y),
            FNode::Div(a, b) => self.lbin(st, a, b, m, out, div),
            FNode::Above(a, b) => self.lbin(st, a, b, m, out, |x, y| bin(BinOp::Above, x, y)),
            FNode::Below(a, b) => self.lbin(st, a, b, m, out, |x, y| bin(BinOp::Below, x, y)),
            FNode::Equal(a, b) => self.lbin(st, a, b, m, out, |x, y| bin(BinOp::Equal, x, y)),
            FNode::Bin(op, a, b) => self.lbin(st, a, b, m, out, |x, y| bin(*op, x, y)),
            FNode::BinDeferVar(op, i, b) => {
                let mut t = st.take();
                self.lopd(st, b, m, &mut t);
                *out = st.cols[st.slot(*i)];
                zip(out, &t, |x, y| bin(*op, x, y));
                st.give(t);
            }
            FNode::BinDeferReg(op, i, b) => {
                self.lopd(st, b, m, out);
                let r = self.global.reg(*i as usize);
                map(out, |y| bin(*op, r, y));
            }
            FNode::And(a, b, ns) => {
                self.lopd(st, a, m, out);
                self.land(st, b, *ns, m, out);
            }
            FNode::Or(a, b, ns) => {
                self.lopd(st, a, m, out);
                self.lor(st, b, *ns, m, out);
            }
            FNode::Chain(first, rest) => {
                self.lopd(st, first, m, out);
                for (step, r) in rest.iter() {
                    match *step {
                        Step::Bin(op) => {
                            let mut t = st.take();
                            self.lopd(st, r, m, &mut t);
                            zip(out, &t, |x, y| bin(op, x, y));
                            st.give(t);
                        }
                        Step::And(ns) => self.land(st, r, ns, m, out),
                        Step::Or(ns) => self.lor(st, r, ns, m, out),
                    }
                }
            }
            FNode::If(c, t, f, ns) => {
                self.lopd(st, c, m, out);
                let mt = lanes_where(m, out, |x| if_cond(*ns, x));
                let mf = m & !mt;
                let mut ct = st.take();
                if mt != 0 {
                    self.lopd(st, t, mt, &mut ct);
                }
                if mf != 0 {
                    self.lopd(st, f, mf, out);
                }
                for (l, (x, y)) in out.iter_mut().zip(ct.iter()).enumerate() {
                    if mt >> l & 1 != 0 {
                        *x = *y;
                    }
                }
                st.give(ct);
            }
            FNode::Exec2(a, b) => {
                self.lopd(st, a, m, out);
                self.lopd(st, b, m, out);
            }
            FNode::List(stmts, last) => {
                for s in stmts.iter() {
                    self.lval(st, s, m, out);
                }
                self.lopd(st, last, m, out);
            }
            FNode::SetVar(i, rhs) => {
                self.lopd(st, rhs, m, out);
                st.store(*i, m, out);
            }
            FNode::SetVarF(i, rhs) => {
                self.lopd(st, rhs, m, out);
                map(out, ns::assign_filter);
                st.store(*i, m, out);
            }
            FNode::OpVar(op, i, rhs) => {
                self.lopd(st, rhs, m, out);
                zip(out, &st.cols[st.slot(*i)], |r, cur| assign_op(*op, cur, r));
                st.store(*i, m, out);
            }
            // excluded by `Plan::of`
            FNode::Loop(..)
            | FNode::While(..)
            | FNode::SetReg(..)
            | FNode::SetMem { .. }
            | FNode::OpReg(..)
            | FNode::OpMem { .. }
            | FNode::MemGet { .. }
            | FNode::Slow(_) => unreachable!("not lane-parallel"),
        }
    }
}
