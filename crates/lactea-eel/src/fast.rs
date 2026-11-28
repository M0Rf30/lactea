//! Value-semantics fast tree.
//!
//! The exact evaluator in `eval.rs` models projectm-eval's reference passing (every function
//! returns a *pointer* that callers may write through).  That is needed for a handful of exotic
//! constructs only (`if(c,a,b) = x`, `exec3` out-pointer sharing, `while` conditions that mix
//! references and values, deferred operand reads over references, ...).  Everything else has
//! plain value semantics, so after compilation the exact tree is *lowered* into this tree:
//! leaf operands are inlined (`Opd`), common operators get dedicated nodes, assignments to
//! variables / megabuf cells write directly.  Any construct that is not provably
//! value-semantic is kept as a `Slow` node holding the exact tree, which is evaluated by the
//! exact interpreter, so semantics are preserved for the whole language.

// The lowering helpers take the `Box`es of the node they consume by value, on purpose: moving a
// pointer keeps the recursive dispatcher's frame small, where unboxed arrays would be copied into it.
#![allow(clippy::boxed_local)]

use crate::context::Context;
use crate::eval::{
    CLOSE, MAX_LOOP, assign_op, b2f, bin, cond_true, cvt_i64, div, if_cond, or_lhs_false,
    resolve_mem,
};
use crate::ns;
use crate::tree::{AssignOp, BinOp, Loc, Node, Step, UnOp};

/// Operand: constants and local variables are inlined (no recursive call).
#[derive(Debug)]
pub(crate) enum Opd {
    C(f64),
    V(u32),
    N(Box<FNode>),
}

#[derive(Debug)]
pub(crate) enum FNode {
    Const(f64),
    Var(u32),
    Reg(u8),
    Un(UnOp, Opd),
    Sin(Opd),
    Cos(Opd),
    Sqr(Opd),
    Sqrt(Opd),
    Abs(Opd),
    Neg(Opd),
    Bnot(Opd),
    Floor(Opd),
    Bin(BinOp, Opd, Opd),
    Add(Opd, Opd),
    Sub(Opd, Opd),
    Mul(Opd, Opd),
    Div(Opd, Opd),
    Above(Opd, Opd),
    Below(Opd, Opd),
    Equal(Opd, Opd),
    /// `a op b` where `a` is a local variable and `b` may modify it: `a` is read after `b`.
    /// `first op0 r0 op1 r1 ...`, folded left to right (a flattened left-associative spine).
    Chain(Opd, Box<[(Step, Opd)]>),
    BinDeferVar(BinOp, u32, Opd),
    BinDeferReg(BinOp, u8, Opd),
    /// The trailing `bool` of the control nodes is the ns-eel2 flag (see the matching `Node`).
    And(Opd, Opd, bool),
    Or(Opd, Opd, bool),
    If(Opd, Opd, Opd, bool),
    Exec2(Opd, Opd),
    List(Box<[FNode]>, Opd),
    Loop(Opd, Opd, bool),
    While(Opd, bool),
    SetVar(u32, Opd),
    /// ns-eel2 `=` to a variable: the stored value is filtered.
    SetVarF(u32, Opd),
    /// `filter`: ns-eel2 `=`.
    SetReg(u8, Opd, bool),
    SetMem {
        global: bool,
        ns: bool,
        filter: bool,
        idx: Opd,
        rhs: Opd,
    },
    OpVar(AssignOp, u32, Opd),
    OpReg(AssignOp, u8, Opd),
    OpMem {
        op: AssignOp,
        global: bool,
        ns: bool,
        idx: Opd,
        rhs: Opd,
    },
    MemGet {
        global: bool,
        ns: bool,
        idx: Opd,
    },
    /// Exact-semantics subtree.
    Slow(Box<Node>),
}

// ---------------------------------------------------------------------------------------
// lowering
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Out {
    /// Always writes its plain result through the incoming out cell.
    Writer,
    /// Never writes through the incoming out cell (always returns its own place).
    Keeper,
    Mixed,
}

fn merge(a: Out, b: Out) -> Out {
    if a == b { a } else { Out::Mixed }
}

/// How a node treats the out-pointer it is handed (only matters for `while`, whose C
/// implementation keeps one out-pointer across iterations).
fn out_kind(n: &Node) -> Out {
    match n {
        Node::Const(_)
        | Node::Un(..)
        | Node::Bin { .. }
        | Node::Chain { .. }
        | Node::And(..)
        | Node::Or(..) => Out::Writer,
        Node::Var(_) | Node::List { .. } | Node::Loop { .. } | Node::While { .. } => Out::Keeper,
        Node::Memcpy { .. } | Node::Memset { .. } => Out::Keeper,
        Node::If { args, .. } => merge(out_kind(&args[1]), out_kind(&args[2])),
        Node::Exec2 { args, .. } => out_kind(&args[1]),
        Node::Exec3 { args, .. } => out_kind(&args[2]),
        Node::Set { args, .. } | Node::OpAssign { args, .. } => out_kind(&args[0]),
        Node::FreeMbuf { arg } => out_kind(arg),
        Node::Mem { .. } => Out::Mixed,
    }
}

fn is_simple_var(n: &Node) -> bool {
    matches!(n, Node::Var(Loc::Var(_)) | Node::Var(Loc::Reg(_)))
}

fn lowerable(n: &Node) -> bool {
    match n {
        Node::Const(_)
        | Node::Un(..)
        | Node::Chain { .. }
        | Node::And(..)
        | Node::Or(..)
        | Node::If { .. }
        | Node::Exec2 { .. }
        | Node::List { .. }
        | Node::Loop { .. }
        | Node::Mem { .. }
        | Node::FreeMbuf { .. } => true,
        Node::Var(l) => matches!(l, Loc::Var(_) | Loc::Reg(_)),
        Node::Bin { defer, args, .. } => !*defer || is_simple_var(&args[0]),
        Node::While { arg, .. } => out_kind(arg) != Out::Mixed,
        Node::Set { args, .. } | Node::OpAssign { args, .. } => {
            is_simple_var(&args[0]) || matches!(args[0], Node::Mem { .. })
        }
        Node::Exec3 { .. } | Node::Memcpy { .. } | Node::Memset { .. } => false,
    }
}

fn to_opd(f: FNode) -> Opd {
    match f {
        FNode::Const(c) => Opd::C(c),
        FNode::Var(i) => Opd::V(i),
        f => Opd::N(Box::new(f)),
    }
}

fn opd(n: Node) -> Opd {
    to_opd(lower(n))
}

// `lower` recurses once per tree level (through `opd`), so it only dispatches: each arm's work
// lives in a helper whose frame is live only while that arm runs.  This keeps the stack cost of
// a nesting level small, which `Context::set_max_depth` budgets for.
pub(crate) fn lower(n: Node) -> FNode {
    if !lowerable(&n) {
        return FNode::Slow(Box::new(n));
    }
    match n {
        Node::Const(c) => FNode::Const(c),
        Node::Var(Loc::Var(i)) => FNode::Var(i),
        Node::Var(Loc::Reg(i)) => FNode::Reg(i),
        Node::Var(_) => unreachable!(),
        Node::Un(op, a) => lower_un(op, a),
        Node::Bin { op, args, defer } => lower_bin(op, args, defer),
        Node::Chain { first, rest } => lower_chain(first, rest),
        Node::And(args, ns) => lower_logic(true, args, ns),
        Node::Or(args, ns) => lower_logic(false, args, ns),
        Node::If { args, ns, .. } => lower_if(args, ns),
        Node::Exec2 { args, .. } => lower_exec2(args),
        Node::List { init, last, .. } => lower_list(init, last),
        Node::Loop { args, ns, .. } => lower_loop(args, ns),
        Node::While { arg, ns, .. } => lower_while(arg, ns),
        Node::Set { args, filter, .. } => lower_set(args, filter),
        Node::OpAssign { op, args, .. } => lower_op_assign(op, args),
        Node::Mem {
            global, ns, arg, ..
        } => lower_mem(global, ns, arg),
        Node::FreeMbuf { arg } => lower(*arg),
        Node::Exec3 { .. } | Node::Memcpy { .. } | Node::Memset { .. } => unreachable!(),
    }
}

#[inline(never)]
fn lower_chain(first: Box<Node>, rest: Vec<(Step, Node)>) -> FNode {
    FNode::Chain(
        opd(*first),
        rest.into_iter().map(|(st, r)| (st, opd(r))).collect(),
    )
}

#[inline(never)]
fn lower_logic(and: bool, args: Box<[Node; 2]>, ns: bool) -> FNode {
    let [a, b] = *args;
    let (a, b) = (opd(a), opd(b));
    if and {
        FNode::And(a, b, ns)
    } else {
        FNode::Or(a, b, ns)
    }
}

#[inline(never)]
fn lower_if(args: Box<[Node; 3]>, ns: bool) -> FNode {
    let [c, t, f] = *args;
    FNode::If(opd(c), opd(t), opd(f), ns)
}

#[inline(never)]
fn lower_exec2(args: Box<[Node; 2]>) -> FNode {
    let [a, b] = *args;
    FNode::Exec2(opd(a), opd(b))
}

#[inline(never)]
fn lower_loop(args: Box<[Node; 2]>, ns: bool) -> FNode {
    let [c, b] = *args;
    FNode::Loop(opd(c), opd(b), ns)
}

#[inline(never)]
fn lower_while(arg: Box<Node>, ns: bool) -> FNode {
    FNode::While(opd(*arg), ns)
}

#[inline(never)]
fn lower_mem(global: bool, ns: bool, arg: Box<Node>) -> FNode {
    FNode::MemGet {
        global,
        ns,
        idx: opd(*arg),
    }
}

#[inline(never)]
fn lower_un(op: UnOp, a: Box<Node>) -> FNode {
    let a = opd(*a);
    match op {
        UnOp::Sin => FNode::Sin(a),
        UnOp::Cos => FNode::Cos(a),
        UnOp::Sqr => FNode::Sqr(a),
        UnOp::Sqrt => FNode::Sqrt(a),
        UnOp::Abs => FNode::Abs(a),
        UnOp::Neg => FNode::Neg(a),
        UnOp::Bnot => FNode::Bnot(a),
        UnOp::Floor => FNode::Floor(a),
        op => FNode::Un(op, a),
    }
}

#[inline(never)]
fn lower_bin(op: BinOp, args: Box<[Node; 2]>, defer: bool) -> FNode {
    let [a, b] = *args;
    if defer {
        let b = opd(b);
        return match a {
            Node::Var(Loc::Var(i)) => FNode::BinDeferVar(op, i, b),
            Node::Var(Loc::Reg(i)) => FNode::BinDeferReg(op, i, b),
            _ => unreachable!("checked by lowerable"),
        };
    }
    let (a, b) = (opd(a), opd(b));
    match op {
        BinOp::Add => FNode::Add(a, b),
        BinOp::Sub => FNode::Sub(a, b),
        BinOp::Mul => FNode::Mul(a, b),
        BinOp::Div => FNode::Div(a, b),
        BinOp::Above => FNode::Above(a, b),
        BinOp::Below => FNode::Below(a, b),
        BinOp::Equal => FNode::Equal(a, b),
        op => FNode::Bin(op, a, b),
    }
}

#[inline(never)]
fn lower_list(init: Vec<Node>, last: Box<Node>) -> FNode {
    let v: Vec<FNode> = init.into_iter().map(lower).collect();
    let last = lower(*last);
    FNode::List(v.into_boxed_slice(), to_opd(last))
}

#[inline(never)]
fn lower_set(args: Box<[Node; 2]>, filter: bool) -> FNode {
    let [l, r] = *args;
    let rhs = opd(r);
    match l {
        Node::Var(Loc::Var(i)) if filter => FNode::SetVarF(i, rhs),
        Node::Var(Loc::Var(i)) => FNode::SetVar(i, rhs),
        Node::Var(Loc::Reg(i)) => FNode::SetReg(i, rhs, filter),
        Node::Mem {
            global, ns, arg, ..
        } => FNode::SetMem {
            global,
            ns,
            filter,
            idx: opd(*arg),
            rhs,
        },
        _ => unreachable!("checked by lowerable"),
    }
}

#[inline(never)]
fn lower_op_assign(op: AssignOp, args: Box<[Node; 2]>) -> FNode {
    let [l, r] = *args;
    let rhs = opd(r);
    match l {
        Node::Var(Loc::Var(i)) => FNode::OpVar(op, i, rhs),
        Node::Var(Loc::Reg(i)) => FNode::OpReg(op, i, rhs),
        Node::Mem {
            global, ns, arg, ..
        } => FNode::OpMem {
            op,
            global,
            ns,
            idx: opd(*arg),
            rhs,
        },
        _ => unreachable!("checked by lowerable"),
    }
}

// ---------------------------------------------------------------------------------------
// evaluation
// ---------------------------------------------------------------------------------------

// Invariant for every `Var(i)` / `V(i)` / `SetVar(i, _)` slot below: `i < self.vars.len()`.
// Slots come from `Context::var` (which pushes the slot before handing it out) and
// `Context::vars` never shrinks, so indexing `self.vars[i]` cannot go out of range for a
// `Program` run by the context that compiled it (checked by the context id in `run`).
impl Context {
    // Inlined into every operand site in optimised builds; kept out of line otherwise, where each
    // inlined copy would get its own stack slots and multiply the frame of `fval_cold` (the
    // stack cost per nesting level that `Context::set_max_depth` budgets for).
    #[cfg_attr(debug_assertions, inline(never))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn opd(&mut self, o: &Opd) -> f64 {
        match o {
            Opd::C(c) => *c,
            Opd::V(i) => self.vars[*i as usize],
            Opd::N(n) => self.fval(n),
        }
    }

    #[inline(always)]
    fn mem_read(&self, global: bool, i: u32) -> f64 {
        if global {
            self.global.gmem_get(i)
        } else {
            self.mem.get(i)
        }
    }

    #[inline(always)]
    fn mem_write(&mut self, global: bool, i: u32, v: f64) {
        if global {
            self.write(Loc::GMem(i), v);
        } else {
            self.mem.set(i, v, &self.global);
        }
    }

    pub(crate) fn fval(&mut self, n: &FNode) -> f64 {
        match n {
            FNode::Const(c) => *c,
            FNode::Var(i) => self.vars[*i as usize],
            FNode::Sin(a) => self.opd(a).sin(),
            FNode::Cos(a) => self.opd(a).cos(),
            FNode::Add(a, b) => {
                let x = self.opd(a);
                x + self.opd(b)
            }
            FNode::Sub(a, b) => {
                let x = self.opd(a);
                x - self.opd(b)
            }
            FNode::Mul(a, b) => {
                let x = self.opd(a);
                x * self.opd(b)
            }
            FNode::SetVar(i, rhs) => {
                let v = self.opd(rhs);
                self.vars[*i as usize] = v;
                v
            }
            FNode::SetVarF(i, rhs) => {
                let v = ns::assign_filter(self.opd(rhs));
                self.vars[*i as usize] = v;
                v
            }
            _ => self.fval_cold(n),
        }
    }

    // `fval_cold` and the `fval_*` groups below only split the arms by kind: the frame of a function
    // is the sum of its arms' locals (unoptimised builds do not share slots), and every nesting
    // level of a program passes through one of them, so small groups keep a level cheap.  In
    // optimised builds the groups are free to inline back.
    #[inline(never)]
    fn fval_cold(&mut self, n: &FNode) -> f64 {
        match n {
            FNode::Reg(_)
            | FNode::Sqr(_)
            | FNode::Sqrt(_)
            | FNode::Abs(_)
            | FNode::Neg(_)
            | FNode::Bnot(_)
            | FNode::Floor(_)
            | FNode::Un(..) => self.fval_unary(n),
            FNode::Div(..)
            | FNode::Above(..)
            | FNode::Below(..)
            | FNode::Equal(..)
            | FNode::Bin(..)
            | FNode::Chain(..)
            | FNode::BinDeferVar(..)
            | FNode::BinDeferReg(..) => self.fval_binary(n),
            FNode::And(..)
            | FNode::Or(..)
            | FNode::If(..)
            | FNode::Exec2(..)
            | FNode::List(..)
            | FNode::Loop(..)
            | FNode::While(..) => self.fval_control(n),
            FNode::Slow(n) => self.val(n),
            _ => self.fval_store(n),
        }
    }

    #[cfg_attr(debug_assertions, inline(never))]
    fn fval_unary(&mut self, n: &FNode) -> f64 {
        match n {
            FNode::Reg(i) => self.global.reg(*i as usize),
            FNode::Sqr(a) => {
                let x = self.opd(a);
                x * x
            }
            FNode::Sqrt(a) => self.opd(a).abs().sqrt(),
            FNode::Abs(a) => self.opd(a).abs(),
            FNode::Neg(a) => -self.opd(a),
            FNode::Bnot(a) => b2f(self.opd(a).abs() < CLOSE),
            FNode::Floor(a) => self.opd(a).floor(),
            FNode::Un(op, a) => {
                let x = self.opd(a);
                self.un(*op, x)
            }
            _ => unreachable!(),
        }
    }

    #[cfg_attr(debug_assertions, inline(never))]
    fn fval_binary(&mut self, n: &FNode) -> f64 {
        match n {
            FNode::Div(a, b) => {
                let x = self.opd(a);
                let y = self.opd(b);
                div(x, y)
            }
            FNode::Above(a, b) => {
                let x = self.opd(a);
                bin(BinOp::Above, x, self.opd(b))
            }
            FNode::Below(a, b) => {
                let x = self.opd(a);
                bin(BinOp::Below, x, self.opd(b))
            }
            FNode::Equal(a, b) => {
                let x = self.opd(a);
                let y = self.opd(b);
                bin(BinOp::Equal, x, y)
            }
            FNode::Bin(op, a, b) => {
                let x = self.opd(a);
                let y = self.opd(b);
                bin(*op, x, y)
            }
            FNode::Chain(first, rest) => {
                let mut acc = self.opd(first);
                for (step, r) in rest.iter() {
                    acc = match *step {
                        Step::Bin(op) => {
                            let y = self.opd(r);
                            bin(op, acc, y)
                        }
                        Step::And(ns) => {
                            if cond_true(ns, acc) {
                                b2f(cond_true(ns, self.opd(r)))
                            } else {
                                0.0
                            }
                        }
                        Step::Or(ns) => {
                            if or_lhs_false(ns, acc) {
                                b2f(cond_true(ns, self.opd(r)))
                            } else {
                                1.0
                            }
                        }
                    };
                }
                acc
            }
            FNode::BinDeferVar(op, i, b) => {
                let y = self.opd(b);
                bin(*op, self.vars[*i as usize], y)
            }
            FNode::BinDeferReg(op, i, b) => {
                let y = self.opd(b);
                bin(*op, self.global.reg(*i as usize), y)
            }
            _ => unreachable!(),
        }
    }

    #[cfg_attr(debug_assertions, inline(never))]
    fn fval_control(&mut self, n: &FNode) -> f64 {
        match n {
            FNode::And(a, b, ns) => {
                if cond_true(*ns, self.opd(a)) {
                    b2f(cond_true(*ns, self.opd(b)))
                } else {
                    0.0
                }
            }
            FNode::Or(a, b, ns) => {
                if or_lhs_false(*ns, self.opd(a)) {
                    b2f(cond_true(*ns, self.opd(b)))
                } else {
                    1.0
                }
            }
            FNode::If(c, t, f, ns) => {
                let x = self.opd(c);
                if if_cond(*ns, x) {
                    self.opd(t)
                } else {
                    self.opd(f)
                }
            }
            FNode::Exec2(a, b) => {
                self.opd(a);
                self.opd(b)
            }
            FNode::List(stmts, last) => {
                for s in stmts.iter() {
                    self.fval(s);
                }
                self.opd(last)
            }
            FNode::Loop(count, body, ns) => {
                let mut last = self.opd(count);
                let mut n = if *ns {
                    i64::from(ns::fistp32(last))
                } else {
                    cvt_i64(last)
                };
                if n > MAX_LOOP {
                    n = MAX_LOOP;
                }
                let mut i = 0;
                while i < n && self.spend_loop_iter() {
                    last = self.opd(body);
                    i += 1;
                }
                last
            }
            FNode::While(cond, ns) => {
                let mut left = MAX_LOOP;
                loop {
                    let v = self.opd(cond);
                    if cond_true(*ns, v) {
                        left -= 1;
                        if left != 0 && self.spend_loop_iter() {
                            continue;
                        }
                    }
                    return v;
                }
            }
            _ => unreachable!(),
        }
    }

    #[cfg_attr(debug_assertions, inline(never))]
    fn fval_store(&mut self, n: &FNode) -> f64 {
        match n {
            FNode::SetReg(i, rhs, filter) => {
                let mut v = self.opd(rhs);
                if *filter {
                    v = ns::assign_filter(v);
                }
                self.global.set_reg(*i as usize, v);
                v
            }
            FNode::SetMem {
                global,
                ns,
                filter,
                idx,
                rhs,
            } => {
                let k = resolve_mem(self.opd(idx), *global, *ns);
                let mut v = self.opd(rhs);
                if *filter {
                    v = ns::assign_filter(v);
                }
                if let Some(k) = k {
                    self.mem_write(*global, k, v);
                }
                v
            }
            FNode::OpVar(op, i, rhs) => {
                let r = self.opd(rhs);
                let v = assign_op(*op, self.vars[*i as usize], r);
                self.vars[*i as usize] = v;
                v
            }
            FNode::OpReg(op, i, rhs) => {
                let r = self.opd(rhs);
                let v = assign_op(*op, self.global.reg(*i as usize), r);
                self.global.set_reg(*i as usize, v);
                v
            }
            FNode::OpMem {
                op,
                global,
                ns,
                idx,
                rhs,
            } => {
                let k = resolve_mem(self.opd(idx), *global, *ns);
                let r = self.opd(rhs);
                match k {
                    Some(k) => {
                        let v = assign_op(*op, self.mem_read(*global, k), r);
                        self.mem_write(*global, k, v);
                        v
                    }
                    // out of range: the cell is a scratch cell that was just set to 0
                    None => assign_op(*op, 0.0, r),
                }
            }
            FNode::MemGet { global, ns, idx } => match resolve_mem(self.opd(idx), *global, *ns) {
                Some(k) => self.mem_read(*global, k),
                None => 0.0,
            },
            _ => unreachable!(),
        }
    }
}
