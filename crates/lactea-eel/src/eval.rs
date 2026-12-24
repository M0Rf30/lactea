//! Tree-walking interpreter reproducing TreeFunctions.c semantics (including its reference-
//! passing quirks) in safe Rust.

use crate::context::Context;
use crate::memory::{BLOCK_MASK, BLOCKS, LocalMem};
use crate::ns;
use crate::tree::{AssignOp, BinOp, Loc, Node, Step, UnOp};
use std::sync::atomic::Ordering::Relaxed;

/// `COMPARE_CLOSEFACTOR`
pub(crate) const CLOSE: f64 = 0.00001;
/// `MAX_LOOP_COUNT`
pub(crate) const MAX_LOOP: i64 = 1_048_576;
/// Iterations all `loop` / `while` bodies of one `Context::run` may execute together, however
/// they nest.  `MAX_LOOP` alone bounds each loop, so nesting would multiply it.
pub(crate) const LOOP_BUDGET: i64 = 4 * MAX_LOOP;
/// `memcpy` / `memset` cells charged to the loop budgets as one iteration: they take about as long as a small body.
const CELLS_PER_ITERATION: usize = 64;

/// C `(int32_t)double` as compiled for x86-64 (`cvttsd2si`): out of range / NaN -> `i32::MIN`.
#[inline]
pub(crate) fn cvt_i32(x: f64) -> i32 {
    if x > -2147483649.0 && x < 2147483648.0 {
        x as i32
    } else {
        i32::MIN
    }
}

/// C `(int64_t)double` as compiled for x86-64: out of range / NaN -> `i64::MIN`.
#[inline]
pub(crate) fn cvt_i64(x: f64) -> i64 {
    if (-9223372036854775808.0..9223372036854775808.0).contains(&x) {
        x as i64
    } else {
        i64::MIN
    }
}

/// Megabuf index for a C `(int32_t)(x + 0.0001)` access, `None` if it maps to no block.
#[inline]
pub(crate) fn mem_index(x: f64) -> Option<u32> {
    let i = cvt_i32(x + 0.0001);
    if i >= 0 && ((i as usize) >> 16) < BLOCKS {
        Some(i as u32)
    } else {
        None
    }
}

/// Index of a megabuf / gmegabuf access in the given dialect; `None` if it maps to no cell
/// (never for ns-eel2's wrapping gmegabuf).
#[inline]
pub(crate) fn resolve_mem(x: f64, global: bool, ns: bool) -> Option<u32> {
    if !ns {
        mem_index(x)
    } else if global {
        Some(ns::gmem_index(x))
    } else {
        ns::mem_index(x)
    }
}

/// Index argument of `memcpy` / `memset`: projectm-eval adds 0.0001 before truncating, ns-eel2
/// truncates as is.
#[inline]
pub(crate) fn range_arg(x: f64, ns: bool) -> i32 {
    cvt_i32(if ns { x } else { x + 0.0001 })
}

#[inline(always)]
pub(crate) fn b2f(b: bool) -> f64 {
    if b { 1.0 } else { 0.0 }
}

/// `/` and `/=`: a divisor within `CLOSE` of zero yields 0.
#[inline(always)]
pub(crate) fn div(x: f64, y: f64) -> f64 {
    if y.abs() < CLOSE { 0.0 } else { x / y }
}

/// Truthiness for `&&`, `||` operands and `while` conditions: ns-eel2 `truthy`, projectm-eval
/// `|x| > CLOSE`.
#[inline(always)]
pub(crate) fn cond_true(ns: bool, x: f64) -> bool {
    if ns { ns::truthy(x) } else { x.abs() > CLOSE }
}

/// `||` evaluates its right operand when the left one is "false"; projectm-eval uses `|x| < CLOSE`
/// there, which is not the complement of [`cond_true`] at exactly `CLOSE`.
#[inline(always)]
pub(crate) fn or_lhs_false(ns: bool, x: f64) -> bool {
    if ns { !ns::truthy(x) } else { x.abs() < CLOSE }
}

/// Condition of `if()` / `?:`: ns-eel2 `truthy`, projectm-eval `x != 0`.
#[inline(always)]
pub(crate) fn if_cond(ns: bool, x: f64) -> bool {
    if ns { ns::truthy(x) } else { x != 0.0 }
}

#[inline]
fn pow_checked(x: f64, y: f64) -> f64 {
    if x.abs() < CLOSE && y < 0.0 {
        return 0.0;
    }
    let r = x.powf(y);
    if r.is_nan() { 0.0 } else { r }
}

#[inline]
pub(crate) fn bin(op: BinOp, x: f64, y: f64) -> f64 {
    match op {
        BinOp::Add => x + y,
        BinOp::Sub => x - y,
        BinOp::Mul => x * y,
        BinOp::Div => div(x, y),
        BinOp::Mod => {
            let d = cvt_i64(y);
            if d == 0 {
                0.0
            } else {
                // C would trap on INT64_MIN % -1; wrapping_rem yields 0 instead.
                cvt_i64(x).wrapping_rem(d) as f64
            }
        }
        BinOp::Pow => pow_checked(x, y),
        BinOp::Min => {
            if x < y {
                x
            } else {
                y
            }
        }
        BinOp::Max => {
            if x > y {
                x
            } else {
                y
            }
        }
        BinOp::Atan2 => x.atan2(y),
        BinOp::Sigmoid => {
            let t = 1.0 + (-x * y).exp();
            if t.abs() > CLOSE { 1.0 / t } else { 0.0 }
        }
        BinOp::Equal => b2f((x - y).abs() < CLOSE),
        BinOp::NotEq => b2f((x - y).abs() > CLOSE),
        BinOp::Below => b2f(x < y),
        BinOp::Above => b2f(x > y),
        BinOp::BelEq => b2f(x <= y),
        BinOp::AboEq => b2f(x >= y),
        BinOp::Band => b2f(x.abs() > CLOSE && y.abs() > CLOSE),
        BinOp::Bor => b2f(x.abs() > CLOSE || y.abs() > CLOSE),
        BinOp::BitOr => (cvt_i64(x) | cvt_i64(y)) as f64,
        BinOp::BitAnd => (cvt_i64(x) & cvt_i64(y)) as f64,
        BinOp::DivRaw => x / y,
        BinOp::ModNs => ns::modulo(x, y),
        BinOp::PowRaw => x.powf(y),
        BinOp::EqualNs => b2f(ns::close(x, y)),
        BinOp::NotEqNs => b2f(!ns::close(x, y)),
        BinOp::BitOrNs => (ns::fistp64(x) | ns::fistp64(y)) as f64,
        BinOp::BitAndNs => (ns::fistp64(x) & ns::fistp64(y)) as f64,
    }
}

#[inline]
pub(crate) fn assign_op(op: AssignOp, cur: f64, r: f64) -> f64 {
    match op {
        AssignOp::Add => cur + r,
        AssignOp::Sub => cur - r,
        AssignOp::Mul => cur * r,
        AssignOp::Div => div(cur, r),
        AssignOp::Mod => {
            let d = cvt_i64(r);
            if d == 0 {
                0.0
            } else {
                cvt_i64(cur).wrapping_rem(d) as f64
            }
        }
        AssignOp::Pow => pow_checked(cur, r),
        AssignOp::Or => (cvt_i64(cur) | cvt_i64(r)) as f64,
        AssignOp::And => (cvt_i64(cur) & cvt_i64(r)) as f64,
        AssignOp::DivRaw => cur / r,
        AssignOp::ModNs => ns::modulo(cur, r),
        AssignOp::PowRaw => cur.powf(r),
        AssignOp::OrNs => (ns::fistp64(cur) | ns::fistp64(r)) as f64,
        AssignOp::AndNs => (ns::fistp64(cur) & ns::fistp64(r)) as f64,
    }
}

impl Context {
    /// Takes one iteration from the run's loop budget and from the one the host set
    /// ([`GlobalMemory::set_loop_budget`](crate::GlobalMemory::set_loop_budget)); false once either is spent.
    #[inline]
    pub(crate) fn spend_loop_iter(&mut self) -> bool {
        // the host's first: a cut that spends both is reported by it
        if self.global.take_loop_iteration() && self.loop_budget > 0 {
            self.loop_budget -= 1;
            true
        } else {
            false
        }
    }

    /// Charges a `memcpy` / `memset` of `n` cells to the loop budgets; false if they cannot cover it, and the call then
    /// does nothing.
    fn spend_cells(&mut self, n: usize) -> bool {
        let cost = (n / CELLS_PER_ITERATION) as i64;
        let ok = self.global.take_loop_iterations(cost as u64) && self.loop_budget >= cost;
        self.loop_budget = (self.loop_budget - cost).max(0);
        ok
    }

    #[inline]
    pub(crate) fn un(&mut self, op: UnOp, x: f64) -> f64 {
        match op {
            UnOp::Sin => x.sin(),
            UnOp::Cos => x.cos(),
            UnOp::Tan => x.tan(),
            UnOp::Asin => {
                if x < -1.0 || x > 1.0 {
                    0.0
                } else {
                    x.asin()
                }
            }
            UnOp::Acos => {
                if x < -1.0 || x > 1.0 {
                    0.0
                } else {
                    x.acos()
                }
            }
            UnOp::Atan => x.atan(),
            UnOp::Sqr => x * x,
            UnOp::Sqrt => x.abs().sqrt(),
            UnOp::Exp => x.exp(),
            UnOp::Neg => -x,
            UnOp::Log => {
                if x <= 0.0 {
                    0.0
                } else {
                    x.ln()
                }
            }
            UnOp::Log10 => {
                if x <= 0.0 {
                    0.0
                } else {
                    x.log10()
                }
            }
            UnOp::Abs => x.abs(),
            UnOp::Sign => {
                if x == 0.0 {
                    0.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    1.0
                }
            }
            UnOp::Rand => {
                let mut m = x.floor();
                if m < 1.0 {
                    m = 1.0;
                }
                f64::from(self.global.rand_u32()) * (1.0 / 4294967295.0) * m
            }
            UnOp::Floor => x.floor(),
            UnOp::Ceil => x.ceil(),
            UnOp::Invsqrt => {
                let num2 = x * 0.5;
                let bits = 0x5fe6_eb50_c7b5_37a9u64.wrapping_sub(x.to_bits() >> 1);
                let mut y = f64::from_bits(bits);
                y *= 1.5 - (num2 * y * y);
                if y.is_nan() { 0.0 } else { y }
            }
            UnOp::Bnot => b2f(x.abs() < CLOSE),
            UnOp::LogRaw => x.ln(),
            UnOp::Log10Raw => x.log10(),
            UnOp::AsinRaw => x.asin(),
            UnOp::AcosRaw => x.acos(),
            UnOp::SignNs => ns::sign(x),
            UnOp::InvsqrtNs => ns::invsqrt(x),
            UnOp::BnotNs => b2f(!ns::truthy(x)),
        }
    }

    #[inline]
    pub(crate) fn read(&self, l: Loc) -> f64 {
        match l {
            Loc::Scratch(i) => self.scratch[i as usize],
            Loc::Var(i) => self.vars[i as usize],
            Loc::Reg(i) => self.global.reg(i as usize),
            Loc::Mem(i) => self.mem.get(i),
            Loc::GMem(i) => self.global.gmem_get(i),
        }
    }

    #[inline]
    pub(crate) fn write(&mut self, l: Loc, v: f64) {
        match l {
            Loc::Scratch(i) => self.scratch[i as usize] = v,
            Loc::Var(i) => self.vars[i as usize] = v,
            Loc::Reg(i) => self.global.set_reg(i as usize, v),
            Loc::Mem(i) => self.mem.set(i, v, &self.global),
            Loc::GMem(i) => {
                let i = i as usize;
                if let Some(b) = self.global.block(i >> 16) {
                    b[i & BLOCK_MASK].store(v.to_bits(), Relaxed);
                }
            }
        }
    }

    /// Evaluate both operands of a binary function.  The C code evaluates arg0, then arg1, and
    /// only afterwards dereferences both result pointers.
    #[inline]
    fn pair(&mut self, a: &Node, b: &Node, defer: bool) -> (f64, f64) {
        if defer {
            let la = self.place(a, Loc::Scratch(a.out_slot()));
            let vb = self.val(b);
            (self.read(la), vb)
        } else {
            let x = self.val(a);
            let y = self.val(b);
            (x, y)
        }
    }

    /// Evaluate an instruction whose result is discarded.
    #[inline]
    fn discard(&mut self, n: &Node, s: u32) {
        if n.is_place() {
            let _ = self.place(n, Loc::Scratch(s));
        } else {
            let _ = self.val(n);
        }
    }

    /// Value of a node evaluated with a private out cell.
    pub(crate) fn val(&mut self, n: &Node) -> f64 {
        match n {
            Node::Const(v) => *v,
            Node::Var(l) => self.read(*l),
            Node::Un(op, a) => {
                let x = self.val(a);
                self.un(*op, x)
            }
            Node::Bin { op, args, defer } => {
                let (x, y) = self.pair(&args[0], &args[1], *defer);
                bin(*op, x, y)
            }
            Node::Chain { first, rest } => {
                let mut acc = self.val(first);
                for (step, r) in rest {
                    acc = match *step {
                        Step::Bin(op) => bin(op, acc, self.val(r)),
                        Step::And(ns) => {
                            if cond_true(ns, acc) {
                                b2f(cond_true(ns, self.val(r)))
                            } else {
                                0.0
                            }
                        }
                        Step::Or(ns) => {
                            if or_lhs_false(ns, acc) {
                                b2f(cond_true(ns, self.val(r)))
                            } else {
                                1.0
                            }
                        }
                    };
                }
                acc
            }
            Node::And(args, ns) => {
                if cond_true(*ns, self.val(&args[0])) {
                    b2f(cond_true(*ns, self.val(&args[1])))
                } else {
                    0.0
                }
            }
            Node::Or(args, ns) => {
                if or_lhs_false(*ns, self.val(&args[0])) {
                    b2f(cond_true(*ns, self.val(&args[1])))
                } else {
                    1.0
                }
            }
            Node::If { args, ns, .. } => {
                let c = self.val(&args[0]);
                if if_cond(*ns, c) {
                    self.val(&args[1])
                } else {
                    self.val(&args[2])
                }
            }
            Node::Exec2 { s, args } => {
                self.discard(&args[0], *s);
                self.val(&args[1])
            }
            Node::List { s, init, last } => {
                for it in init {
                    self.discard(it, *s);
                }
                self.val(last)
            }
            Node::FreeMbuf { arg } => self.val(arg),
            _ => {
                let l = self.place(n, Loc::Scratch(n.out_slot()));
                self.read(l)
            }
        }
    }

    /// Evaluate `n`; `out` is the cell the caller offered for plain results.  Returns where the
    /// result actually lives (a variable / memory cell for references, `out` otherwise).
    ///
    /// Only dispatches (the cheap arms stay inline): the heavier arms live in `place_*` helpers,
    /// so the frame of a nesting level is the frame of the one arm running.  Optimised builds
    /// inline them back.
    pub(crate) fn place(&mut self, n: &Node, out: Loc) -> Loc {
        match n {
            Node::Var(l) => *l,
            Node::If { args, ns, .. } => {
                let c = self.val(&args[0]);
                if if_cond(*ns, c) {
                    self.place(&args[1], out)
                } else {
                    self.place(&args[2], out)
                }
            }
            Node::Exec2 { s, args } => {
                self.discard(&args[0], *s);
                self.place(&args[1], out)
            }
            Node::Exec3 { s, args } => self.place_exec3(*s, args, out),
            Node::List { s, init, last } => self.place_list(*s, init, last),
            Node::Loop { s, args, ns } => self.place_loop(*s, args, *ns),
            Node::While { s, arg, ns } => self.place_while(*s, arg, *ns),
            Node::Set { args, filter, .. } => {
                let lp = self.place(&args[0], out);
                let v = self.val(&args[1]);
                self.write(lp, if *filter { ns::assign_filter(v) } else { v });
                lp
            }
            Node::OpAssign { op, args, .. } => self.place_op_assign(*op, args, out),
            Node::Mem {
                global, ns, arg, ..
            } => self.place_mem(*global, *ns, arg, out),
            Node::FreeMbuf { arg } => self.place(arg, out),
            Node::Memcpy { s, args, ns } => self.place_memcpy(*s, args, *ns),
            Node::Memset { s, args, ns } => self.place_memset(*s, args, *ns),
            // Plain value producers write into the caller-supplied cell.
            Node::Const(_)
            | Node::Un(..)
            | Node::Bin { .. }
            | Node::Chain { .. }
            | Node::And(..)
            | Node::Or(..) => {
                let v = self.val(n);
                self.write(out, v);
                out
            }
        }
    }

    #[cfg_attr(debug_assertions, inline(never))]
    fn place_exec3(&mut self, s: u32, args: &[Node; 3], out: Loc) -> Loc {
        // The C code passes the same out-pointer to arg0 and arg1.
        let mut vp = Loc::Scratch(s);
        vp = self.place(&args[0], vp);
        vp = self.place(&args[1], vp);
        let _ = vp;
        self.place(&args[2], out)
    }

    #[cfg_attr(debug_assertions, inline(never))]
    fn place_list(&mut self, s: u32, init: &[Node], last: &Node) -> Loc {
        for it in init {
            self.discard(it, s);
        }
        self.place(last, Loc::Scratch(s))
    }

    #[cfg_attr(debug_assertions, inline(never))]
    fn place_loop(&mut self, s: u32, args: &[Node; 2], ns: bool) -> Loc {
        let mut vp = Loc::Scratch(s);
        vp = self.place(&args[0], vp);
        let c = self.read(vp);
        let mut n = if ns {
            i64::from(ns::fistp32(c))
        } else {
            cvt_i64(c)
        };
        if n > MAX_LOOP {
            n = MAX_LOOP;
        }
        let mut i = 0;
        while i < n && self.spend_loop_iter() {
            vp = self.place(&args[1], Loc::Scratch(s));
            i += 1;
        }
        vp
    }

    #[cfg_attr(debug_assertions, inline(never))]
    fn place_while(&mut self, s: u32, arg: &Node, ns: bool) -> Loc {
        let mut vp = Loc::Scratch(s);
        let mut left = MAX_LOOP;
        loop {
            vp = self.place(arg, vp);
            let v = self.read(vp);
            if cond_true(ns, v) {
                left -= 1;
                if left != 0 && self.spend_loop_iter() {
                    continue;
                }
            }
            break;
        }
        vp
    }

    #[cfg_attr(debug_assertions, inline(never))]
    fn place_op_assign(&mut self, op: AssignOp, args: &[Node; 2], out: Loc) -> Loc {
        let lp = self.place(&args[0], out);
        let r = self.val(&args[1]);
        let cur = self.read(lp);
        let v = assign_op(op, cur, r);
        self.write(lp, v);
        lp
    }

    #[cfg_attr(debug_assertions, inline(never))]
    fn place_mem(&mut self, global: bool, ns: bool, arg: &Node, out: Loc) -> Loc {
        let x = self.val(arg);
        if let Some(i) = resolve_mem(x, global, ns) {
            if global { Loc::GMem(i) } else { Loc::Mem(i) }
        } else {
            self.write(out, 0.0);
            out
        }
    }

    #[cfg_attr(debug_assertions, inline(never))]
    fn place_memcpy(&mut self, s: u32, args: &[Node; 3], ns: bool) -> Loc {
        let dp = self.place(&args[0], Loc::Scratch(s));
        let sp = self.place(&args[1], Loc::Scratch(s + 1));
        let cp = self.place(&args[2], Loc::Scratch(s + 2));
        let dest = range_arg(self.read(dp), ns);
        let src = range_arg(self.read(sp), ns);
        let count = range_arg(self.read(cp), ns);
        if let Some((dest, src, n)) = LocalMem::copy_range(dest, src, count)
            && self.spend_cells(n)
        {
            self.mem.copy(dest, src, n, &self.global);
        }
        dp
    }

    #[cfg_attr(debug_assertions, inline(never))]
    fn place_memset(&mut self, s: u32, args: &[Node; 3], ns: bool) -> Loc {
        let dp = self.place(&args[0], Loc::Scratch(s));
        let vp = self.place(&args[1], Loc::Scratch(s + 1));
        let cp = self.place(&args[2], Loc::Scratch(s + 2));
        let dest = range_arg(self.read(dp), ns);
        let count = range_arg(self.read(cp), ns);
        let v = self.read(vp);
        if let Some((dest, n)) = LocalMem::fill_range(dest, count)
            && self.spend_cells(n)
        {
            self.mem.fill(dest, n, v, &self.global);
        }
        dp
    }
}
