//! Parser + compiler front end: a precedence-climbing re-implementation of the Bison grammar in
//! Compiler.y (same operator levels / associativity), building the evaluation tree with the
//! same constant folding and dead-instruction elimination as CompilerFunctions.c.

use crate::context::{CompileError, Context, Program};
use crate::lexer::{Tok, Token, lex};
use crate::ns::Dialect;
use crate::ns_pre;
use crate::tree::{
    BITAND_DEF, BITOR_DEF, FuncDef, FuncKind, Loc, Node, Step, lookup_func, lookup_func_ns, to_ns,
};

/// Default maximum nesting accepted.  The parser, the lowering pass, the interpreter and the drop
/// of the tree are recursive, so this bounds the stack a program can use: at this depth compiling,
/// running and dropping the worst construct fits a 256 KiB thread even in an unoptimised build
/// (see `Context::set_max_depth` for the per-level cost).  Real presets nest up to 24 levels.
const DEFAULT_MAX_DEPTH: u32 = 64;

/// The same for ns-eel2, whose rewriter turns infix operators into nested calls: the deepest real
/// presets need 122 levels there.  Fits a 1 MiB thread, an unoptimised build included.
const DEFAULT_MAX_DEPTH_NS: u32 = 256;

pub(crate) fn default_max_depth(dialect: Dialect) -> u32 {
    match dialect {
        Dialect::ProjectMEval => DEFAULT_MAX_DEPTH,
        Dialect::NsEel2 => DEFAULT_MAX_DEPTH_NS,
    }
}

/// Depth at which a left-associative spine of binary operators (`+ - * / ... && ||`) is flattened
/// into a `Node::Chain`.
/// Real expressions rarely exceed it, so they keep the nested shape (and its dedicated fast
/// nodes); only long sums and products take the loop.
const CHAIN_AT: u32 = 8;

/// `a op b` where `a` is a spine node (a non-deferred `Bin`, an `And` / `Or`, or a `Chain`): the
/// equivalent `Chain`, built without recursion however long the spine is.  Evaluation order is
/// unchanged (operands left to right, `&&` / `||` still short-circuit).
fn flatten(a: Node, step: Step, b: Node) -> Node {
    // Steps collected while walking down the spine are in reverse order.
    let mut tail = vec![(step, b)];
    let mut cur = a;
    loop {
        match cur {
            Node::Chain { first, mut rest } => {
                rest.extend(tail.into_iter().rev());
                return Node::Chain { first, rest };
            }
            Node::Bin {
                op,
                args,
                defer: false,
            } => {
                let [x, y] = *args;
                tail.push((Step::Bin(op), y));
                cur = x;
            }
            Node::And(args, ns) => {
                let [x, y] = *args;
                tail.push((Step::And(ns), y));
                cur = x;
            }
            Node::Or(args, ns) => {
                let [x, y] = *args;
                tail.push((Step::Or(ns), y));
                cur = x;
            }
            first => {
                tail.reverse();
                return Node::Chain {
                    first: Box::new(first),
                    rest: tail,
                };
            }
        }
    }
}

/// `prjm_eval_compiler_node_t`
struct CNode {
    node: Node,
    is_list: bool,
    /// `instr_is_const_expr`
    ic: bool,
    /// `instr_is_state_changing`
    is: bool,
    /// `list_is_const_expr`
    lc: bool,
    /// `list_is_state_changing`
    ls: bool,
    hazard: bool,
    depth: u32,
}

struct Parser<'a> {
    ctx: &'a mut Context,
    toks: Vec<Token>,
    pos: usize,
    next_slot: u32,
    rdepth: u32,
    /// Compile for `Dialect::NsEel2`.
    ns: bool,
}

/// How the expression being parsed continues (see `Parser::next_op`).
enum Next {
    Done,
    /// `[` (megabuf index)
    Index,
    /// `?` (ternary)
    Ternary,
    /// Binary operator: (binding level, right-associative, function name)
    Binary(u8, bool, &'static str),
}

type PResult<T> = Result<T, CompileError>;

fn tok_desc(t: &Tok) -> String {
    match t {
        Tok::Num(v) => format!("number {v}"),
        Tok::Var(n) => format!("variable \"{n}\""),
        Tok::Func(n) => format!("function \"{n}\""),
        Tok::Gmem => "\"gmem\"".into(),
        Tok::AddOp => "\"+=\"".into(),
        Tok::SubOp => "\"-=\"".into(),
        Tok::ModOp => "\"%=\"".into(),
        Tok::OrOp => "\"|=\"".into(),
        Tok::AndOp => "\"&=\"".into(),
        Tok::DivOp => "\"/=\"".into(),
        Tok::MulOp => "\"*=\"".into(),
        Tok::PowOp => "\"^=\"".into(),
        Tok::Equal => "\"==\"".into(),
        Tok::BelEq => "\"<=\"".into(),
        Tok::AboEq => "\">=\"".into(),
        Tok::NotEq => "\"!=\"".into(),
        Tok::BoolOr => "\"||\"".into(),
        Tok::BoolAnd => "\"&&\"".into(),
        Tok::Ch(c) => format!("'{}'", *c as char),
        Tok::Undef(c) => format!("invalid character {:?}", *c as char),
        Tok::Eof => "end of input".into(),
    }
}

/// (precedence, right-assoc, function name) of an infix token.  Levels follow the `%left` /
/// `%right` declaration order in Compiler.y, lowest first.
fn infix(t: &Tok) -> Option<(u8, bool, &'static str)> {
    Some(match t {
        Tok::Ch(b'=') => (2, true, "_set"),
        Tok::AddOp => (3, true, "_addop"),
        Tok::SubOp => (3, true, "_subop"),
        Tok::MulOp => (4, true, "_mulop"),
        Tok::DivOp => (4, true, "_divop"),
        Tok::ModOp => (4, true, "_modop"),
        Tok::PowOp => (5, true, "_powop"),
        Tok::OrOp => (5, true, "_orop"),
        Tok::AndOp => (5, true, "_andop"),
        Tok::Ch(b'?') => (6, true, "?"),
        Tok::BoolOr => (7, false, "_or"),
        Tok::BoolAnd => (8, false, "_and"),
        Tok::Ch(b'|') => (9, false, "/*or*/"),
        Tok::Ch(b'&') => (10, false, "/*and*/"),
        Tok::Equal => (11, false, "_equal"),
        Tok::NotEq => (11, false, "_noteq"),
        Tok::Ch(b'>') => (12, false, "_above"),
        Tok::AboEq => (12, false, "_aboeq"),
        Tok::Ch(b'<') => (13, false, "_below"),
        Tok::BelEq => (13, false, "_beleq"),
        Tok::Ch(b'+') => (14, false, "_add"),
        Tok::Ch(b'-') => (14, false, "_sub"),
        Tok::Ch(b'*') => (15, false, "_mul"),
        Tok::Ch(b'/') => (15, false, "_div"),
        Tok::Ch(b'%') => (16, false, "_mod"),
        Tok::Ch(b'^') => (18, false, "pow"),
        _ => return None,
    })
}

fn starts_expr(t: &Tok) -> bool {
    matches!(
        t,
        Tok::Num(_)
            | Tok::Var(_)
            | Tok::Func(_)
            | Tok::Gmem
            | Tok::Ch(b'(')
            | Tok::Ch(b'-')
            | Tok::Ch(b'+')
            | Tok::Ch(b'!')
    )
}

impl<'a> Parser<'a> {
    fn peek(&self) -> &Tok {
        &self.toks[self.pos].tok
    }

    fn peek_at(&self, off: usize) -> &Tok {
        let i = (self.pos + off).min(self.toks.len() - 1);
        &self.toks[i].tok
    }

    fn err_at(&self, idx: usize, msg: String) -> CompileError {
        let t = &self.toks[idx.min(self.toks.len() - 1)];
        CompileError {
            message: msg,
            line: t.line,
            column: t.col,
            column_end: t.col + t.len,
        }
    }

    fn unexpected(&self) -> CompileError {
        self.err_at(
            self.pos,
            format!("syntax error, unexpected {}", tok_desc(self.peek())),
        )
    }

    /// Minimum binding level of a unary `-` / `+` operand: projectm-eval binds the sign tighter
    /// than everything (`-2^2` is `(-2)^2`).
    fn unary_level(&self) -> u8 {
        20
    }

    fn expect(&mut self, c: u8) -> PResult<()> {
        if *self.peek() == Tok::Ch(c) {
            self.pos += 1;
            Ok(())
        } else {
            Err(self.unexpected())
        }
    }

    fn alloc(&mut self) -> u32 {
        let s = self.next_slot;
        self.next_slot += 4;
        s
    }

    // ---- node construction (CompilerFunctions.c) ----

    fn constant(&self, v: f64) -> CNode {
        CNode {
            node: Node::Const(v),
            is_list: false,
            ic: true,
            is: false,
            lc: true,
            ls: false,
            hazard: false,
            depth: 1,
        }
    }

    fn variable(&mut self, name: &str) -> CNode {
        let v = self.ctx.var(name);
        CNode {
            node: Node::Var(self.ctx.loc_of(v)),
            is_list: false,
            ic: false,
            is: false,
            lc: false,
            ls: false,
            hazard: false,
            depth: 1,
        }
    }

    fn named(&mut self, name: &str, args: Vec<CNode>, at: usize) -> PResult<CNode> {
        let def = match name {
            "/*or*/" => BITOR_DEF,
            "/*and*/" => BITAND_DEF,
            _ => lookup_func(name)
                .ok_or_else(|| self.err_at(at, format!("unknown function \"{name}\"")))?,
        };
        let def = if self.ns { to_ns(def) } else { def };
        self.func(def, name, args, at)
    }

    /// `prjm_eval_compiler_create_function` + `_create_expression`.
    fn func(&mut self, def: FuncDef, name: &str, args: Vec<CNode>, at: usize) -> PResult<CNode> {
        if def.argc != args.len() {
            return Err(self.err_at(
                at,
                format!(
                    "Invalid argument count for function \"{}\": Expected {}, but {} given.",
                    name,
                    def.argc,
                    args.len()
                ),
            ));
        }
        let args_const = args.iter().all(|a| a.lc);
        let args_state = args.iter().any(|a| a.ls);
        // A left spine of binary operators past `CHAIN_AT` levels is flattened into one `Chain`
        // node, which is evaluated by a loop: its recursion depth is that of its operands, not
        // of the number of terms.
        let ns = self.ns;
        let chain = matches!(def.kind, FuncKind::Bin(_) | FuncKind::And | FuncKind::Or)
            && args[0].depth >= CHAIN_AT
            && matches!(
                args[0].node,
                Node::Bin { defer: false, .. } | Node::And(..) | Node::Or(..) | Node::Chain { .. }
            );
        let depth = if chain {
            args[0].depth.max(1 + args[1].depth)
        } else {
            1 + args.iter().map(|a| a.depth).max().unwrap_or(0)
        };
        if depth > self.ctx.max_depth {
            return Err(self.err_at(at, "expression nested too deeply".into()));
        }
        let hazard_args = args.iter().any(|a| a.hazard);
        let b_hazard = args.get(1).map(|a| a.hazard).unwrap_or(false);
        let a_place = args.first().map(|a| a.node.is_place()).unwrap_or(false);

        let mut it = args.into_iter().map(|a| a.node);
        // `args.len() == def.argc` was checked above, so the default is never produced.
        let mut next = || it.next().unwrap_or(Node::Const(0.0));
        let node = match def.kind {
            FuncKind::If => {
                let s = self.alloc();
                Node::If {
                    s,
                    args: Box::new([next(), next(), next()]),
                    ns,
                }
            }
            FuncKind::Bin(op) if chain => {
                let (a, b) = (next(), next());
                flatten(a, Step::Bin(op), b)
            }
            FuncKind::And if chain => {
                let (a, b) = (next(), next());
                flatten(a, Step::And(ns), b)
            }
            FuncKind::Or if chain => {
                let (a, b) = (next(), next());
                flatten(a, Step::Or(ns), b)
            }
            FuncKind::And => Node::And(Box::new([next(), next()]), ns),
            FuncKind::Or => Node::Or(Box::new([next(), next()]), ns),
            FuncKind::Loop => {
                let s = self.alloc();
                Node::Loop {
                    s,
                    args: Box::new([next(), next()]),
                    ns,
                }
            }
            FuncKind::While => {
                let s = self.alloc();
                Node::While {
                    s,
                    arg: Box::new(next()),
                    ns,
                }
            }
            FuncKind::Un(op) => Node::Un(op, Box::new(next())),
            FuncKind::Bin(op) => Node::Bin {
                op,
                args: Box::new([next(), next()]),
                defer: a_place && b_hazard,
            },
            FuncKind::Assign(op) => {
                let s = self.alloc();
                Node::OpAssign {
                    op,
                    s,
                    args: Box::new([next(), next()]),
                }
            }
            FuncKind::Set => {
                let s = self.alloc();
                Node::Set {
                    s,
                    args: Box::new([next(), next()]),
                    filter: ns,
                }
            }
            FuncKind::Exec2 => {
                let s = self.alloc();
                Node::Exec2 {
                    s,
                    args: Box::new([next(), next()]),
                }
            }
            FuncKind::Exec3 => {
                let s = self.alloc();
                Node::Exec3 {
                    s,
                    args: Box::new([next(), next(), next()]),
                }
            }
            FuncKind::Mem { global } => {
                let s = self.alloc();
                Node::Mem {
                    global,
                    ns,
                    s,
                    arg: Box::new(next()),
                }
            }
            FuncKind::FreeMbuf => Node::FreeMbuf {
                arg: Box::new(next()),
            },
            FuncKind::Memcpy => {
                let s = self.alloc();
                Node::Memcpy {
                    s,
                    args: Box::new([next(), next(), next()]),
                    ns,
                }
            }
            FuncKind::Memset => {
                let s = self.alloc();
                Node::Memset {
                    s,
                    args: Box::new([next(), next(), next()]),
                    ns,
                }
            }
        };

        let ic = args_const && def.is_const;
        let is = args_state || def.is_state_changing;
        let hazard = hazard_args || node.kind_hazard();
        if ic && !is {
            // Compile-time evaluation of constant subtrees.
            let v = self.fold(&node);
            return Ok(CNode {
                node: Node::Const(v),
                is_list: false,
                ic: true,
                is: false,
                lc: true,
                ls: false,
                hazard: false,
                depth: 1,
            });
        }
        Ok(CNode {
            node,
            is_list: false,
            ic,
            is,
            lc: ic,
            ls: is,
            hazard,
            depth,
        })
    }

    fn fold(&mut self, node: &Node) -> f64 {
        // Constant loops fold to what projectm-eval's compile-time evaluation leaves in the out
        // cell (which `exec3(a, loop(0, 0), 0)` can observe), without iterating: the body has no
        // effects, so only whether it ran at all matters.
        match node {
            Node::Loop { args, ns, .. } => {
                if let [Node::Const(count), Node::Const(body)] = &**args {
                    let n = if *ns {
                        i64::from(crate::ns::fistp32(*count))
                    } else {
                        crate::eval::cvt_i64(*count)
                    };
                    return if n > 0 { *body } else { *count };
                }
            }
            Node::While { arg, .. } => {
                // The result is the last condition value, which is the same on every iteration.
                if let Node::Const(cond) = **arg {
                    return cond;
                }
            }
            _ => {}
        }
        self.ctx.ensure_scratch(self.next_slot as usize);
        let l = self.ctx.place(node, Loc::Scratch(0));
        self.ctx.read(l)
    }

    /// `prjm_eval_compiler_add_instruction`
    fn add_instruction(&mut self, list: CNode, instr: CNode) -> CNode {
        let mut node = if !list.is_list {
            if !list.is {
                // A preceding non-state-changing expression does nothing useful.
                return instr;
            }
            let s = self.alloc();
            CNode {
                node: Node::List {
                    s,
                    init: Vec::new(),
                    last: Box::new(list.node),
                },
                is_list: true,
                ic: list.ic,
                is: list.is,
                lc: list.lc,
                ls: list.ls,
                hazard: list.hazard,
                depth: list.depth + 1,
            }
        } else {
            list
        };
        if let Node::List { init, last, .. } = &mut node.node {
            // A list of >= 2 statements whose tail is not state-changing drops that tail.
            if init.is_empty() || node.is {
                init.push(std::mem::replace(&mut **last, instr.node));
            } else {
                **last = instr.node;
            }
        }
        node.ic = instr.lc;
        node.is = instr.ls;
        node.lc = node.lc && instr.lc;
        node.ls = node.ls || instr.ls;
        node.hazard = node.hazard || instr.hazard;
        node.depth = node.depth.max(instr.depth + 1);
        node
    }

    // ---- grammar ----

    /// Counts one level of source nesting against `max_depth`.
    #[inline(never)]
    fn enter(&mut self) -> PResult<()> {
        self.rdepth += 1;
        if self.rdepth > self.ctx.max_depth {
            return Err(self.err_at(self.pos, "expression nested too deeply".into()));
        }
        Ok(())
    }

    // The recursive descent below (`parse_expr` .. `parse_prefix`) is stack bound: each level of
    // source nesting costs the frames of the functions on its path.  They are kept small on
    // purpose (the work that does not recurse lives in non-recursive helpers such as `named`),
    // because an unoptimised build gives every temporary its own stack slot.

    fn parse_instr_list(&mut self) -> PResult<CNode> {
        match self.parse_expr(0) {
            Ok(list) if matches!(self.peek(), Tok::Ch(b';')) => self.parse_instr_rest(list),
            r => r,
        }
    }

    fn parse_instr_rest(&mut self, mut list: CNode) -> PResult<CNode> {
        while *self.peek() == Tok::Ch(b';') {
            self.pos += 1;
            match self.peek() {
                Tok::Ch(b';') | Tok::Ch(b',') | Tok::Ch(b')') | Tok::Eof => continue,
                Tok::Ch(b'(') if *self.peek_at(1) == Tok::Ch(b')') => {
                    self.pos += 2;
                }
                t if starts_expr(t) => {
                    let e = self.parse_expr(0)?;
                    list = self.add_instruction(list, e);
                }
                _ => return Err(self.unexpected()),
            }
        }
        Ok(list)
    }

    /// An expression whose operators all bind at least as tight as `min`.  A parse error ends the
    /// whole parse, so `rdepth` is only restored on success.
    fn parse_expr(&mut self, min: u8) -> PResult<CNode> {
        self.enter()?;
        let r = match self.parse_prefix() {
            Ok(lhs) => self.parse_infix(lhs, min),
            e => e,
        };
        self.rdepth -= 1;
        r
    }

    /// The operator at the cursor, if one continues an expression of binding level `min`.
    fn next_op(&self, min: u8) -> Next {
        if *self.peek() == Tok::Ch(b'[') {
            return Next::Index;
        }
        match infix(self.peek()) {
            Some((prec, _, "?")) if prec >= min => Next::Ternary,
            Some((prec, right, name)) if prec >= min => Next::Binary(prec, right, name),
            _ => Next::Done,
        }
    }

    fn parse_infix(&mut self, mut lhs: CNode, min: u8) -> PResult<CNode> {
        loop {
            let at = self.pos;
            let next = match self.next_op(min) {
                Next::Done => return Ok(lhs),
                Next::Index => self.parse_index(lhs, at),
                Next::Ternary => {
                    self.pos += 1;
                    self.parse_ternary(lhs, at)
                }
                Next::Binary(prec, right, name) => {
                    self.pos += 1;
                    self.parse_binary(lhs, (prec, right, name), at)
                }
            };
            lhs = next?;
        }
    }

    fn parse_binary(
        &mut self,
        lhs: CNode,
        (prec, right, name): (u8, bool, &'static str),
        at: usize,
    ) -> PResult<CNode> {
        let rhs = self.parse_expr(if right { prec } else { prec + 1 })?;
        self.named(name, vec![lhs, rhs], at)
    }

    /// `lhs[off]` / `lhs[]`: the megabuf cell at `lhs + off`.
    fn parse_index(&mut self, lhs: CNode, at: usize) -> PResult<CNode> {
        self.pos += 1;
        let idx = if *self.peek() == Tok::Ch(b']') {
            self.pos += 1;
            lhs
        } else {
            let off = self.parse_expr(0)?;
            self.expect(b']')?;
            self.named("_add", vec![lhs, off], at)?
        };
        self.named("_mem", vec![idx], at)
    }

    /// `cond ? a : b` after the `?`.
    fn parse_ternary(&mut self, cond: CNode, at: usize) -> PResult<CNode> {
        let tv = self.parse_expr(0)?;
        self.expect(b':')?;
        let fv = self.parse_expr(6)?;
        self.named("_if", vec![cond, tv, fv], at)
    }

    fn parse_prefix(&mut self) -> PResult<CNode> {
        let at = self.pos;
        match self.peek() {
            Tok::Num(_) => self.parse_num(),
            Tok::Var(_) => self.parse_var(),
            Tok::Func(_) => self.parse_call(at),
            Tok::Gmem => self.parse_gmem(at),
            Tok::Ch(b'(') => self.parse_paren(),
            Tok::Ch(b'-') => self.parse_prefixed(at, Some("_neg"), self.unary_level()),
            Tok::Ch(b'+') => self.parse_prefixed(at, None, self.unary_level()),
            Tok::Ch(b'!') => self.parse_prefixed(at, Some("_not"), 18),
            _ => Err(self.unexpected()),
        }
    }

    fn parse_num(&mut self) -> PResult<CNode> {
        let Tok::Num(v) = *self.peek() else {
            return Err(self.unexpected());
        };
        self.pos += 1;
        Ok(self.constant(v))
    }

    fn parse_var(&mut self) -> PResult<CNode> {
        let Tok::Var(name) = self.peek().clone() else {
            return Err(self.unexpected());
        };
        self.pos += 1;
        Ok(self.variable(&name))
    }

    /// A prefix operator (`-`, `+`, `!`) and its operand; `func` is the function it applies
    /// (`None` for the no-op `+`).
    fn parse_prefixed(&mut self, at: usize, func: Option<&str>, level: u8) -> PResult<CNode> {
        self.pos += 1;
        let v = self.parse_expr(level)?;
        match func {
            Some(f) => self.named(f, vec![v], at),
            None => Ok(v),
        }
    }

    fn parse_call(&mut self, at: usize) -> PResult<CNode> {
        let name = self.func_name()?;
        let args = self.call_args(false)?;
        self.finish_call(at, &name, args, false)
    }

    /// Builds the call once its arguments are parsed.
    fn finish_call(&mut self, at: usize, name: &str, args: Vec<CNode>, ns: bool) -> PResult<CNode> {
        let def = if ns {
            lookup_func_ns(name)
        } else {
            lookup_func(name)
        };
        match def {
            Some(def) => self.func(def, name, args, at),
            None => Err(self.err_at(at, format!("unknown function \"{name}\""))),
        }
    }

    /// Takes the name of the `Tok::Func` at the cursor.
    fn func_name(&mut self) -> PResult<String> {
        let Tok::Func(name) = self.peek().clone() else {
            return Err(self.unexpected());
        };
        self.pos += 1;
        Ok(name)
    }

    /// `( arg {, arg} )`; an argument is an instruction list, or one expression for ns-eel2.
    fn call_args(&mut self, ns: bool) -> PResult<Vec<CNode>> {
        self.expect(b'(')?;
        let mut args = Vec::new();
        loop {
            let arg = if ns {
                self.ns_expr(0)
            } else {
                self.parse_instr_list()
            };
            // Not `args.push(arg?)`: the `?` temporaries enlarge this recursive frame.
            #[allow(clippy::question_mark)]
            match arg {
                Ok(a) => args.push(a),
                Err(e) => return Err(e),
            }
            if !matches!(self.peek(), Tok::Ch(b',')) {
                break;
            }
            self.pos += 1;
        }
        self.expect(b')')?;
        Ok(args)
    }

    fn parse_gmem(&mut self, at: usize) -> PResult<CNode> {
        self.pos += 1;
        self.expect(b'[')?;
        let idx = if *self.peek() == Tok::Ch(b']') {
            self.constant(0.0)
        } else {
            self.parse_expr(0)?
        };
        self.expect(b']')?;
        self.named("_gmem", vec![idx], at)
    }

    fn parse_paren(&mut self) -> PResult<CNode> {
        self.pos += 1;
        let n = self.parse_instr_list();
        if n.is_ok() {
            self.expect(b')')?;
        }
        n
    }
}

/// ns-eel2: the source rewriter (`ns_pre`) has already turned every `= ?: && || ==... % ^ [ ] !`
/// into a call, so what is left is the grammar of `nseel-caltab.c`: `| & + - * / %` over unary
/// minus, calls and parentheses, one expression per `;`-separated segment.
impl<'a> Parser<'a> {
    /// Binding level of the infix tokens left after the rewrite.  `%` is the sequencing operator
    /// (the compiler's `FN_MODULO` entry is `exec2`; the real modulo is the rewritten `_mod`).
    fn ns_infix(t: &Tok) -> Option<(u8, &'static str)> {
        Some(match t {
            Tok::Ch(b'|') => (1, "/*or*/"),
            Tok::Ch(b'&') => (2, "/*and*/"),
            Tok::Ch(b'+') => (3, "_add"),
            Tok::Ch(b'-') => (3, "_sub"),
            Tok::Ch(b'*') => (4, "_mul"),
            Tok::Ch(b'/') => (4, "_div"),
            Tok::Ch(b'%') => (4, "exec2"),
            _ => return None,
        })
    }

    fn ns_expr(&mut self, min: u8) -> PResult<CNode> {
        self.enter()?;
        let r = match self.ns_prefix() {
            Ok(lhs) => self.ns_infix_loop(lhs, min),
            e => e,
        };
        self.rdepth -= 1;
        r
    }

    fn ns_infix_loop(&mut self, mut lhs: CNode, min: u8) -> PResult<CNode> {
        while let Some((prec, name)) = Self::ns_infix(self.peek()) {
            if prec < min {
                break;
            }
            let at = self.pos;
            self.pos += 1;
            let next = self.ns_binary(lhs, prec, name, at);
            lhs = next?;
        }
        Ok(lhs)
    }

    fn ns_binary(&mut self, lhs: CNode, prec: u8, name: &'static str, at: usize) -> PResult<CNode> {
        let rhs = self.ns_expr(prec + 1)?;
        self.named(name, vec![lhs, rhs], at)
    }

    fn ns_prefix(&mut self) -> PResult<CNode> {
        let at = self.pos;
        match self.peek() {
            Tok::Num(_) => self.parse_num(),
            Tok::Var(_) => self.parse_var(),
            Tok::Func(_) => self.ns_call(at),
            Tok::Ch(b'(') => self.ns_paren(),
            // `UMINUS` / `UPLUS` bind tighter than every infix operator.
            Tok::Ch(b'-') => self.ns_sign(at, true),
            Tok::Ch(b'+') => self.ns_sign(at, false),
            _ => Err(self.unexpected()),
        }
    }

    fn ns_paren(&mut self) -> PResult<CNode> {
        self.pos += 1;
        let n = self.ns_expr(0);
        if n.is_ok() {
            self.expect(b')')?;
        }
        n
    }

    /// A unary sign and its operand (another prefix expression, one nesting level deeper).
    fn ns_sign(&mut self, at: usize, negate: bool) -> PResult<CNode> {
        self.pos += 1;
        self.enter()?;
        let v = self.ns_prefix();
        self.rdepth -= 1;
        let v = v?;
        if negate {
            self.named("_neg", vec![v], at)
        } else {
            Ok(v)
        }
    }

    fn ns_call(&mut self, at: usize) -> PResult<CNode> {
        let name = self.func_name()?;
        if !Self::is_bool_call(&name) {
            let args = self.call_args(true)?;
            return self.finish_call(at, &name, args, true);
        }
        self.ns_bool_spine(at, name)
    }

    fn is_bool_call(name: &str) -> bool {
        name.eq_ignore_ascii_case("_and") || name.eq_ignore_ascii_case("_or")
    }

    /// The rewriter nests a `&&` / `||` chain to the left (`_and(_or(_and(a,b),c),d)`): the first
    /// argument of each call is the next call.  Walking that spine with a loop instead of
    /// recursion makes the chain cost no nesting depth or stack, however many terms it has.
    #[inline(never)]
    fn ns_bool_spine(&mut self, at: usize, name: String) -> PResult<CNode> {
        let mut spine = vec![(at, name)];
        self.expect(b'(')?;
        while let Tok::Func(n) = self.peek()
            && Self::is_bool_call(n)
            && *self.peek_at(1) == Tok::Ch(b'(')
        {
            let at = self.pos;
            let n = self.func_name()?;
            self.pos += 1;
            spine.push((at, n));
        }
        let mut first = Some(self.ns_expr(0)?);
        while let Some((at, name)) = spine.pop() {
            let mut args = Vec::new();
            args.extend(first.take());
            while *self.peek() == Tok::Ch(b',') {
                self.pos += 1;
                args.push(self.ns_expr(0)?);
            }
            self.expect(b')')?;
            first = Some(self.finish_call(at, &name, args, true)?);
        }
        first.ok_or_else(|| self.unexpected())
    }

    /// `NSEEL_code_compile`: each `;`-separated segment is parsed on its own and the first one
    /// that fails rejects the whole text.
    fn ns_program(&mut self) -> PResult<Option<CNode>> {
        let mut list: Option<CNode> = None;
        loop {
            while *self.peek() == Tok::Ch(b';') {
                self.pos += 1;
            }
            if *self.peek() == Tok::Eof {
                return Ok(list);
            }
            let e = self.ns_expr(0)?;
            if !matches!(self.peek(), Tok::Ch(b';') | Tok::Eof) {
                return Err(self.unexpected());
            }
            list = Some(match list {
                None => e,
                Some(l) => self.add_instruction(l, e),
            });
        }
    }
}

pub(crate) fn compile(ctx: &mut Context, src: &str) -> Result<Program, CompileError> {
    let ns = ctx.dialect() == Dialect::NsEel2;
    let rewritten;
    let src = if ns {
        rewritten =
            ns_pre::preprocess(src.as_bytes(), ctx.max_depth).map_err(|()| CompileError {
                message: "expression nested too deeply".into(),
                line: 1,
                column: 0,
                column_end: 0,
            })?;
        String::from_utf8_lossy(&rewritten)
    } else {
        std::borrow::Cow::Borrowed(src)
    };
    let toks = lex(&src, ns);
    // Undefined characters are scanner errors regardless of where the parser stands.
    let mut p = Parser {
        ctx,
        toks,
        pos: 0,
        next_slot: 4,
        rdepth: 0,
        ns,
    };
    let root = if ns {
        match p.ns_program()? {
            Some(r) => r,
            None => return Ok(Program::new(None, 4, p.ctx.id())),
        }
    } else {
        if *p.peek() == Tok::Eof {
            return Ok(Program::new(None, 4, p.ctx.id()));
        }
        let root = p.parse_instr_list()?;
        if *p.peek() != Tok::Eof {
            return Err(p.unexpected());
        }
        root
    };
    let n = p.next_slot;
    let id = p.ctx.id();
    Ok(Program::new(Some(crate::fast::lower(root.node)), n, id))
}
