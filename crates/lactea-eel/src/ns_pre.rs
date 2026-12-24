//! The ns-eel2 source rewriter (`preprocessCode` in `nseel-compiler.c`), the front half of
//! [`Dialect::NsEel2`](crate::Dialect::NsEel2) compilation.
//!
//! ns-eel2 does not parse most of its operators in the Bison grammar.  Before the grammar sees the
//! text, this pass strips comments, expands `$PI` / `$E` / `$PHI` / `$X..` / `$'c'`, turns a `;`
//! inside parentheses into the statement-sequencing `%`, and rewrites every `= += -= *= /= %= |= &=
//! ^= == != < > <= >= && || % ^ [ ] ! ?` into a call (`_set(a,b)`, `_if(c,a,b)`, `_mem(i)` ...)
//! by scanning left and right of the operator for its operands.  Operator precedence is therefore
//! a consequence of those scans, not of a precedence table: `^` and `%` take the single adjacent
//! operand on each side (one left-associative level), the comparisons and `&&` / `||` take
//! everything up to the nearest separator (`||` and `&&` share one left-associative level, below
//! the comparisons, and the arithmetic and bitwise operators sit inside their operands), and `=`
//! and `?:` take the whole rest of the expression.  What is left (`+ - * / & |`, unary `-`, the
//! sequencing `%`, calls, parentheses) is the grammar of `nseel-caltab.c`, parsed in `parser.rs`.
//!
//! The port keeps the scans byte for byte, including their quirks (see the comments), because the
//! rewritten text is what decides how a preset's expression evaluates.

// The recursion of the rewriter (the right-hand side of an operator is rewritten by a recursive
// call) is bounded by the caller's `Context::max_depth`; the C code has no limit and needs a deep
// native stack for adversarial input.

use crate::lexer::is_space;

fn is_alnum(c: u8) -> bool {
    c.is_ascii_alphanumeric()
}

/// Scan sets of the rewriter's `symbollists[]` (`""` means "the operand is one identifier or
/// parenthesised group").
const LISTS: [&[u8]; 6] = [b"", b":(,;?%", b",):?;", b",);", b",);", b""];

struct Sym {
    op: [u8; 2],
    lscan: i8,
    rscan: u8,
    func: &'static str,
}

impl Sym {
    fn bool_chain(&self) -> bool {
        matches!(self.func, "_and" | "_or")
    }
}

const fn sym(a: u8, b: u8, lscan: i8, rscan: u8, func: &'static str) -> Sym {
    Sym {
        op: [a, b],
        lscan,
        rscan,
        func,
    }
}

/// `preprocSymbols[]`, in the scan order of the C code.
const SYMBOLS: [Sym; 22] = [
    sym(b'+', b'=', 0, 3, "_addop"),
    sym(b'-', b'=', 0, 3, "_subop"),
    sym(b'%', b'=', 0, 3, "_modop"),
    sym(b'|', b'=', 0, 3, "_orop"),
    sym(b'&', b'=', 0, 3, "_andop"),
    sym(b'/', b'=', 0, 3, "_divop"),
    sym(b'*', b'=', 0, 3, "_mulop"),
    sym(b'^', b'=', 0, 3, "_powop"),
    sym(b'=', b'=', 1, 2, "_equal"),
    sym(b'<', b'=', 1, 2, "_beleq"),
    sym(b'>', b'=', 1, 2, "_aboeq"),
    sym(b'<', 0, 1, 2, "_below"),
    sym(b'>', 0, 1, 2, "_above"),
    sym(b'!', b'=', 1, 2, "_noteq"),
    sym(b'|', b'|', 1, 2, "_or"),
    sym(b'&', b'&', 1, 2, "_and"),
    sym(b'=', 0, 0, 3, "_set"),
    sym(b'%', 0, 0, 0, "_mod"),
    sym(b'^', 0, 0, 0, "pow"),
    sym(b'[', 0, 0, 5, ""),
    sym(b'!', 0, -1, 0, ""),
    sym(b'?', 0, 1, 4, ""),
];
const SYM_BRACKET: usize = 19;
const SYM_NOT: usize = 20;
const SYM_QUESTION: usize = 21;

/// `strtoul(s, &end, 16)` on a 32-bit `unsigned long` (MSVC): returns the value, saturating at
/// `0xFFFFFFFF`, and the index just after the consumed text (`0` consumed when no digit follows).
fn strtoul16(s: &[u8]) -> (u32, usize) {
    let mut i = 0;
    while i < s.len() && is_space(s[i]) {
        i += 1;
    }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    if i + 2 < s.len()
        && s[i] == b'0'
        && (s[i + 1] == b'x' || s[i + 1] == b'X')
        && s[i + 2].is_ascii_hexdigit()
    {
        i += 2;
    }
    let first = i;
    let (v, over, used) = crate::lexer::hex_prefix(&s[i..], u64::from(u32::MAX));
    i += used;
    if i == first {
        return (0, 0);
    }
    let v = if over {
        u32::MAX
    } else if neg {
        (v as u32).wrapping_neg()
    } else {
        v as u32
    };
    (v, i)
}

/// Rewrites `src` as `preprocessCode` does.  `Err` only when the nesting exceeds `max_depth`.
pub(crate) fn preprocess(src: &[u8], max_depth: u32) -> Result<Vec<u8>, ()> {
    let src = match src.iter().position(|&c| c == 0) {
        Some(n) => &src[..n],
        None => src,
    };
    rewrite(src, 0, max_depth)
}

/// The C code reads a NUL terminated string; indices past the end read 0.
#[inline(always)]
fn byte(src: &[u8], i: usize) -> u8 {
    src.get(i).copied().unwrap_or(0)
}

/// `$` constants (`$xFF`, `$'a'`, `$PI`, `$E`, `$PHI`): the replacement text is appended to `buf`
/// and the index after the constant returned; `None` if `p` does not start one.
#[inline(never)]
fn dollar_constant(src: &[u8], p: usize, buf: &mut Vec<u8>) -> Option<usize> {
    let at = |i: usize| byte(src, i);
    let c1 = at(p + 1).to_ascii_uppercase();
    if c1 == b'X' {
        let (v, used) = strtoul16(&src[(p + 2).min(src.len())..]);
        buf.extend_from_slice(v.to_string().as_bytes());
        return Some(p + 2 + used);
    }
    if at(p + 1) == b'\'' && at(p + 2) != 0 && at(p + 3) == b'\'' {
        buf.extend_from_slice(at(p + 2).to_string().as_bytes());
        return Some(p + 4);
    }
    if c1 == b'P' && at(p + 2).eq_ignore_ascii_case(&b'I') {
        buf.extend_from_slice(b"3.141592653589793");
        return Some(p + 3);
    }
    if c1 == b'E' {
        buf.extend_from_slice(b"2.71828183");
        return Some(p + 2);
    }
    if c1 == b'P' && at(p + 2).eq_ignore_ascii_case(&b'H') && at(p + 3).eq_ignore_ascii_case(&b'I')
    {
        buf.extend_from_slice(b"1.61803399");
        return Some(p + 4);
    }
    None
}

/// `;` inside parentheses (`p` is the index after it): `%` (sequencing) when the next code
/// character starts an operand, otherwise a blank.
#[inline(never)]
fn paren_semicolon(src: &[u8], p: usize) -> u8 {
    let at = |i: usize| byte(src, i);
    let mut q = 0usize;
    let mut comment = 0u8;
    let mut nc;
    loop {
        nc = at(p + q);
        if nc == 0 {
            break;
        }
        if comment == 0 && nc == b'/' {
            if at(p + q + 1) == b'/' {
                comment = 1;
            } else if at(p + q + 1) == b'*' {
                comment = 2;
            }
        }
        if comment == 1 && nc == b'\n' {
            comment = 0;
        } else if comment == 2 && nc == b'*' && at(p + q + 1) == b'/' {
            q += 1;
            comment = 0;
        } else if comment == 0 && !is_space(nc) {
            break;
        }
        q += 1;
    }
    if nc != 0 && (is_alnum(nc) || matches!(nc, b'(' | b'_' | b'!' | b'$')) {
        b'%'
    } else {
        b' '
    }
}

/// Left operand of the operator `sy`: scans back over what has been written to `buf` and
/// splits it off.  `Err` when the operand nests deeper than `max_depth`.
#[inline(never)]
fn split_left(buf: &mut Vec<u8>, sy: &Sym, max_depth: u32) -> Result<Option<Vec<u8>>, ()> {
    if sy.lscan < 0 {
        return Ok(None);
    }
    let scan = LISTS[sy.lscan as usize];
    let mut lsem = 0i32;
    let mut lp = buf.len() as isize - 1;
    while lp >= 0 {
        let ch = buf[lp as usize];
        if ch == b')' {
            lsem += 1;
            // A left operand nested deeper than the limit is rejected by the parser
            // anyway; stopping here keeps long `^` / `%` chains linear.  The `&&` / `||`
            // spine is exempt: the parser walks it iteratively, so its parentheses are not nesting.
            if lsem > max_depth as i32 && !sy.bool_chain() {
                return Err(());
            }
        } else if ch == b'(' {
            lsem -= 1;
            if lsem < 0 {
                break;
            }
        } else if lsem == 0 {
            if scan.is_empty() {
                if !is_space(ch) && !is_alnum(ch) && ch != b'_' && ch != b'.' {
                    break;
                }
            } else if scan.contains(&ch) {
                break;
            }
        }
        lp -= 1;
    }
    let start = (lp + 1) as usize;
    Ok(Some(buf.split_off(start)))
}

/// End of the right operand that starts at `p`: scans forward over the source with the scan set
/// `rscan` of the operator.
#[inline(never)]
fn right_end(src: &[u8], p: usize, rscan: u8) -> usize {
    let at = |i: usize| byte(src, i);
    let mut rp = p;
    let scan = LISTS[rscan as usize];
    let mut rsem = 0i32;
    let mut rq = 0i32;
    let mut comment = 0u8;
    let mut hashadch = false;
    let mut bracket = 0i32;
    while at(rp) != 0 {
        let ch = at(rp);
        if comment == 0 && ch == b'/' {
            if at(rp + 1) == b'/' {
                comment = 1;
            } else if at(rp + 1) == b'*' {
                comment = 2;
            }
        }
        if comment == 1 && ch == b'\n' {
            comment = 0;
        } else if comment == 2 && ch == b'*' && at(rp + 1) == b'/' {
            rp += 1;
            comment = 0;
        } else if comment == 0 {
            if ch == b'(' {
                hashadch = true;
                rsem += 1;
            } else if ch == b')' {
                rsem -= 1;
                if rsem < 0 {
                    break;
                }
            } else if rsem == 0 {
                if ch == b';' || ch == b',' {
                    break;
                }
                if rscan == 0 {
                    if ch == b':' {
                        break;
                    }
                    if !is_space(ch) && !is_alnum(ch) && ch != b'_' && ch != b'.' && hashadch {
                        break;
                    }
                    if is_alnum(ch) || ch == b'_' {
                        hashadch = true;
                    }
                } else if rscan == 2
                    && ((ch == b'|' && at(rp + 1) == b'|') || (ch == b'&' && at(rp + 1) == b'&'))
                {
                    break;
                } else if rscan == 3 || rscan == 4 {
                    if ch == b':' {
                        rq -= 1;
                    } else if ch == b'?' {
                        rq += 1;
                    }
                    if rq < 3 - i32::from(rscan) {
                        break;
                    }
                } else if rscan == 5 {
                    if ch == b'[' {
                        bracket += 1;
                    } else if ch == b']' {
                        bracket -= 1;
                    }
                    if bracket < 0 {
                        break;
                    }
                }
                if scan.contains(&ch) {
                    break;
                }
            }
        }
        rp += 1;
    }
    rp
}

/// Writes the call that replaces `l op r` (the closing `)` is added by the caller).
#[inline(never)]
fn emit_call(n: usize, sy: &Sym, buf: &mut Vec<u8>, l_text: Option<Vec<u8>>, mut r_text: Vec<u8>) {
    match n {
        SYM_BRACKET => {
            let l = l_text.unwrap_or_default();
            let lt = trim_start(&l);
            let rt = trim_start(&r_text);
            let is_gmem = lt.len() >= 4
                && lt[..4].eq_ignore_ascii_case(b"gmem")
                && (lt.len() == 4 || is_space(lt[4]));
            if is_gmem {
                buf.extend_from_slice(b"_gmem(");
                if r_text.is_empty() {
                    buf.push(b'0');
                } else {
                    buf.extend_from_slice(&r_text);
                }
            } else if !rt.is_empty() && rt != b"0" {
                buf.extend_from_slice(b"_mem((");
                buf.extend_from_slice(lt);
                buf.extend_from_slice(b")+(");
                buf.extend_from_slice(rt);
                buf.push(b')');
            } else {
                buf.extend_from_slice(b"_mem(");
                buf.extend_from_slice(lt);
            }
        }
        SYM_NOT => {
            buf.extend_from_slice(b"_not(");
            buf.extend_from_slice(&r_text);
        }
        SYM_QUESTION => {
            // Split the branches at the `:` that balances the `?`.
            let mut qcnt = 1i32;
            let mut par = 0i32;
            let mut i = 0usize;
            while i < r_text.len() {
                match r_text[i] {
                    b'?' => qcnt += 1,
                    b':' => qcnt -= 1,
                    b'(' => par += 1,
                    b')' => par -= 1,
                    _ => {}
                }
                if par < 0 {
                    break;
                }
                if par == 0 && qcnt == 0 && r_text[i] == b':' {
                    break;
                }
                i += 1;
            }
            let (t_part, f_part) = if i < r_text.len() {
                let f = r_text.split_off(i + 1);
                r_text.truncate(i);
                (r_text, f)
            } else {
                (r_text, Vec::new())
            };
            let t_part = trim_start(&t_part);
            let f_part = trim_start(&f_part);
            buf.extend_from_slice(b"_if(");
            buf.extend_from_slice(&l_text.unwrap_or_default());
            buf.push(b',');
            buf.extend_from_slice(if t_part.is_empty() { b"0" } else { t_part });
            buf.push(b',');
            buf.extend_from_slice(if f_part.is_empty() { b"0" } else { f_part });
        }
        _ => {
            buf.extend_from_slice(sy.func.as_bytes());
            buf.push(b'(');
            buf.extend_from_slice(&l_text.unwrap_or_default());
            buf.push(b',');
            buf.extend_from_slice(&r_text);
        }
    }
}

/// Whether a scan back over `s` ends at its start at the level it began, never below: the parentheses pair up.
fn is_balanced(s: &[u8]) -> bool {
    let mut open = 0usize;
    for &c in s.iter().rev() {
        match c {
            b')' => open += 1,
            b'(' if open == 0 => return false,
            b'(' => open -= 1,
            _ => {}
        }
    }
    open == 0
}

/// A `&&` / `||` chain at the end of the output, `_and(_or(a,b),c)`. Its left operand is always the whole chain so far;
/// scanning and moving that for every term would be quadratic, so the calls' heads are kept here until the chain ends.
struct Chain {
    /// Where the chain starts in the output, without its heads.
    start: usize,
    /// Its end: a term that follows directly extends it.
    end: usize,
    /// The functions, innermost first.
    funcs: Vec<&'static str>,
}

impl Chain {
    /// Insert the missing heads.
    fn close(self, buf: &mut Vec<u8>) {
        let tail = buf.split_off(self.start);
        for f in self.funcs.iter().rev() {
            buf.extend_from_slice(f.as_bytes());
            buf.push(b'(');
        }
        buf.extend_from_slice(&tail);
    }
}

// `rewrite` is the recursive function (the right operand of an operator is rewritten by a nested
// call), so every scan that does not recurse lives in a helper of its own: they keep the frame of
// a nesting level small, which matters for the stack budget of `Context::set_max_depth`.
fn rewrite(src: &[u8], depth: u32, max_depth: u32) -> Result<Vec<u8>, ()> {
    if depth > max_depth {
        return Err(());
    }
    let at = |i: usize| byte(src, i);
    let mut buf: Vec<u8> = Vec::with_capacity(src.len() + 64);
    let mut p = 0usize;
    let mut semicnt = 0i32;
    let mut chain: Option<Chain> = None;

    while at(p) != 0 {
        if at(p) == b'/' {
            if at(p + 1) == b'/' {
                p += 2;
                while at(p) != 0 && at(p) != b'\n' {
                    p += 1;
                }
                continue;
            } else if at(p + 1) == b'*' {
                p += 2;
                while at(p) != 0 && (at(p) != b'*' || at(p + 1) != b'/') {
                    p += 1;
                }
                if at(p) != 0 {
                    p += 2;
                }
                continue;
            }
        }

        if at(p) == b'$'
            && let Some(next) = dollar_constant(src, p, &mut buf)
        {
            p = next;
            continue;
        }

        let mut c = at(p);
        p += 1;
        if is_space(c) {
            c = b' ';
        }

        if c == b'(' {
            semicnt += 1;
        } else if c == b')' {
            semicnt = (semicnt - 1).max(0);
        } else if c == b';' && semicnt > 0 {
            c = paren_semicolon(src, p);
        } else if !is_space(c) && !is_alnum(c) {
            let found = SYMBOLS
                .iter()
                .position(|s| c == s.op[0] && (s.op[1] == 0 || at(p) == s.op[1]));
            if let Some(n) = found {
                let sy = &SYMBOLS[n];
                let extends = sy.bool_chain() && chain.as_ref().is_some_and(|c| c.end == buf.len());
                let l_text = if extends {
                    None
                } else {
                    if let Some(c) = chain.take() {
                        c.close(&mut buf);
                    }
                    split_left(&mut buf, sy, max_depth)?
                };
                if sy.op[1] != 0 {
                    p += 1;
                }
                let r_begin = p;
                let rp = right_end(src, p, sy.rscan);
                let r_text = rewrite(&src[r_begin..rp.min(src.len())], depth + 1, max_depth)?;
                p = rp;
                if sy.bool_chain() {
                    let balanced = is_balanced(&r_text);
                    let c = chain.get_or_insert_with(|| Chain {
                        start: buf.len(),
                        end: 0,
                        funcs: Vec::new(),
                    });
                    c.funcs.push(sy.func);
                    buf.extend_from_slice(&l_text.unwrap_or_default());
                    buf.push(b',');
                    buf.extend_from_slice(&r_text);
                    buf.push(b')');
                    c.end = buf.len();
                    // the next scan would not stop where this operand's did
                    if !balanced && let Some(c) = chain.take() {
                        c.close(&mut buf);
                    }
                    continue;
                }
                emit_call(n, sy, &mut buf, l_text, r_text);
                if n == SYM_BRACKET && at(p) == b']' {
                    p += 1;
                }
                c = b')';
            }
        }
        buf.push(c);
    }
    if let Some(c) = chain {
        c.close(&mut buf);
    }
    Ok(buf)
}

fn trim_start(s: &[u8]) -> &[u8] {
    let n = s.iter().take_while(|&&c| is_space(c)).count();
    &s[n..]
}

#[cfg(test)]
mod tests {
    use super::preprocess;

    fn pp(s: &str) -> String {
        String::from_utf8(preprocess(s.as_bytes(), 1000).unwrap()).unwrap()
    }

    /// In quadratic time this takes over a minute.
    #[test]
    fn long_bool_chains_are_rewritten_in_linear_time() {
        let n = 200_000;
        let start = std::time::Instant::now();
        let out = pp(&format!("a=1{};", "&&b".repeat(n)));
        assert_eq!(out.len(), "_set(a,1);".len() + n * "_and(,b)".len());
        assert!(start.elapsed().as_secs() < 10);
    }

    #[test]
    fn rewrites_like_the_c_pass() {
        assert_eq!(pp("a=b;"), "_set(a,b);");
        assert_eq!(pp("a=b?c:d;"), "_set(a,_if(b,c,d));");
        assert_eq!(pp("x=a+b>c;"), "_set(x,_above(a+b,c));");
        assert_eq!(pp("a=2^3^2"), "_set(a,pow(pow(2,3),2))");
        assert_eq!(pp("-7%3"), "-_mod(7,3)");
        assert_eq!(pp("a||b&&c"), "_and(_or(a,b),c)");
        assert_eq!(pp("a||b&&c;d&&e"), "_and(_or(a,b),c);_and(d,e)");
        assert_eq!(
            pp("x=(a&&b||c)+1?d&&e:f"),
            "_set(x,_if((_or(_and(a,b),c))+1,_and(d,e),f))"
        );
        assert_eq!(pp("a&&b==1||c"), "_or(_and(a,_equal(b,1)),c)");
        assert_eq!(pp("x[1]"), "_mem((x)+(1))");
        assert_eq!(pp("gmem[i]"), "_gmem(i)");
        assert_eq!(pp("if(a;b,c)"), "if(a%b,c)");
        assert_eq!(pp("$pi+$e"), "3.141592653589793+2.71828183");
        assert_eq!(pp("$XFF+$'A'"), "255+65");
    }
}
