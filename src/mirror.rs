//! Writes Spider code as Python or JavaScript source.
//!
//! The source has to mean exactly what the machine code does. So this refuses anything whose
//! meaning would drift between the two, and the checker compiles mirrored code with the target
//! language's own rules (rounding, `%`, how numbers print).

use crate::ast::*;
use crate::diag::{Diag, Pos};
use crate::ir::{Elem, Ty};
use std::collections::{HashMap, HashSet};

/// Source text, or a value from outside the mirror that is written in as a literal.
#[derive(Clone, Debug)]
pub enum Piece {
    Lit(String),
    /// The expression, and whether a negative number needs brackets here.
    Value(Expr, bool),
    /// A mirrored variable, by whatever name it currently goes.
    Var(String),
}

pub struct Writer<'a> {
    pub lang: Lang,
    /// Variables of the mirrored program; every other name is a value from outside.
    pub vars: &'a HashMap<String, Ty>,
    pub fns: &'a HashSet<String>,
    /// Types the checker found, by the address of the expression.
    pub kinds: &'a HashMap<usize, Ty>,
    /// Source of each function a `use` may bring in.
    pub defs: &'a HashMap<String, Vec<Piece>>,
    /// Variables set by anything other than a counting loop.
    pub also_set: HashSet<String>,
    pub out: Vec<Piece>,
    /// Lines finished so far, and the line each statement starts on.
    line: usize,
    pub lines: HashMap<usize, usize>,
    /// Each `if` and `while` condition by itself, for the step list.
    pub conds: HashMap<usize, Vec<Piece>>,
    /// Lists being looped over right now: growing one in place would change the loop.
    looping: Vec<String>,
    /// In a function, growing a list in place could change the caller's.
    in_fn: bool,
    in_braces: bool,
}

pub fn address<T>(x: &T) -> usize {
    x as *const T as usize
}

fn is_list(t: Option<Ty>) -> bool {
    matches!(t, Some(Ty::List(_)))
}
const INTS: Option<Ty> = Some(Ty::List(Elem::Int));

type Res = Result<(), Diag>;

// How tightly things bind, loosest first.
const TERNARY: u8 = 0;
const OR: u8 = 1;
const AND: u8 = 2;
const NOT: u8 = 3;
const CMP: u8 = 4;
const SUM: u8 = 5;
const PRODUCT: u8 = 6;
const UNARY: u8 = 7;
const POWER: u8 = 8;
const ATOM: u8 = 9;

fn no(pos: Pos, what: &str, lang: Lang) -> Diag {
    let l = if lang == Lang::Python { "Python" } else { "JavaScript" };
    Diag::error(pos, format!("{} cannot be mirrored into {}", what, l))
        .hint("work it out before the mirror with `let`, and use the value inside")
}

impl<'a> Writer<'a> {
    pub fn new(
        lang: Lang,
        vars: &'a HashMap<String, Ty>,
        fns: &'a HashSet<String>,
        kinds: &'a HashMap<usize, Ty>,
        defs: &'a HashMap<String, Vec<Piece>>,
        in_fn: bool,
    ) -> Self {
        Writer {
            lang,
            vars,
            fns,
            kinds,
            defs,
            also_set: HashSet::new(),
            out: vec![],
            line: 0,
            lines: HashMap::new(),
            conds: HashMap::new(),
            looping: vec![],
            in_fn,
            in_braces: false,
        }
    }
    fn kind(&self, e: &Expr) -> Option<Ty> {
        self.kinds.get(&address(e)).copied()
    }
    fn py(&self) -> bool {
        self.lang == Lang::Python
    }
    fn lit(&mut self, s: &str) {
        self.line += s.matches('\n').count();
        match self.out.last_mut() {
            Some(Piece::Lit(l)) => l.push_str(s),
            _ => self.out.push(Piece::Lit(s.into())),
        }
    }
    fn indent(&mut self, depth: usize) {
        self.lit(&(if self.py() { "    " } else { "  " }).repeat(depth));
    }
    fn var(&mut self, name: &str) {
        if self.in_fn {
            return self.lit(name);
        }
        self.out.push(Piece::Var(name.into()));
    }

    // ---- statements ----

    pub fn block(&mut self, stmts: &[Stmt], depth: usize) -> Res {
        for s in stmts {
            self.stmt(s, depth)?;
        }
        Ok(())
    }

    /// `{`-style or `:`-style nested block, after its header has been written.
    fn nested(&mut self, stmts: &[Stmt], depth: usize) -> Res {
        self.lit(if self.py() { ":\n" } else { " {\n" });
        if stmts.is_empty() && self.py() {
            self.indent(depth + 1);
            self.lit("pass\n");
        }
        self.block(stmts, depth + 1)
    }

    fn assign(&mut self, name: &str, e: &Expr, declare: bool) -> Res {
        // xs = append(xs, v)
        if let ExprKind::Call(f, args) = &e.kind {
            if let ("append", [Expr { kind: ExprKind::Name(xs), .. }, v]) = (f.as_str(), args.as_slice()) {
                if xs == name && !self.in_fn && !self.looping.iter().any(|l| l == xs || l == "*") {
                    self.var(name);
                    self.lit(if self.py() { ".append(" } else { ".push(" });
                    self.expr(v, TERNARY)?;
                    self.lit(if self.py() { ")\n" } else { ");\n" });
                    return Ok(());
                }
            }
        }
        if declare && !self.py() {
            // `var`, because its scope is the whole program, like a variable in Spider or Python.
            self.lit("var ");
        }
        self.var(name);
        self.lit(" = ");
        // Spider lists are values. Sharing one between two names would make them change together.
        let borrowed = match &e.kind {
            // A value from outside is written in as a new list.
            ExprKind::Name(n) => self.vars.contains_key(n),
            ExprKind::If(..) => true,
            ExprKind::Call(f, _) => self.fns.contains(f),
            _ => false,
        };
        let shared = borrowed && is_list(self.kind(e));
        if shared {
            self.lit(if self.py() { "list(" } else { "[...(" });
        }
        self.expr(e, TERNARY)?;
        if shared {
            self.lit(if self.py() { ")" } else { ")]" });
        }
        self.lit(if self.py() { "\n" } else { ";\n" });
        Ok(())
    }

    fn stmt(&mut self, s: &Stmt, depth: usize) -> Res {
        let py = self.py();
        let end = if py { "\n" } else { ";\n" };
        self.lines.insert(address(s), self.line);
        if !matches!(s.kind, StmtKind::Use(_)) {
            self.indent(depth);
        }
        match &s.kind {
            StmtKind::Let(n, e) => self.assign(n, e, true)?,
            StmtKind::Set(n, None, e) => self.assign(n, e, false)?,
            StmtKind::Set(n, Some(op), e) => {
                if is_list(self.vars.get(n).copied()) {
                    return Err(no(s.pos, "adding to a list with `+=`", self.lang).hint("write `xs = append(xs, item)`"));
                }
                self.var(n);
                self.lit(match op {
                    BinOp::Add => " += ",
                    BinOp::Sub => " -= ",
                    _ => " *= ",
                });
                self.expr(e, TERNARY)?;
                self.lit(end);
            }
            StmtKind::If(c, a, b) => {
                self.lit(if py { "if " } else { "if (" });
                self.if_tail(c, a, b, depth)?;
            }
            StmtKind::While(c, body) => {
                self.lit(if py { "while " } else { "while (" });
                self.cond(c)?;
                self.lit(if py { "" } else { ")" });
                self.nested(body, depth)?;
                self.close(depth);
            }
            StmtKind::ForRange { var, lo, hi, inclusive, body } => {
                let zero = matches!(lo.kind, ExprKind::Int(0));
                if py {
                    self.lit("for ");
                    self.var(var);
                    self.lit(" in range(");
                    if !zero {
                        self.expr(lo, TERNARY)?;
                        self.lit(", ");
                    }
                    let known = match &hi.kind {
                        ExprKind::Int(_) => true,
                        ExprKind::Name(n) => !self.vars.contains_key(n),
                        _ => false,
                    };
                    if *inclusive && known {
                        // range(1, 8) rather than range(1, 7 + 1).
                        let one = Expr { kind: ExprKind::Int(1), pos: hi.pos };
                        let next = ExprKind::Bin(BinOp::Add, Box::new(hi.clone()), Box::new(one));
                        self.out.push(Piece::Value(Expr { kind: next, pos: hi.pos }, false));
                        self.lit(")");
                    } else {
                        self.expr(hi, if *inclusive { SUM } else { TERNARY })?;
                        self.lit(if *inclusive { " + 1)" } else { ")" });
                    }
                } else {
                    if self.also_set.contains(var) {
                        return Err(Diag::error(s.pos, format!("`{}` counts this loop but is also set elsewhere, and JavaScript leaves a counter one past the end", var))
                            .hint("give the loop a counter of its own"));
                    }
                    if assigns(body, &|n| n == var || mentions(hi, n)) {
                        return Err(Diag::error(s.pos, "this loop changes its own counter or end, which JavaScript would notice and Spider does not")
                            .hint("copy the end into another variable first, or use `while`"));
                    }
                    self.lit("for (var ");
                    self.var(var);
                    self.lit(" = ");
                    self.expr(lo, TERNARY)?;
                    self.lit("; ");
                    self.var(var);
                    self.lit(if *inclusive { " <= " } else { " < " });
                    self.expr(hi, SUM)?;
                    self.lit("; ");
                    self.var(var);
                    self.lit("++)");
                }
                self.nested(body, depth)?;
                self.close(depth);
            }
            StmtKind::ForIn { var, list, body } => {
                self.lit(if py { "for " } else { "for (var " });
                self.var(var);
                self.lit(if py { " in " } else { " of " });
                self.expr(list, TERNARY)?;
                self.lit(if py { "" } else { ")" });
                // Anything but a plain new list might be a variable's own list.
                self.looping.push(match &list.kind {
                    ExprKind::Name(n) => n.clone(),
                    ExprKind::Call(f, _) if self.fns.contains(f) => "*".into(),
                    ExprKind::If(..) => "*".into(),
                    _ => String::new(),
                });
                self.nested(body, depth)?;
                self.looping.pop();
                self.close(depth);
            }
            StmtKind::Print(args) => {
                self.lit(if py { "print(" } else { "console.log(" });
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        self.lit(", ");
                    }
                    self.expr(a, TERNARY)?;
                }
                self.lit(")");
                self.lit(end);
            }
            StmtKind::Return(e) => {
                self.lit("return ");
                self.expr(e, TERNARY)?;
                self.lit(end);
            }
            StmtKind::Break => {
                self.lit("break");
                self.lit(end);
            }
            StmtKind::Continue => {
                self.lit("continue");
                self.lit(end);
            }
            StmtKind::Use(f) => {
                if depth > 0 {
                    return Err(Diag::error(s.pos, "`use` goes at the top level of a mirror, not inside a block"));
                }
                for p in self.defs.get(f).cloned().unwrap_or_default() {
                    match p {
                        Piece::Lit(l) => self.lit(&l),
                        p => self.out.push(p),
                    }
                }
            }
            _ => {
                return Err(Diag::error(s.pos, "this statement cannot go inside a mirror")
                    .hint("a mirror holds ordinary code: assignments, if, while, for, print and use"))
            }
        }
        Ok(())
    }

    /// A condition, also kept on its own for the step list.
    fn cond(&mut self, c: &Expr) -> Res {
        let before = std::mem::take(&mut self.out);
        self.expr(c, TERNARY)?;
        let own = std::mem::replace(&mut self.out, before);
        self.conds.insert(address(c), own.clone());
        self.out.extend(own);
        Ok(())
    }

    fn close(&mut self, depth: usize) {
        if !self.py() {
            self.indent(depth);
            self.lit("}\n");
        }
    }

    fn if_tail(&mut self, c: &Expr, a: &[Stmt], b: &[Stmt], depth: usize) -> Res {
        let py = self.py();
        self.cond(c)?;
        self.lit(if py { "" } else { ")" });
        self.nested(a, depth)?;
        if b.is_empty() {
            self.close(depth);
            return Ok(());
        }
        self.indent(depth);
        self.lit(if py { "" } else { "} " });
        if let [inner @ Stmt { kind: StmtKind::If(c, a, b), .. }] = b {
            self.lines.insert(address(inner), self.line);
            self.lit(if py { "elif " } else { "else if (" });
            return self.if_tail(c, a, b, depth);
        }
        self.lit("else");
        self.nested(b, depth)?;
        self.close(depth);
        Ok(())
    }

    /// `def f(...)` / `function f(...)`.
    pub fn function(&mut self, f: &FnDecl) -> Res {
        self.lit(if self.py() { "def " } else { "function " });
        self.lit(&f.name);
        self.lit("(");
        for (i, p) in f.params.iter().enumerate() {
            if i > 0 {
                self.lit(", ");
            }
            self.var(&p.name);
        }
        self.lit(")");
        self.nested(&f.body, 0)?;
        self.close(0);
        self.lit("\n");
        Ok(())
    }

    // ---- expressions ----

    fn wrapped(&mut self, own: u8, want: u8, f: impl FnOnce(&mut Self) -> Res) -> Res {
        if own < want {
            self.lit("(");
        }
        f(self)?;
        if own < want {
            self.lit(")");
        }
        Ok(())
    }

    /// `want` is how tightly the surroundings bind; anything looser gets brackets.
    fn expr(&mut self, e: &Expr, want: u8) -> Res {
        let py = self.py();
        let pos = e.pos;
        match &e.kind {
            ExprKind::Int(_) | ExprKind::Real(_) | ExprKind::Bool(_) => self.out.push(Piece::Value(e.clone(), want > SUM)),
            ExprKind::Name(n) if self.vars.contains_key(n) => self.var(n),
            ExprKind::Name(_) | ExprKind::Field(..)
                if py && self.in_braces && matches!(self.kind(e), Some(Ty::Text | Ty::List(Elem::Text))) =>
            {
                return Err(no(pos, "outside text in {braces}", self.lang).hint("copy it into a variable inside the mirror first"));
            }
            ExprKind::Name(_) | ExprKind::Field(..) => self.out.push(Piece::Value(e.clone(), want > SUM)),
            ExprKind::Text(parts) => {
                let plain = parts.iter().all(|p| matches!(p, TextPart::Lit(_)));
                if plain {
                    self.out.push(Piece::Value(e.clone(), false));
                    return Ok(());
                }
                self.lit(if py { "f\"" } else { "`" });
                for p in parts {
                    match p {
                        TextPart::Lit(s) => {
                            let quoted = crate::output::json_str(s);
                            let mut s = quoted[1..quoted.len() - 1].to_string();
                            if py {
                                s = s.replace('{', "{{").replace('}', "}}");
                            } else {
                                s = s.replace("\\\"", "\"").replace('`', "\\`").replace("${", "\\${");
                            }
                            self.lit(&s);
                        }
                        TextPart::Expr(e, fmt) => {
                            // Older Pythons cannot nest quotes or backslashes inside an f-string.
                            if py && has_text(e) {
                                return Err(no(e.pos, "text inside {braces}", self.lang).hint("put it in a variable first"));
                            }
                            self.lit(if py { "{" } else { "${" });
                            let outer = std::mem::replace(&mut self.in_braces, true);
                            self.expr(e, OR)?;
                            self.in_braces = outer;
                            if let Some(f) = fmt {
                                if !py {
                                    return Err(no(e.pos, "a number format", self.lang));
                                }
                                let int = self.kind(e) == Some(Ty::Int);
                                let f = f.trim();
                                let suffix = if f.contains('.') && !f.ends_with('f') { "f" } else { "" };
                                if !int && !f.contains('.') {
                                    return Err(no(e.pos, "this number format", self.lang).hint("give the decimals, like :.2"));
                                }
                                // Python wants the width before the comma.
                                let f = match f.strip_prefix(',') {
                                    Some(rest) if rest.starts_with('0') => {
                                        return Err(no(e.pos, "padding together with commas", self.lang))
                                    }
                                    _ => f,
                                };
                                self.lit(&format!(":{}{}", f, suffix));
                            }
                            self.lit("}");
                        }
                    }
                }
                self.lit(if py { "\"" } else { "`" });
            }
            ExprKind::Neg(a) => self.wrapped(UNARY, want, |w| {
                w.lit("-");
                // JavaScript refuses `-a ** b`.
                w.expr(a, if py { POWER } else { ATOM })
            })?,
            ExprKind::Not(a) => {
                let own = if py { NOT } else { UNARY };
                // `x not in xs` reads better than `not x in xs`.
                if let (true, ExprKind::Bin(BinOp::In, x, xs)) = (py, &a.kind) {
                    return self.wrapped(CMP, want, |w| {
                        w.expr(x, SUM)?;
                        w.lit(" not in ");
                        w.expr(xs, SUM)
                    });
                }
                self.wrapped(own, want, |w| {
                    w.lit(if py { "not " } else { "!" });
                    w.expr(a, own)
                })?
            }
            ExprKind::If(c, a, b) => self.wrapped(TERNARY, want, |w| {
                let (first, second) = if py { (a, c) } else { (c, a) };
                w.expr(first, OR)?;
                w.lit(if py { " if " } else { " ? " });
                w.expr(second, OR)?;
                w.lit(if py { " else " } else { " : " });
                w.expr(b, TERNARY)
            })?,
            ExprKind::Bin(op, a, b) => self.binary(*op, a, b, pos, want)?,
            ExprKind::Index(a, i) => {
                self.expr(a, ATOM)?;
                self.lit("[");
                self.expr(i, TERNARY)?;
                self.lit("]");
            }
            ExprKind::List(items) => {
                if let [Expr { kind: ExprKind::Name(n), .. }] = items.as_slice() {
                    if crate::parser::type_name(n).is_some() {
                        self.lit("[]");
                        return Ok(());
                    }
                }
                self.lit("[");
                for (i, x) in items.iter().enumerate() {
                    if i > 0 {
                        self.lit(", ");
                    }
                    self.expr(x, TERNARY)?;
                }
                self.lit("]");
            }
            ExprKind::Call(f, args) => self.call(f, args, pos, want)?,
            ExprKind::Weight(_) | ExprKind::Dense(_) => return Err(no(pos, "a learnable value", self.lang)),
        }
        Ok(())
    }

    fn binary(&mut self, op: BinOp, a: &Expr, b: &Expr, pos: Pos, want: u8) -> Res {
        let py = self.py();
        let (ka, kb) = (self.kind(a), self.kind(b));
        let real = ka == Some(Ty::Real) || kb == Some(Ty::Real);
        let lists = is_list(ka) || is_list(kb);
        if real && matches!(op, BinOp::FloorDiv | BinOp::Mod | BinOp::Pow) {
            return Err(no(pos, "`//`, `%` or `**` on reals", self.lang));
        }
        if !py && lists && op != BinOp::In {
            if op == BinOp::Add {
                self.lit("[...");
                self.expr(a, ATOM)?;
                self.lit(", ...");
                self.expr(b, ATOM)?;
                self.lit("]");
                return Ok(());
            }
            return Err(no(pos, "comparing lists", self.lang));
        }
        if !py && op == BinOp::In {
            self.expr(b, ATOM)?;
            self.lit(".includes(");
            self.expr(a, TERNARY)?;
            self.lit(")");
            return Ok(());
        }
        if !py && op == BinOp::FloorDiv {
            self.lit("Math.floor(");
            self.expr(a, PRODUCT)?;
            self.lit(" / ");
            self.expr(b, UNARY)?;
            self.lit(")");
            return Ok(());
        }
        let (own, sign) = match op {
            BinOp::Add => (SUM, "+"),
            BinOp::Sub => (SUM, "-"),
            BinOp::Mul => (PRODUCT, "*"),
            BinOp::Div => (PRODUCT, "/"),
            BinOp::FloorDiv => (PRODUCT, "//"),
            BinOp::Mod => (PRODUCT, "%"),
            BinOp::Pow => (POWER, "**"),
            BinOp::Eq => (CMP, if py { "==" } else { "===" }),
            BinOp::Ne => (CMP, if py { "!=" } else { "!==" }),
            BinOp::Lt => (CMP, "<"),
            BinOp::Le => (CMP, "<="),
            BinOp::Gt => (CMP, ">"),
            BinOp::Ge => (CMP, ">="),
            BinOp::In => (CMP, "in"),
            BinOp::And => (AND, if py { "and" } else { "&&" }),
            BinOp::Or => (OR, if py { "or" } else { "||" }),
        };
        // Which side may hold an operator of the same strength without brackets.
        let (left, right) = match op {
            BinOp::Pow => (ATOM, if py { UNARY } else { ATOM }),
            _ if own == CMP => (SUM, SUM),
            _ => (own, own + 1),
        };
        self.wrapped(own, want, |w| {
            w.expr(a, left)?;
            w.lit(&format!(" {} ", sign));
            w.expr(b, right)
        })
    }

    fn call(&mut self, f: &str, args: &[Expr], pos: Pos, want: u8) -> Res {
        let py = self.py();
        if self.fns.contains(f) {
            return self.plain_call(f, args);
        }
        let kinds: Vec<Option<Ty>> = args.iter().map(|a| self.kind(a)).collect();
        let list = is_list(kinds.first().copied().flatten());
        let first_int = kinds.first() == Some(&Some(Ty::Int));
        let mixed = kinds.contains(&Some(Ty::Int)) && kinds.contains(&Some(Ty::Real));
        // Written as `x.method(args)`: Python name, JavaScript name.
        let method = match f {
            "upper" => Some(("upper", "toUpperCase")),
            "lower" => Some(("lower", "toLowerCase")),
            "starts_with" => Some(("startswith", "startsWith")),
            "ends_with" => Some(("endswith", "endsWith")),
            "find" => Some(("find", "indexOf")),
            // In JavaScript `$` is special in the replacement, so it has to be plain to see.
            "replace" if py || matches!(&args[2].kind, ExprKind::Text(t) if matches!(t.as_slice(), [] | [TextPart::Lit(_)]) && !format!("{:?}", t).contains('$')) => Some(("replace", "replaceAll")),
            "split" if matches!(&args[1].kind, ExprKind::Text(t) if !t.is_empty()) => Some(("split", "split")),
            "count" if py => Some(("count", "")),
            _ => None,
        };
        if let Some((p, j)) = method {
            self.expr(&args[0], ATOM)?;
            self.lit(".");
            return self.plain_call(if py { p } else { j }, &args[1..]);
        }
        match f {
            "len" if py => self.plain_call("len", args),
            "len" => {
                self.expr(&args[0], ATOM)?;
                self.lit(".length");
                Ok(())
            }
            "replace" => Err(Diag::error(pos, "in mirrored JavaScript the new text for `replace` has to be written out here, without a `$`")
                .hint("JavaScript gives `$` a meaning of its own there")),
            "abs" => self.plain_call(if py { "abs" } else { "Math.abs" }, args),
            "min" | "max" if args.len() > 1 => {
                if mixed && py {
                    return Err(no(pos, "min or max of an int and a real", self.lang).hint("make both the same type"));
                }
                self.plain_call(&format!("{}{}", if py { "" } else { "Math." }, f), args)
            }
            "min" | "max" | "sum" if py && kinds[0] == INTS => self.plain_call(f, args),
            "min" | "max" if kinds[0] == INTS => {
                self.lit(&format!("Math.{}(...", f));
                self.expr(&args[0], ATOM)?;
                self.lit(")");
                Ok(())
            }
            "sum" if kinds[0] == INTS => {
                self.expr(&args[0], ATOM)?;
                self.lit(".reduce((a, b) => a + b, 0)");
                Ok(())
            }
            "sort" if py && matches!(kinds[0], Some(Ty::List(Elem::Int | Elem::Text))) => self.plain_call("sorted", args),
            "sort" if kinds[0] == INTS => {
                self.lit("[...");
                self.expr(&args[0], ATOM)?;
                self.lit("].sort((a, b) => a - b)");
                Ok(())
            }
            "reverse" if py => {
                self.expr(&args[0], ATOM)?;
                self.lit("[::-1]");
                Ok(())
            }
            "reverse" if list => {
                self.lit("[...");
                self.expr(&args[0], ATOM)?;
                self.lit("].reverse()");
                Ok(())
            }
            "append" if py => self.wrapped(SUM, want, |w| {
                w.expr(&args[0], SUM)?;
                w.lit(" + [");
                w.expr(&args[1], TERNARY)?;
                w.lit("]");
                Ok(())
            }),
            "append" => {
                self.lit("[...");
                self.expr(&args[0], ATOM)?;
                self.lit(", ");
                self.expr(&args[1], TERNARY)?;
                self.lit("]");
                Ok(())
            }
            "join" if kinds[0] != INTS && kinds[0] != Some(Ty::List(Elem::Text)) => Err(no(pos, "`join` on this kind of list", self.lang)),
            "join" => {
                if kinds[0] == INTS && !py {
                    self.expr(&args[0], ATOM)?;
                    self.lit(".join(");
                    self.expr(&args[1], TERNARY)?;
                } else if py {
                    self.expr(&args[1], ATOM)?;
                    self.lit(if kinds[0] == INTS { ".join(map(str, " } else { ".join(" });
                    self.expr(&args[0], TERNARY)?;
                    self.lit(if kinds[0] == INTS { ")" } else { "" });
                } else {
                    self.expr(&args[0], ATOM)?;
                    self.lit(".join(");
                    self.expr(&args[1], TERNARY)?;
                }
                self.lit(")");
                Ok(())
            }
            "contains" => {
                self.binary(BinOp::In, &args[1], &args[0], pos, want)
            }
            "repeat" if py => self.wrapped(PRODUCT, want, |w| {
                w.expr(&args[0], PRODUCT)?;
                w.lit(" * ");
                w.expr(&args[1], UNARY)
            }),
            "slice" => {
                self.expr(&args[0], ATOM)?;
                self.lit(if py { "[" } else { ".slice(" });
                self.expr(&args[1], TERNARY)?;
                self.lit(if py { ":" } else { ", " });
                self.expr(&args[2], TERNARY)?;
                self.lit(if py { "]" } else { ")" });
                Ok(())
            }
            "range" if py => {
                self.lit("list(range(");
                self.expr(&args[0], TERNARY)?;
                self.lit(", ");
                self.expr(&args[1], TERNARY)?;
                self.lit("))");
                Ok(())
            }
            "text" if py && !(self.in_braces && list) => self.plain_call("str", args),
            "text" if !list => self.plain_call("String", args),
            "int" if first_int => self.expr(&args[0], want),
            "int" if kinds[0] == Some(Ty::Real) || (py && kinds[0] == Some(Ty::Text)) => self.plain_call(if py { "int" } else { "Math.trunc" }, args),
            "real" if py && kinds[0] != Some(Ty::Bool) => self.plain_call("float", args),
            // round(5, 1) is still an int in Python.
            "round" if py && (args.len() == 1 || kinds[0] == Some(Ty::Real)) => self.plain_call("round", args),
            "round" | "floor" | "ceil" if args.len() == 1 && !py => self.plain_call(&format!("Math.{}", f), args),
            _ => Err(no(pos, &format!("`{}` here", f), self.lang)),
        }
    }

    fn plain_call(&mut self, name: &str, args: &[Expr]) -> Res {
        self.lit(name);
        self.lit("(");
        for (i, a) in args.iter().enumerate() {
            if i > 0 {
                self.lit(", ");
            }
            self.expr(a, TERNARY)?;
        }
        self.lit(")");
        Ok(())
    }
}

fn has_text(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Text(_) => true,
        ExprKind::Bin(_, a, b) | ExprKind::Index(a, b) => has_text(a) || has_text(b),
        ExprKind::Neg(a) | ExprKind::Not(a) | ExprKind::Field(a, _) => has_text(a),
        ExprKind::If(a, b, c) => has_text(a) || has_text(b) || has_text(c),
        ExprKind::Call(_, v) | ExprKind::List(v) | ExprKind::Dense(v) => v.iter().any(has_text),
        _ => false,
    }
}

pub fn mentions(e: &Expr, name: &str) -> bool {
    match &e.kind {
        ExprKind::Name(n) => n == name,
        ExprKind::Bin(_, a, b) | ExprKind::Index(a, b) => mentions(a, name) || mentions(b, name),
        ExprKind::Neg(a) | ExprKind::Not(a) | ExprKind::Field(a, _) => mentions(a, name),
        ExprKind::If(a, b, c) => mentions(a, name) || mentions(b, name) || mentions(c, name),
        ExprKind::Call(_, v) | ExprKind::List(v) | ExprKind::Dense(v) => v.iter().any(|x| mentions(x, name)),
        ExprKind::Text(parts) => parts.iter().any(|p| matches!(p, TextPart::Expr(e, _) if mentions(e, name))),
        _ => false,
    }
}

/// Names set by anything other than a counting loop.
pub fn set_outside_counting(stmts: &[Stmt], out: &mut HashSet<String>) {
    for s in stmts {
        match &s.kind {
            StmtKind::Let(n, _) | StmtKind::Set(n, ..) => drop(out.insert(n.clone())),
            StmtKind::If(_, a, b) => {
                set_outside_counting(a, out);
                set_outside_counting(b, out);
            }
            StmtKind::While(_, b) | StmtKind::ForRange { body: b, .. } => set_outside_counting(b, out),
            StmtKind::ForIn { var, body, .. } => {
                out.insert(var.clone());
                set_outside_counting(body, out);
            }
            _ => {}
        }
    }
}

/// Every name the statements assign to, loop counters included.
pub fn assigned(stmts: &[Stmt], out: &mut Vec<String>) {
    for s in stmts {
        match &s.kind {
            StmtKind::Let(n, _) | StmtKind::Set(n, ..) => out.push(n.clone()),
            StmtKind::If(_, a, b) => {
                assigned(a, out);
                assigned(b, out);
            }
            StmtKind::While(_, b) => assigned(b, out),
            StmtKind::ForRange { var, body, .. } | StmtKind::ForIn { var, body, .. } => {
                out.push(var.clone());
                assigned(body, out);
            }
            _ => {}
        }
    }
}

fn assigns(stmts: &[Stmt], hit: &dyn Fn(&str) -> bool) -> bool {
    let mut v = vec![];
    assigned(stmts, &mut v);
    v.iter().any(|n| hit(n))
}

/// Words that already mean something in Python or JavaScript, or that mirrored code relies on.
const TAKEN: &[&str] = &[
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del", "elif",
    "else", "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal", "not", "or",
    "pass", "raise", "return", "try", "while", "with", "yield", "match", "case", "abs", "min", "max", "sum", "len", "str",
    "int", "float", "round", "range", "list", "map", "print", "sorted", "arguments", "catch", "const", "debugger", "default",
    "delete", "do", "enum", "eval", "export", "extends", "false", "function", "implements", "instanceof", "interface", "let",
    "new", "null", "package", "private", "protected", "public", "static", "super", "switch", "this", "throw", "true",
    "typeof", "var", "void", "undefined", "NaN", "Infinity", "Math", "String", "console", "global", "process", "require",
    "module", "exports",
];

/// Whether a variable or function can go by this name in either language.
pub fn usable_name(s: &str) -> bool {
    let mut cs = s.chars();
    let start = cs.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
    start && cs.all(|c| c.is_ascii_alphanumeric() || c == '_') && !TAKEN.contains(&s)
}

/// Functions a body calls, by name.
pub fn calls(stmts: &[Stmt], out: &mut Vec<String>) {
    fn ex(e: &Expr, out: &mut Vec<String>) {
        match &e.kind {
            ExprKind::Call(f, v) => {
                out.push(f.clone());
                v.iter().for_each(|x| ex(x, out));
            }
            ExprKind::Bin(_, a, b) | ExprKind::Index(a, b) => {
                ex(a, out);
                ex(b, out);
            }
            ExprKind::Neg(a) | ExprKind::Not(a) | ExprKind::Field(a, _) => ex(a, out),
            ExprKind::If(a, b, c) => [a, b, c].into_iter().for_each(|x| ex(x, out)),
            ExprKind::List(v) | ExprKind::Dense(v) => v.iter().for_each(|x| ex(x, out)),
            ExprKind::Text(p) => p.iter().for_each(|p| {
                if let TextPart::Expr(e, _) = p {
                    ex(e, out)
                }
            }),
            _ => {}
        }
    }
    for s in stmts {
        match &s.kind {
            StmtKind::Let(_, e) | StmtKind::Set(_, _, e) | StmtKind::Return(e) => ex(e, out),
            StmtKind::Print(v) => v.iter().for_each(|x| ex(x, out)),
            StmtKind::If(c, a, b) => {
                ex(c, out);
                calls(a, out);
                calls(b, out);
            }
            StmtKind::While(c, b) => {
                ex(c, out);
                calls(b, out);
            }
            StmtKind::ForRange { lo, hi, body, .. } => {
                ex(lo, out);
                ex(hi, out);
                calls(body, out);
            }
            StmtKind::ForIn { list, body, .. } => {
                ex(list, out);
                calls(body, out);
            }
            _ => {}
        }
    }
}
