//! Tokens to syntax tree. Line breaks never matter: every statement starts with a
//! word or `->`, so an expression ends where the next statement begins.

use crate::ast::*;
use crate::diag::{Diag, Pos};
use crate::lexer::{Part, Tok, Token};

type Res<T> = Result<T, Diag>;

const RESERVED: &[&str] = &[
    "if", "then", "else", "elif", "and", "or", "not", "true", "false", "in", "for", "while", "let", "return", "break",
    "continue", "fn", "node", "neuron", "layer", "bank", "const", "when", "net",
];

const TOP_WORDS: &[&str] = &["net", "seed", "learn", "mix", "share", "const", "bank", "neuron", "layer", "fn", "tool", "node"];

struct Parser {
    toks: Vec<Token>,
    i: usize,
    depth: u32,
}

pub fn parse(toks: Vec<Token>) -> Result<Program, Vec<Diag>> {
    let mut p = Parser { toks, i: 0, depth: 0 };
    let mut prog = Program { name: "unnamed".into(), ..Default::default() };
    let mut errors = Vec::new();
    while *p.peek() != Tok::Eof {
        let before = p.i;
        if let Err(d) = p.top(&mut prog) {
            errors.push(d);
            p.depth = 0;
            // Carry on at the next declaration so one run reports as much as it can.
            p.i = p.i.max(before + 1).min(p.toks.len() - 1);
            while !p.at_declaration() {
                p.i += 1;
            }
        }
    }
    if errors.is_empty() {
        Ok(prog)
    } else {
        Err(errors)
    }
}

fn describe(t: &Tok) -> String {
    match t {
        Tok::Ident(s) => format!("`{}`", s),
        Tok::Int(n) => format!("`{}`", n),
        Tok::Real(n) => format!("`{}`", n),
        Tok::Str(_) => "text".into(),
        Tok::Sym(s) => format!("`{}`", s),
        Tok::Eof => "the end of the file".into(),
    }
}

impl Parser {
    fn peek(&self) -> &Tok {
        &self.toks[self.i].tok
    }
    fn peek_at(&self, k: usize) -> &Tok {
        &self.toks[(self.i + k).min(self.toks.len() - 1)].tok
    }
    fn pos(&self) -> Pos {
        self.toks[self.i].pos
    }
    fn next(&mut self) -> Tok {
        let t = self.toks[self.i].tok.clone();
        if self.i + 1 < self.toks.len() {
            self.i += 1;
        }
        t
    }
    fn is(&self, s: &str) -> bool {
        matches!(self.peek(), Tok::Sym(x) if *x == s)
    }
    fn is_word(&self, s: &str) -> bool {
        matches!(self.peek(), Tok::Ident(x) if x == s)
    }
    fn eat(&mut self, s: &str) -> bool {
        let hit = self.is(s);
        if hit {
            self.next();
        }
        hit
    }
    fn eat_word(&mut self, s: &str) -> bool {
        let hit = self.is_word(s);
        if hit {
            self.next();
        }
        hit
    }
    fn unexpected(&self, wanted: &str) -> Diag {
        Diag::error(self.pos(), format!("expected {}, found {}", wanted, describe(self.peek())))
    }
    fn expect(&mut self, s: &str) -> Res<()> {
        if self.eat(s) {
            Ok(())
        } else {
            Err(self.unexpected(&format!("`{}`", s)))
        }
    }
    fn name(&mut self, what: &str) -> Res<String> {
        match self.peek() {
            Tok::Ident(s) if RESERVED.contains(&s.as_str()) => {
                Err(Diag::error(self.pos(), format!("`{}` is a keyword and cannot be {}", s, what)))
            }
            Tok::Ident(_) => match self.next() {
                Tok::Ident(s) => Ok(s),
                _ => unreachable!(),
            },
            _ => Err(self.unexpected(what)),
        }
    }

    fn at_declaration(&self) -> bool {
        match self.peek() {
            Tok::Eof => true,
            Tok::Ident(w) if TOP_WORDS.contains(&w.as_str()) => {
                matches!(self.peek_at(1), Tok::Ident(_) | Tok::Int(_)) && self.toks[self.i].pos.col == 1
            }
            _ => false,
        }
    }

    fn top(&mut self, prog: &mut Program) -> Res<()> {
        let pos = self.pos();
        let word = match self.peek() {
            Tok::Ident(w) => w.clone(),
            _ => return Err(self.unexpected("a declaration").hint(format!("declarations start with: {}", TOP_WORDS.join(", ")))),
        };
        // `a -> b` works for any node name, even one that looks like a keyword.
        if matches!(self.peek_at(1), Tok::Sym("->")) {
            self.next();
            self.next();
            let links = self.links()?;
            prog.links.push((word, pos, links));
            return Ok(());
        }
        match word.as_str() {
            "net" => {
                self.next();
                prog.name = self.name("a net name")?;
            }
            "seed" => {
                self.next();
                match self.next() {
                    Tok::Int(n) => prog.seed = Some(n as u64),
                    _ => return Err(Diag::error(pos, "`seed` takes a whole number, like `seed 42`")),
                }
            }
            "learn" => {
                self.next();
                prog.learn = Some(self.learn(pos)?);
            }
            "share" => {
                self.next();
                prog.share = Some(match self.next() {
                    Tok::Int(n) if n > 0 => n as f64,
                    Tok::Real(x) if x > 0.0 => x,
                    _ => return Err(Diag::error(pos, "a share must be a number above 0").hint("share 3")),
                });
            }
            "mix" => {
                self.next();
                prog.mix = Some(self.mix(pos)?);
            }
            "const" => {
                self.next();
                let name = self.name("a constant name")?;
                self.expect("=")?;
                let e = self.expr()?;
                prog.consts.push((name, e));
            }
            "bank" => {
                self.next();
                let b = self.bank(pos)?;
                prog.banks.push(b);
            }
            "neuron" | "layer" => {
                self.next();
                let name = self.name("a neuron name")?;
                let width = if word == "layer" {
                    self.expect("[")?;
                    let w = match self.next() {
                        Tok::Int(n) if (1..=4096).contains(&n) => n as usize,
                        _ => return Err(Diag::error(pos, "a layer needs a width from 1 to 4096, like `layer h[8] = ...`")),
                    };
                    self.expect("]")?;
                    Some(w)
                } else {
                    None
                };
                self.expect("=")?;
                let expr = self.expr()?;
                prog.neurons.push(NeuronDecl { name, width, expr, pos });
            }
            "fn" => {
                self.next();
                let name = self.name("a function name")?;
                let params = self.params()?;
                if !self.eat("->") {
                    return Err(self.unexpected("`->` and the return type").hint("fn double(x: int) -> int { return x * 2 }"));
                }
                let ret = self.type_expr()?;
                let body = self.block()?;
                prog.fns.push(FnDecl { name, params, ret, body, pos });
            }
            "tool" => {
                self.next();
                let name = self.name("a tool name")?;
                let params = self.params()?;
                let about = match self.peek() {
                    Tok::Str(_) => Some(self.plain_text()?),
                    _ => None,
                };
                prog.tools.push(ToolDecl { name, params, about, pos });
            }
            "node" => {
                self.next();
                let name = self.name("a node name")?;
                let body = self.block()?;
                prog.nodes.push(NodeDecl { name, body, pos });
            }
            _ => {
                return Err(Diag::error(pos, format!("`{}` does not start a declaration", word))
                    .hint(format!("declarations start with: {}; links look like `a -> b`", TOP_WORDS.join(", "))))
            }
        }
        Ok(())
    }

    fn learn(&mut self, pos: Pos) -> Res<Learn> {
        let pulses = match self.next() {
            Tok::Int(n) if (0..=1_000_000_000).contains(&n) => n as u64,
            _ => return Err(Diag::error(pos, "`learn` takes how many practice pulses to run, like `learn 50000`")),
        };
        let mut l = Learn { pulses, rate: 0.03, entropy: 0.2, reject: -1.0 };
        if self.eat("{") {
            while !self.eat("}") {
                let kpos = self.pos();
                let key = self.name("a learn setting")?;
                self.expect(":")?;
                let neg = self.eat("-");
                let v = match self.next() {
                    Tok::Int(n) => n as f64,
                    Tok::Real(x) => x,
                    _ => return Err(Diag::error(kpos, format!("`{}` needs a number", key))),
                };
                let v = if neg { -v } else { v };
                match key.as_str() {
                    "rate" if v > 0.0 => l.rate = v,
                    "entropy" if v >= 0.0 => l.entropy = v,
                    "reject" => l.reject = v,
                    "rate" | "entropy" => return Err(Diag::error(kpos, format!("`{}` cannot be {}", key, v))),
                    _ => {
                        return Err(Diag::error(kpos, format!("unknown learn setting `{}`", key))
                            .hint("settings are rate, entropy and reject"))
                    }
                }
                self.eat(",");
            }
        }
        Ok(l)
    }

    fn mix(&mut self, pos: Pos) -> Res<Mix> {
        let hint = "mix kind { easy: 50%, hard: 50% }, or mix kind { easy, hard } for equal shares";
        let tag = self.name("a tag name")?;
        self.expect("{")?;
        let mut parts: Vec<(String, f64)> = vec![];
        while !self.eat("}") {
            let vpos = self.pos();
            let value = match self.peek().clone() {
                Tok::Ident(w) => {
                    self.next();
                    if w == "true" || w == "false" { w } else { crate::output::json_str(&w) }
                }
                Tok::Int(n) => {
                    self.next();
                    n.to_string()
                }
                Tok::Str(_) => crate::output::json_str(&self.plain_text()?),
                _ => return Err(self.unexpected("a tag value").hint(hint)),
            };
            if parts.iter().any(|p| p.0 == value) {
                return Err(Diag::error(vpos, "this value is in the mix twice"));
            }
            let mut share = 1.0;
            if self.eat(":") {
                share = match self.next() {
                    Tok::Int(n) if n > 0 => n as f64,
                    Tok::Real(x) if x > 0.0 => x,
                    _ => return Err(Diag::error(vpos, "a share must be a number above 0").hint(hint)),
                };
                self.eat("%");
            }
            parts.push((value, share));
            if !self.eat(",") && !self.is("}") {
                return Err(self.unexpected("`,` or `}`").hint(hint));
            }
        }
        if parts.is_empty() {
            return Err(Diag::error(pos, "an empty mix").hint(hint));
        }
        Ok(Mix { tag, parts, pos })
    }

    fn bank(&mut self, pos: Pos) -> Res<BankDecl> {
        let name = self.name("a bank name")?;
        let mut cols = Vec::new();
        if self.eat("(") {
            while !self.eat(")") {
                cols.push(self.name("a column name")?);
                if !self.eat(",") && !self.is(")") {
                    return Err(self.unexpected("`,` or `)`"));
                }
            }
        }
        if self.is_word("from") {
            return Err(Diag::error(self.pos(), "banks cannot load files")
                .hint("Spider data comes from code only: write the values in the program or compute them"));
        }
        self.expect("=")?;
        self.expect("[")?;
        let mut rows = Vec::new();
        while !self.eat("]") {
            let rpos = self.pos();
            if cols.is_empty() {
                rows.push((rpos, vec![self.expr()?]));
            } else {
                self.expect("(")?;
                rows.push((rpos, self.comma_list(")")?));
            }
            if !self.eat(",") && !self.is("]") {
                return Err(self.unexpected("`,` or `]`"));
            }
        }
        Ok(BankDecl { name, cols, rows, pos })
    }

    fn params(&mut self) -> Res<Vec<Param>> {
        self.expect("(")?;
        let mut out = Vec::new();
        while !self.eat(")") {
            let name = self.name("a parameter name")?;
            if !self.eat(":") {
                return Err(self.unexpected("`:` and a type").hint("parameters look like `n: int`"));
            }
            out.push(Param { name, ty: self.type_expr()? });
            if !self.eat(",") && !self.is(")") {
                return Err(self.unexpected("`,` or `)`"));
            }
        }
        Ok(out)
    }

    fn type_expr(&mut self) -> Res<TypeExpr> {
        let list = self.eat("[");
        let pos = self.pos();
        let base = match self.next() {
            Tok::Ident(s) => type_name(&s),
            _ => None,
        }
        .ok_or_else(|| Diag::error(pos, "unknown type").hint("types are int, real, bool, text, or a list like [int]"))?;
        if list {
            self.expect("]")?;
        }
        Ok(TypeExpr { base, list })
    }

    fn plain_text(&mut self) -> Res<String> {
        let pos = self.pos();
        match self.next() {
            Tok::Str(parts) => match parts.as_slice() {
                [] => Ok(String::new()),
                [Part::Lit(s)] => Ok(s.clone()),
                _ => Err(Diag::error(pos, "this text cannot contain {expressions}")),
            },
            _ => Err(Diag::error(pos, "expected text")),
        }
    }

    // ---- statements ----

    fn block(&mut self) -> Res<Vec<Stmt>> {
        self.expect("{")?;
        self.depth += 1;
        if self.depth > 100 {
            return Err(Diag::error(self.pos(), "blocks are nested too deeply"));
        }
        let mut out = Vec::new();
        while !self.eat("}") {
            if *self.peek() == Tok::Eof {
                return Err(self.unexpected("`}`"));
            }
            out.push(self.stmt()?);
        }
        self.depth -= 1;
        Ok(out)
    }

    fn stmt(&mut self) -> Res<Stmt> {
        let pos = self.pos();
        if self.eat("->") {
            return Ok(Stmt { kind: StmtKind::Fire(self.links()?), pos });
        }
        let word = match self.peek() {
            Tok::Ident(w) => w.clone(),
            _ => return Err(self.unexpected("a statement")),
        };
        // Assignment comes first, so variables may be called `user`, `tag` and so on.
        if !RESERVED.contains(&word.as_str()) {
            let op = match self.peek_at(1) {
                Tok::Sym("=") => Some(None),
                Tok::Sym("+=") => Some(Some(BinOp::Add)),
                Tok::Sym("-=") => Some(Some(BinOp::Sub)),
                Tok::Sym("*=") => Some(Some(BinOp::Mul)),
                _ => None,
            };
            if let Some(op) = op {
                self.next();
                self.next();
                return Ok(Stmt { kind: StmtKind::Set(word, op, self.expr()?), pos });
            }
        }
        self.next();
        let kind = match word.as_str() {
            "let" => {
                let name = self.name("a variable name")?;
                self.expect("=")?;
                StmtKind::Let(name, self.expr()?)
            }
            "if" => self.if_stmt()?,
            "while" => {
                let c = self.expr()?;
                StmtKind::While(c, self.block()?)
            }
            "for" => {
                let var = self.name("a loop variable")?;
                if !self.eat_word("in") {
                    return Err(self.unexpected("`in`").hint("loops look like `for i in 0..5 { ... }` or `for x in xs { ... }`"));
                }
                let lo = self.expr()?;
                let inclusive = self.is("..=");
                if self.eat("..=") || self.eat("..") {
                    let hi = self.expr()?;
                    StmtKind::ForRange { var, lo, hi, inclusive, body: self.block()? }
                } else {
                    StmtKind::ForIn { var, list: lo, body: self.block()? }
                }
            }
            "require" => StmtKind::Require(self.expr()?),
            "reward" => StmtKind::Reward(self.expr()?),
            "system" => StmtKind::Say(Role::System, self.expr()?),
            "user" => StmtKind::Say(Role::User, self.expr()?),
            "assistant" => StmtKind::Say(Role::Assistant, self.expr()?),
            "result" => StmtKind::Say(Role::Result, self.expr()?),
            "rejected" => StmtKind::Say(Role::Rejected, self.expr()?),
            "tag" => {
                let name = self.name("a tag name")?;
                self.expect("=")?;
                StmtKind::Tag(name, self.expr()?)
            }
            "call" => {
                let name = self.name("a tool name")?;
                self.expect("(")?;
                let mut args = Vec::new();
                while !self.eat(")") {
                    let arg = self.name("an argument name")?;
                    if !self.eat(":") {
                        return Err(self.unexpected("`:`").hint("tool arguments are named: call lookup(city: c)"));
                    }
                    args.push((arg, self.expr()?));
                    if !self.eat(",") && !self.is(")") {
                        return Err(self.unexpected("`,` or `)`"));
                    }
                }
                StmtKind::Call(name, args)
            }
            "mirror" => StmtKind::Mirror(self.mirror(pos)?),
            "print" => {
                self.expect("(")?;
                StmtKind::Print(self.comma_list(")")?)
            }
            "use" => StmtKind::Use(self.name("a function name")?),
            "name" => {
                let var = self.name("a variable name")?;
                self.expect("=")?;
                StmtKind::Rename(var, self.expr()?)
            }
            "solve" => self.solve()?,
            "return" => StmtKind::Return(self.expr()?),
            "break" => StmtKind::Break,
            "continue" => StmtKind::Continue,
            _ => {
                let known = [
                    "let", "if", "while", "for", "require", "reward", "system", "user", "assistant", "result", "rejected",
                    "tag", "call", "mirror", "name", "solve", "return", "break", "continue",
                ];
                let d = Diag::error(pos, format!("`{}` does not start a statement", word));
                return Err(match crate::diag::nearest(&word, known.iter().copied()) {
                    Some(k) => d.hint(format!("did you mean `{}`?", k)),
                    None => d.hint(format!("statements start with `->`, a variable and `=`, or: {}", known.join(", "))),
                });
            }
        };
        Ok(Stmt { kind, pos })
    }

    fn mirror(&mut self, pos: Pos) -> Res<Mirror> {
        let hint = "mirror python (code: c, out: o) { ... }";
        let lang = match self.next() {
            Tok::Ident(l) if l == "python" => Lang::Python,
            Tok::Ident(l) if l == "javascript" => Lang::JavaScript,
            _ => return Err(Diag::error(pos, "a mirror needs a language: python or javascript").hint(hint)),
        };
        let mut m = Mirror { lang, code: None, out: None, slip: None, steps: None, body: vec![] };
        self.expect("(")?;
        while !self.eat(")") {
            let kpos = self.pos();
            let key = self.name("code, out, slip or steps")?;
            self.expect(":")?;
            let var = Some(self.name("the name of a text variable")?);
            match key.as_str() {
                "code" => m.code = var,
                "out" => m.out = var,
                "slip" => m.slip = var,
                "steps" => m.steps = var,
                _ => return Err(Diag::error(kpos, format!("a mirror has no `{}`", key)).hint("it can fill code, out, slip and steps")),
            }
            if !self.eat(",") && !self.is(")") {
                return Err(self.unexpected("`,` or `)`").hint(hint));
            }
        }
        m.body = self.block()?;
        Ok(m)
    }

    fn solve(&mut self) -> Res<StmtKind> {
        let count = self.name("a variable for the number of solutions")?;
        self.expect(":")?;
        let mut vars = vec![];
        loop {
            let var = self.name("an unknown")?;
            if !self.eat_word("in") {
                return Err(self.unexpected("`in`").hint("solve n: a in 1..=9, b in 1..=9 where a < b, a * b == 12"));
            }
            let lo = self.expr()?;
            let inclusive = self.is("..=");
            let domain = if self.eat("..=") || self.eat("..") { Domain::Range(lo, self.expr()?, inclusive) } else { Domain::List(lo) };
            vars.push((var, domain));
            if !self.eat(",") {
                break;
            }
        }
        if !self.eat_word("where") {
            return Err(self.unexpected("`where` and the rules").hint("solve n: a in 1..=9, b in 1..=9 where a < b, a * b == 12"));
        }
        let mut rules = vec![self.expr()?];
        while self.eat(",") {
            rules.push(self.expr()?);
        }
        Ok(StmtKind::Solve { count, vars, rules })
    }

    fn if_stmt(&mut self) -> Res<StmtKind> {
        let c = self.expr()?;
        let yes = self.block()?;
        let pos = self.pos();
        let no = if self.eat_word("elif") {
            vec![Stmt { kind: self.if_stmt()?, pos }]
        } else if self.eat_word("else") {
            if self.eat_word("if") {
                vec![Stmt { kind: self.if_stmt()?, pos }]
            } else {
                self.block()?
            }
        } else {
            Vec::new()
        };
        Ok(StmtKind::If(c, yes, no))
    }

    fn links(&mut self) -> Res<Vec<Link>> {
        let mut out = Vec::new();
        loop {
            let pos = self.pos();
            let target = self.name("a node name")?;
            let when = if self.eat_word("when") { Some(self.expr()?) } else { None };
            let act = if self.eat(":") { self.activation()? } else { Activation::None };
            out.push(Link { target, when, act, pos });
            if !self.eat(",") {
                return Ok(out);
            }
        }
    }

    fn activation(&mut self) -> Res<Activation> {
        let learn = self.is("~") as usize;
        if let (Tok::Int(_) | Tok::Real(_), Tok::Sym("%")) = (self.peek_at(learn), self.peek_at(learn + 1)) {
            let pos = self.pos();
            (0..learn).for_each(|_| drop(self.next()));
            let p = match self.next() {
                Tok::Int(n) => n as f64,
                Tok::Real(x) => x,
                _ => unreachable!(),
            };
            self.next();
            if p <= 0.0 {
                return Err(Diag::error(pos, "a share must be above 0%").hint("remove the link, or close it with `when`"));
            }
            return Ok(Activation::Share(p, learn == 1));
        }
        Ok(Activation::Expr(self.expr()?))
    }

    // ---- expressions, loosest binding first ----

    fn comma_list(&mut self, close: &str) -> Res<Vec<Expr>> {
        let mut out = Vec::new();
        while !self.eat(close) {
            out.push(self.expr()?);
            if !self.eat(",") && !self.is(close) {
                return Err(self.unexpected(&format!("`,` or `{}`", close)));
            }
        }
        Ok(out)
    }

    pub fn expr(&mut self) -> Res<Expr> {
        self.depth += 1;
        if self.depth > 100 {
            return Err(Diag::error(self.pos(), "expression is nested too deeply"));
        }
        let r = self.or_expr();
        self.depth -= 1;
        r
    }

    fn or_expr(&mut self) -> Res<Expr> {
        let mut a = self.and_expr()?;
        while self.is_word("or") {
            a = self.binary(BinOp::Or, a, Self::and_expr)?;
        }
        Ok(a)
    }
    fn and_expr(&mut self) -> Res<Expr> {
        let mut a = self.not_expr()?;
        while self.is_word("and") {
            a = self.binary(BinOp::And, a, Self::not_expr)?;
        }
        Ok(a)
    }
    fn binary(&mut self, op: BinOp, a: Expr, rhs: fn(&mut Self) -> Res<Expr>) -> Res<Expr> {
        let pos = self.pos();
        self.next();
        let b = rhs(self)?;
        Ok(Expr { kind: ExprKind::Bin(op, Box::new(a), Box::new(b)), pos })
    }
    fn not_expr(&mut self) -> Res<Expr> {
        let pos = self.pos();
        let mut nots = 0;
        while self.eat_word("not") {
            nots += 1;
        }
        let mut e = self.comparison()?;
        for _ in 0..nots {
            e = Expr { kind: ExprKind::Not(Box::new(e)), pos };
        }
        Ok(e)
    }
    fn cmp_op(&self) -> Option<BinOp> {
        Some(match self.peek() {
            Tok::Sym("==") => BinOp::Eq,
            Tok::Sym("!=") => BinOp::Ne,
            Tok::Sym("<") => BinOp::Lt,
            Tok::Sym("<=") => BinOp::Le,
            Tok::Sym(">") => BinOp::Gt,
            Tok::Sym(">=") => BinOp::Ge,
            Tok::Ident(w) if w == "in" => BinOp::In,
            _ => return None,
        })
    }
    fn comparison(&mut self) -> Res<Expr> {
        let a = self.sum()?;
        let pos = self.pos();
        if self.is_word("not") && matches!(self.peek_at(1), Tok::Ident(w) if w == "in") {
            self.next();
            let e = self.binary(BinOp::In, a, Self::sum)?;
            return Ok(Expr { kind: ExprKind::Not(Box::new(e)), pos });
        }
        let Some(op) = self.cmp_op() else { return Ok(a) };
        let e = self.binary(op, a, Self::sum)?;
        if self.cmp_op().is_some() {
            return Err(Diag::error(self.pos(), "comparisons cannot be chained").hint("write `a < b and b < c`"));
        }
        Ok(e)
    }
    fn sum(&mut self) -> Res<Expr> {
        let mut a = self.product()?;
        loop {
            let op = match self.peek() {
                Tok::Sym("+") => BinOp::Add,
                Tok::Sym("-") => BinOp::Sub,
                _ => return Ok(a),
            };
            a = self.binary(op, a, Self::product)?;
        }
    }
    fn product(&mut self) -> Res<Expr> {
        let mut a = self.unary()?;
        loop {
            let op = match self.peek() {
                Tok::Sym("*") => BinOp::Mul,
                Tok::Sym("/") => BinOp::Div,
                Tok::Sym("//") => BinOp::FloorDiv,
                Tok::Sym("%") => BinOp::Mod,
                _ => return Ok(a),
            };
            a = self.binary(op, a, Self::unary)?;
        }
    }
    fn unary(&mut self) -> Res<Expr> {
        let pos = self.pos();
        if self.eat("-") {
            // Fold the sign in, so -9223372036854775808 style edges and `~-1` read naturally.
            let e = self.expr_guard(Self::unary)?;
            return Ok(match e.kind {
                ExprKind::Int(n) => Expr { kind: ExprKind::Int(-n), pos },
                ExprKind::Real(x) => Expr { kind: ExprKind::Real(-x), pos },
                _ => Expr { kind: ExprKind::Neg(Box::new(e)), pos },
            });
        }
        self.power()
    }
    fn expr_guard(&mut self, f: fn(&mut Self) -> Res<Expr>) -> Res<Expr> {
        self.depth += 1;
        if self.depth > 100 {
            return Err(Diag::error(self.pos(), "expression is nested too deeply"));
        }
        let r = f(self);
        self.depth -= 1;
        r
    }
    fn power(&mut self) -> Res<Expr> {
        let a = self.postfix()?;
        if self.is("**") {
            return self.binary(BinOp::Pow, a, Self::unary);
        }
        Ok(a)
    }
    fn postfix(&mut self) -> Res<Expr> {
        let mut e = self.atom()?;
        loop {
            let pos = self.pos();
            if self.eat("[") {
                let i = self.expr()?;
                self.expect("]")?;
                e = Expr { kind: ExprKind::Index(Box::new(e), Box::new(i)), pos };
            } else if self.eat(".") {
                let f = self.name("a column name")?;
                if self.is("(") {
                    return Err(Diag::error(pos, "there are no methods").hint(format!("write `{}(x)`, not `x.{}()`", f, f)));
                }
                e = Expr { kind: ExprKind::Field(Box::new(e), f), pos };
            } else {
                return Ok(e);
            }
        }
    }

    fn atom(&mut self) -> Res<Expr> {
        let pos = self.pos();
        let kind = match self.peek().clone() {
            Tok::Int(n) => {
                self.next();
                ExprKind::Int(n)
            }
            Tok::Real(x) => {
                self.next();
                ExprKind::Real(x)
            }
            Tok::Str(parts) => {
                self.next();
                ExprKind::Text(self.text_parts(parts)?)
            }
            Tok::Sym("(") => {
                self.next();
                let e = self.expr()?;
                self.expect(")")?;
                return Ok(e);
            }
            Tok::Sym("[") => {
                self.next();
                ExprKind::List(self.comma_list("]")?)
            }
            Tok::Sym("~") => {
                self.next();
                if self.eat("(") {
                    let inputs = self.comma_list(")")?;
                    return Ok(Expr { kind: ExprKind::Dense(inputs), pos });
                }
                let neg = self.is("-") && matches!(self.peek_at(1), Tok::Int(_) | Tok::Real(_));
                if neg {
                    self.next();
                }
                let v = match self.peek() {
                    Tok::Int(n) => *n as f64,
                    Tok::Real(x) => *x,
                    // A bare `~` starts at zero.
                    _ => return Ok(Expr { kind: ExprKind::Weight(0.0), pos }),
                };
                self.next();
                ExprKind::Weight(if neg { -v } else { v })
            }
            Tok::Ident(w) => match w.as_str() {
                "true" | "false" => {
                    self.next();
                    ExprKind::Bool(w == "true")
                }
                "if" => {
                    self.next();
                    let c = self.expr()?;
                    let braces = self.is("{");
                    let (a, b) = if braces {
                        self.expect("{")?;
                        let a = self.expr()?;
                        self.expect("}")?;
                        if !self.eat_word("else") {
                            return Err(self.unexpected("`else`"));
                        }
                        self.expect("{")?;
                        let b = self.expr()?;
                        self.expect("}")?;
                        (a, b)
                    } else {
                        if !self.eat_word("then") {
                            return Err(self.unexpected("`then`").hint("as a value, write `if c then a else b`"));
                        }
                        let a = self.expr()?;
                        if self.is_word("elif") {
                            // Read the rest as an `if` of its own.
                            self.toks[self.i].tok = Tok::Ident("if".into());
                        } else if !self.eat_word("else") {
                            return Err(self.unexpected("`else`"));
                        }
                        (a, self.expr()?)
                    };
                    ExprKind::If(Box::new(c), Box::new(a), Box::new(b))
                }
                _ => {
                    let name = self.name("a value")?;
                    if self.eat("(") {
                        ExprKind::Call(name, self.comma_list(")")?)
                    } else {
                        ExprKind::Name(name)
                    }
                }
            },
            _ => return Err(self.unexpected("a value")),
        };
        Ok(Expr { kind, pos })
    }

    fn text_parts(&mut self, parts: Vec<Part>) -> Res<Vec<TextPart>> {
        parts
            .into_iter()
            .map(|p| match p {
                Part::Lit(s) => Ok(TextPart::Lit(s)),
                Part::Expr(toks, fmt) => {
                    let mut sub = Parser { toks, i: 0, depth: self.depth };
                    let e = sub.expr()?;
                    if *sub.peek() != Tok::Eof {
                        return Err(sub.unexpected("`}`"));
                    }
                    Ok(TextPart::Expr(e, fmt))
                }
            })
            .collect()
    }
}

pub fn type_name(s: &str) -> Option<TypeName> {
    Some(match s {
        "int" => TypeName::Int,
        "real" => TypeName::Real,
        "bool" => TypeName::Bool,
        "text" => TypeName::Text,
        _ => return None,
    })
}
