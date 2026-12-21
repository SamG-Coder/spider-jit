//! Syntax tree to typed program. Finds every mistake it can in one go.
//!
//! Nodes can jump to each other in any order, so whether a variable is set is worked out
//! over the whole jump graph: it must be set on every path that leads to its use.

use crate::ast::*;
use crate::diag::{nearest, Diag, Pos};
use crate::fold;
use crate::ir::*;
use crate::runtime::{self as rt, Helper};
use std::collections::{BTreeSet, HashMap, VecDeque};

type Set = BTreeSet<usize>;

struct Bank {
    name: String,
    cols: Vec<(String, Elem, u64)>,
    /// The whole bank as a constant list.
    list: u64,
    elem: Elem,
}

enum NeuronState {
    Waiting,
    Busy,
    /// First compiled neuron; layers use a run of them.
    Done(usize),
    Broken,
}

struct FnSig {
    params: Vec<(String, Ty)>,
    ret: Ty,
}

/// Where we are while walking one body.
struct Flow {
    in_fn: Option<usize>,
    in_neuron: bool,
    /// `~` is allowed: only where the JIT can work out a gradient.
    learnable: bool,
    /// Variables certainly set by this body so far; `None` once this point cannot be reached.
    set: Option<Set>,
    /// Uses that rely on another node having set the variable.
    needs: Vec<(usize, Pos)>,
    /// Jumps out: target node (`None` = end) and what this body had set by then.
    exits: Vec<(Option<usize>, Set)>,
    loops: Vec<bool>,
}

impl Flow {
    fn new(in_fn: Option<usize>) -> Flow {
        Flow { in_fn, in_neuron: false, learnable: false, set: Some(Set::new()), needs: vec![], exits: vec![], loops: vec![] }
    }
}

struct Checker<'a> {
    prog: &'a Program,
    diags: Vec<Diag>,
    pool: Pool,
    consts: HashMap<String, TExpr>,
    banks: Vec<Bank>,
    fns: Vec<Option<FnSig>>,
    nodes: HashMap<String, usize>,
    vars: HashMap<String, (usize, Ty)>,
    var_names: Vec<String>,
    /// Names whose definition failed: later uses stay quiet.
    broken: BTreeSet<String>,
    neurons: Vec<Neuron>,
    neuron_vars: Vec<Set>,
    neuron_state: Vec<NeuronState>,
    weights: Vec<(String, f64)>,
    weight_prefix: String,
    links: Vec<(usize, Option<usize>)>,
    tools: Vec<ToolSpec>,
    node_now: usize,
    in_reward: bool,
    preference: bool,
}

pub fn check(prog: &Program) -> Result<Module, Vec<Diag>> {
    let mut c = Checker {
        prog,
        diags: vec![],
        pool: Pool::default(),
        consts: HashMap::new(),
        banks: vec![],
        fns: vec![],
        nodes: HashMap::new(),
        vars: HashMap::new(),
        var_names: vec![],
        broken: BTreeSet::new(),
        neurons: vec![],
        neuron_vars: vec![],
        neuron_state: prog.neurons.iter().map(|_| NeuronState::Waiting).collect(),
        weights: vec![],
        weight_prefix: String::new(),
        links: vec![],
        tools: vec![],
        node_now: 0,
        in_reward: false,
        preference: false,
    };
    let module = c.run();
    c.diags.sort_by_key(|d| (d.pos.line, d.pos.col));
    let (warnings, errors): (Vec<_>, Vec<_>) = c.diags.into_iter().partition(|d| d.warning);
    match module {
        Some(mut m) if errors.is_empty() => {
            m.warnings = warnings;
            Ok(m)
        }
        _ => Err(errors.into_iter().chain(warnings).collect()),
    }
}

fn ty_of(t: TypeExpr) -> Ty {
    let e = match t.base {
        TypeName::Int => Elem::Int,
        TypeName::Real => Elem::Real,
        TypeName::Bool => Elem::Bool,
        TypeName::Text => Elem::Text,
    };
    if t.list {
        Ty::List(e)
    } else {
        e.ty()
    }
}

/// Built-in functions: name, parameters, result, runtime function, and whether it is random.
/// i int, r real, t text, b bool, L any list, E its element, I/R/T list of int/real/text,
/// k: not written by the user, the element code of L.
type Builtin = (&'static str, &'static str, char, Helper, bool);
const BUILTINS: &[Builtin] = &[
    ("rand", "ii", 'i', rt::rand, true),
    ("uniform", "rr", 'r', rt::uniform, true),
    ("normal", "rr", 'r', rt::normal, true),
    ("chance", "r", 'b', rt::chance, true),
    ("pick", "L", 'E', rt::pick, true),
    ("pick_weighted", "LR", 'E', rt::pick_weighted, true),
    ("shuffle", "L", 'L', rt::shuffle, true),
    ("sample", "Li", 'L', rt::sample, true),
    ("gcd", "ii", 'i', rt::gcd_int, false),
    ("lcm", "ii", 'i', rt::lcm_int, false),
    ("floor", "r", 'i', rt::floor, false),
    ("ceil", "r", 'i', rt::ceil, false),
    ("round", "r", 'i', rt::round, false),
    ("round", "ri", 'r', rt::round_to, false),
    ("int", "r", 'i', rt::trunc, false),
    ("int", "t", 'i', rt::parse_int, false),
    ("real", "t", 'r', rt::parse_real, false),
    ("len", "t", 'i', rt::text_len, false),
    ("len", "L", 'i', rt::list_len, false),
    ("upper", "t", 't', rt::upper, false),
    ("lower", "t", 't', rt::lower, false),
    ("capitalize", "t", 't', rt::capitalize, false),
    ("title", "t", 't', rt::title, false),
    ("trim", "t", 't', rt::trim, false),
    ("replace", "ttt", 't', rt::replace, false),
    ("contains", "tt", 'b', rt::text_has, false),
    ("contains", "LEk", 'b', rt::list_has, false),
    ("starts_with", "tt", 'b', rt::starts_with, false),
    ("ends_with", "tt", 'b', rt::ends_with, false),
    ("find", "tt", 'i', rt::find, false),
    ("join", "Ltk", 't', rt::join, false),
    ("split", "tt", 'T', rt::split, false),
    ("repeat", "ti", 't', rt::repeat, false),
    ("reverse", "t", 't', rt::text_reverse, false),
    ("reverse", "L", 'L', rt::list_reverse, false),
    ("slice", "tii", 't', rt::text_slice, false),
    ("slice", "Lii", 'L', rt::list_slice, false),
    ("words", "i", 't', rt::words, false),
    ("ordinal", "i", 't', rt::ordinal, false),
    ("plural", "it", 't', rt::plural, false),
    ("plural", "itt", 't', rt::plural_or, false),
    ("an", "t", 't', rt::an, false),
    ("append", "LE", 'L', rt::append, false),
    ("sort", "Lk", 'L', rt::sort, false),
    ("unique", "Lk", 'L', rt::unique, false),
    ("index_of", "LEk", 'i', rt::index_of, false),
    ("count", "LEk", 'i', rt::count, false),
    ("sum", "I", 'i', rt::sum_int, false),
    ("sum", "R", 'r', rt::sum_real, false),
    ("min", "Lk", 'E', rt::list_min, false),
    ("max", "Lk", 'E', rt::list_max, false),
    ("range", "ii", 'I', rt::range, false),
];
/// Handled one by one in `special_call`.
const SPECIAL: &[&str] =
    &["sigmoid", "tanh", "relu", "exp", "log", "sqrt", "sin", "cos", "abs", "min", "max", "text", "json", "rarity", "real", "int"];

fn signature(b: &Builtin) -> String {
    let kinds: Vec<&str> = b
        .1
        .chars()
        .filter(|c| *c != 'k')
        .map(|c| match c {
            'i' => "int",
            'r' => "real",
            't' => "text",
            'b' => "bool",
            'L' => "list",
            'E' => "item",
            'I' => "[int]",
            'R' => "[real]",
            _ => "[text]",
        })
        .collect();
    format!("{}({})", b.0, kinds.join(", "))
}

impl<'a> Checker<'a> {
    fn err(&mut self, d: Diag) {
        self.diags.push(d);
    }

    fn run(&mut self) -> Option<Module> {
        let prog = self.prog;
        let mut names: HashMap<&str, &str> = HashMap::new();
        let mut doubles = vec![];
        let all = (prog.consts.iter().map(|c| (c.0.as_str(), c.1.pos, "constant")))
            .chain(prog.banks.iter().map(|b| (b.name.as_str(), b.pos, "bank")))
            .chain(prog.neurons.iter().map(|n| (n.name.as_str(), n.pos, "neuron")))
            .chain(prog.fns.iter().map(|f| (f.name.as_str(), f.pos, "function")));
        for (name, pos, what) in all {
            if let Some(old) = names.insert(name, what) {
                doubles.push(Diag::error(pos, format!("`{}` is already the name of a {}", name, old)));
            }
            if parser_type(name) {
                doubles.push(Diag::error(pos, format!("`{}` is a type and cannot be a name", name)));
            }
        }
        self.diags.extend(doubles);

        for (i, n) in prog.nodes.iter().enumerate() {
            if n.name == "end" {
                self.err(Diag::error(n.pos, "`end` is built in: jumping to it finishes the sample"));
            } else if self.nodes.insert(n.name.clone(), i).is_some() {
                self.err(Diag::error(n.pos, format!("there are two nodes named `{}`", n.name)));
            }
        }
        for t in &prog.tools {
            if self.tools.iter().any(|x| x.name == t.name) {
                self.err(Diag::error(t.pos, format!("there are two tools named `{}`", t.name)));
            }
            let params = t.params.iter().map(|p| (p.name.clone(), ty_of(p.ty))).collect();
            self.tools.push(ToolSpec { name: t.name.clone(), about: t.about.clone(), params });
        }
        for (name, e) in &prog.consts {
            match self.constant(e) {
                Some(v) => drop(self.consts.insert(name.clone(), v)),
                None => drop(self.broken.insert(name.clone())),
            }
        }
        for b in &prog.banks {
            self.bank(b);
        }
        for f in &prog.fns {
            if BUILTINS.iter().any(|b| b.0 == f.name) || SPECIAL.contains(&f.name.as_str()) {
                self.err(Diag::error(f.pos, format!("`{}` is a built-in function", f.name)).hint("choose another name"));
            }
            let params = f.params.iter().map(|p| (p.name.clone(), ty_of(p.ty))).collect();
            self.fns.push(Some(FnSig { params, ret: ty_of(f.ret) }));
        }
        let fns: Vec<Func> = prog.fns.iter().enumerate().map(|(i, f)| self.function(i, f)).collect();

        // Links written outside nodes apply where the node's own code ends.
        let mut tails: Vec<Vec<Link>> = prog.nodes.iter().map(|_| vec![]).collect();
        for (from, pos, links) in &prog.links {
            match self.nodes.get(from) {
                Some(i) => tails[*i].extend(links.iter().cloned()),
                None => self.unknown_node(from, *pos),
            }
        }

        let Some(&entry) = self.nodes.get("start") else {
            self.err(
                Diag::error(Pos { line: 1, col: 1 }, "there is no node named `start`")
                    .hint("every pulse begins at `node start { ... }`"),
            );
            return None;
        };

        // Visit nodes in the order jumps reach them, so a variable's type is known before it is used.
        let count = prog.nodes.len();
        let mut bodies: Vec<Option<(Vec<TStmt>, Flow)>> = (0..count).map(|_| None).collect();
        let mut queue = VecDeque::from([entry]);
        let mut seen: BTreeSet<usize> = [entry].into();
        while let Some(i) = queue.pop_front() {
            self.node_now = i;
            let mut flow = Flow::new(None);
            let mut body = self.block(&prog.nodes[i].body, &mut flow);
            if !tails[i].is_empty() {
                if flow.set.is_none() {
                    self.err(Diag::warn(tails[i][0].pos, format!("this link is never used: `{}` always jumps away first", prog.nodes[i].name)));
                } else {
                    let pos = tails[i][0].pos;
                    if let Some(s) = self.stmt(&Stmt { kind: StmtKind::Fire(tails[i].clone()), pos }, &mut flow) {
                        body.push(s);
                    }
                }
            }
            for (t, _) in &flow.exits {
                if let Some(t) = t {
                    if seen.insert(*t) {
                        queue.push_back(*t);
                    }
                }
            }
            bodies[i] = Some((body, flow));
        }

        // What is certainly set on entry to each node: the overlap of every jump into it.
        let mut entry_set: Vec<Option<Set>> = vec![None; count];
        entry_set[entry] = Some(Set::new());
        let mut work = VecDeque::from([entry]);
        while let Some(i) = work.pop_front() {
            let base = entry_set[i].clone().unwrap();
            for (t, set) in &bodies[i].as_ref().unwrap().1.exits {
                let Some(t) = *t else { continue };
                let out: Set = base.union(set).copied().collect();
                let new = match &entry_set[t] {
                    None => out,
                    Some(old) => old.intersection(&out).copied().collect(),
                };
                if entry_set[t].as_ref() != Some(&new) {
                    entry_set[t] = Some(new);
                    work.push_back(t);
                }
            }
        }
        for i in 0..count {
            if let Some((_, flow)) = &bodies[i] {
                let base = entry_set[i].as_ref().unwrap();
                let mut told = Set::new();
                for (v, pos) in &flow.needs {
                    if !base.contains(v) && told.insert(*v) {
                        let name = &self.var_names[*v];
                        self.diags.push(
                            Diag::error(*pos, format!("`{}` may not be set yet when `{}` runs", name, prog.nodes[i].name))
                                .hint(format!("some path of jumps gets here without `let {} = ...`; set it in `start`, or on every path", name)),
                        );
                    }
                }
            } else {
                self.err(Diag::warn(prog.nodes[i].pos, format!("node `{}` is never reached, so it was not checked", prog.nodes[i].name)));
            }
        }
        for (i, n) in prog.neurons.iter().enumerate() {
            if matches!(self.neuron_state[i], NeuronState::Waiting) {
                self.err(Diag::warn(n.pos, format!("neuron `{}` is never used, so it was not checked", n.name)));
            }
        }
        let has_output = bodies.iter().flatten().any(|(b, _)| writes(b));
        if !has_output && !self.diags.iter().any(|d| !d.warning) {
            self.err(
                Diag::error(prog.nodes[entry].pos, "this net never writes a message, so it cannot make data")
                    .hint("write messages with `user \"...\"` and `assistant \"...\"`"),
            );
        }
        if self.diags.iter().any(|d| !d.warning) {
            return None;
        }
        let nodes = prog
            .nodes
            .iter()
            .zip(bodies)
            .map(|(n, b)| Node {
                name: n.name.clone(),
                line: n.pos.line,
                reached: b.is_some(),
                body: b.map(|b| b.0).unwrap_or_default(),
            })
            .collect();
        Some(Module {
            name: prog.name.clone(),
            seed: prog.seed,
            learn: prog.learn.clone(),
            pool: std::mem::take(&mut self.pool),
            slots: self.var_names.len(),
            nodes,
            entry,
            neurons: std::mem::take(&mut self.neurons),
            weights: std::mem::take(&mut self.weights),
            fns,
            tools: std::mem::take(&mut self.tools),
            links: std::mem::take(&mut self.links),
            preference: self.preference,
            warnings: vec![],
        })
    }

    // ---- declarations ----

    fn constant(&mut self, e: &Expr) -> Option<TExpr> {
        let before = self.weights.len();
        let mut flow = Flow::new(None);
        flow.in_neuron = true;
        let mut v = self.expr(e, &mut flow)?;
        fold::fold(&mut v, None, &[]);
        if !matches!(v.kind, TK::Const(_)) || self.weights.len() != before {
            self.err(Diag::error(e.pos, "this must be a fixed value").hint("constants and bank entries are plain numbers, text or true/false"));
            return None;
        }
        Some(v)
    }

    fn bank(&mut self, b: &BankDecl) {
        let width = b.cols.len().max(1);
        let mut cols: Vec<Vec<TExpr>> = vec![vec![]; width];
        let mut ok = true;
        for (pos, row) in &b.rows {
            if row.len() != width {
                self.err(Diag::error(*pos, format!("this row has {} values but `{}` has {} columns", row.len(), b.name, width)));
                ok = false;
                continue;
            }
            for (c, e) in row.iter().enumerate() {
                match self.constant(e) {
                    Some(v) => cols[c].push(v),
                    None => ok = false,
                }
            }
        }
        if b.rows.is_empty() {
            self.err(Diag::error(b.pos, format!("bank `{}` is empty", b.name)));
            ok = false;
        }
        if !ok {
            self.broken.insert(b.name.clone());
            return;
        }
        let mut made = vec![];
        for (c, vals) in cols.into_iter().enumerate() {
            let any_real = vals.iter().any(|v| v.ty == Ty::Real);
            let want = if any_real { Ty::Real } else { vals[0].ty };
            let mut words = vec![];
            for (v, (pos, _)) in vals.into_iter().zip(&b.rows) {
                let mut v = if v.ty == Ty::Int && want == Ty::Real { widen(v) } else { v };
                fold::fold(&mut v, None, &[]);
                if v.ty != want || v.ty.elem().is_none() {
                    let what = b.cols.get(c).map(|c| format!("column `{}`", c)).unwrap_or(format!("bank `{}`", b.name));
                    self.err(Diag::error(*pos, format!("{} mixes {} and {}", what, want.name(), v.ty.name())));
                    self.broken.insert(b.name.clone());
                    return;
                }
                if let TK::Const(w) = v.kind {
                    words.push(w);
                }
            }
            made.push((b.cols.get(c).cloned().unwrap_or_default(), want.elem().unwrap(), self.pool.list(&words)));
        }
        let (list, elem) = if b.cols.is_empty() {
            (made[0].2, made[0].1)
        } else {
            let rows: Vec<u64> = (0..b.rows.len() as u64).collect();
            (self.pool.list(&rows), Elem::Row(self.banks.len() as u32))
        };
        self.banks.push(Bank { name: b.name.clone(), cols: made, list, elem });
    }

    fn function(&mut self, index: usize, f: &FnDecl) -> Func {
        let vars = std::mem::take(&mut self.vars);
        let names = std::mem::take(&mut self.var_names);
        let broken = self.broken.clone();
        let mut flow = Flow::new(Some(index));
        for p in &f.params {
            let ty = ty_of(p.ty);
            let v = self.declare(&p.name, ty, f.pos);
            if let (Some(v), Some(s)) = (v, &mut flow.set) {
                if !s.insert(v) {
                    self.err(Diag::error(f.pos, format!("`{}` has two parameters named `{}`", f.name, p.name)));
                }
            }
        }
        let body = self.block(&f.body, &mut flow);
        if flow.set.is_some() {
            self.err(Diag::error(f.pos, format!("`{}` can reach its end without a `return`", f.name)));
        }
        for (v, pos) in std::mem::take(&mut flow.needs) {
            let name = self.var_names[v].clone();
            self.err(Diag::error(pos, format!("`{}` may not be set yet here", name)));
        }
        let slots = self.var_names.len();
        self.vars = vars;
        self.var_names = names;
        self.broken = broken;
        Func { name: f.name.clone(), params: f.params.len(), slots, ret: ty_of(f.ret), body, line: f.pos.line }
    }

    /// The slot for a variable, making it on first sight. A variable keeps one type for good.
    fn declare(&mut self, name: &str, ty: Ty, pos: Pos) -> Option<usize> {
        let taken = if self.consts.contains_key(name) {
            Some("constant")
        } else if self.banks.iter().any(|b| b.name == name) {
            Some("bank")
        } else if self.prog.neurons.iter().any(|n| n.name == name) {
            Some("neuron")
        } else if parser_type(name) {
            Some("type")
        } else {
            None
        };
        if let Some(t) = taken {
            self.err(Diag::error(pos, format!("`{}` is the name of a {}", name, t)).hint("choose another variable name"));
            return None;
        }
        if let Some((slot, old)) = self.vars.get(name).copied() {
            if old == ty || widens(ty, old) {
                return Some(slot);
            }
            let d = Diag::error(pos, format!("`{}` holds {} but this is {}", name, old.name(), ty.name()));
            self.err(if old == Ty::Int && ty == Ty::Real {
                d.hint(format!("start it as a real: `let {} = 0.0`", name))
            } else {
                d.hint("a variable keeps one type across the whole net; use another name")
            });
            return None;
        }
        let slot = self.var_names.len();
        self.var_names.push(name.to_string());
        self.vars.insert(name.to_string(), (slot, ty));
        self.broken.remove(name);
        Some(slot)
    }

    fn unknown_node(&mut self, name: &str, pos: Pos) {
        let mut d = Diag::error(pos, format!("there is no node named `{}`", name));
        if let Some(n) = nearest(name, self.nodes.keys().map(|s| s.as_str()).chain(["end"])) {
            d = d.hint(format!("did you mean `{}`?", n));
        }
        self.err(d);
    }

    // ---- statements ----

    fn block(&mut self, stmts: &[Stmt], flow: &mut Flow) -> Vec<TStmt> {
        let mut out = vec![];
        for s in stmts {
            if flow.set.is_none() {
                self.err(Diag::warn(s.pos, "this code never runs: the line above always leaves"));
                break;
            }
            out.extend(self.stmt(s, flow));
        }
        out
    }

    fn assign(&mut self, name: &str, v: TExpr, pos: Pos, flow: &mut Flow) -> Option<TStmt> {
        let slot = self.declare(name, v.ty, pos)?;
        let v = convert(v, self.vars[name].1).ok()?;
        if let Some(s) = &mut flow.set {
            s.insert(slot);
        }
        Some(TStmt::Let(slot, v))
    }

    fn cond(&mut self, e: &Expr, flow: &mut Flow) -> Option<TExpr> {
        let c = self.expr(e, flow)?;
        self.want(c, Ty::Bool, e.pos, "a condition")
    }

    fn stmt(&mut self, s: &Stmt, flow: &mut Flow) -> Option<TStmt> {
        let pos = s.pos;
        let line = pos.line;
        if flow.in_fn.is_some() {
            let what = match s.kind {
                StmtKind::Require(_) => "require",
                StmtKind::Reward(_) => "reward",
                StmtKind::Say(..) => "a message",
                StmtKind::Tag(..) => "tag",
                StmtKind::Call(..) => "call",
                StmtKind::Fire(_) => "a jump",
                _ => "",
            };
            if !what.is_empty() {
                self.err(Diag::error(pos, format!("{} only works inside a node, not in a function", what)));
                return None;
            }
        }
        match &s.kind {
            StmtKind::Let(name, e) => match self.expr(e, flow) {
                Some(v) => self.assign(name, v, pos, flow),
                None => {
                    if !self.vars.contains_key(name) {
                        self.broken.insert(name.clone());
                    }
                    None
                }
            },
            StmtKind::Set(name, op, e) => {
                let Some((slot, _)) = self.vars.get(name).copied() else {
                    if !self.broken.contains(name) {
                        self.err(
                            Diag::error(pos, format!("`{}` has not been set before", name))
                                .hint(format!("the first time, write `let {} = ...`", name)),
                        );
                        self.broken.insert(name.clone());
                    }
                    return None;
                };
                let v = match op {
                    None => {
                        let v = self.expr(e, flow)?;
                        self.need(slot, pos, flow);
                        v
                    }
                    Some(op) => {
                        let old = Expr { kind: ExprKind::Name(name.clone()), pos };
                        let whole = ExprKind::Bin(*op, Box::new(old), Box::new(e.clone()));
                        self.expr(&Expr { kind: whole, pos }, flow)?
                    }
                };
                self.assign(name, v, pos, flow)
            }
            StmtKind::If(c, a, b) => {
                let c = self.cond(c, flow);
                let before = flow.set.clone();
                let a = self.block(a, flow);
                let after_a = std::mem::replace(&mut flow.set, before);
                let b = self.block(b, flow);
                flow.set = match (after_a, flow.set.take()) {
                    (Some(x), Some(y)) => Some(x.intersection(&y).copied().collect()),
                    (x, y) => x.or(y),
                };
                Some(TStmt::If(c?, a, b))
            }
            StmtKind::While(c, body) => {
                let c = self.cond(c, flow);
                let before = flow.set.clone();
                flow.loops.push(false);
                let body = self.block(body, flow);
                let breaks = flow.loops.pop().unwrap();
                let forever = matches!(&c, Some(c) if matches!(c.kind, TK::Const(1))) && !breaks;
                flow.set = if forever { None } else { before };
                Some(TStmt::While(c?, body, line))
            }
            StmtKind::ForRange { var, lo, hi, inclusive, body } => {
                let a = self.expr(lo, flow).and_then(|e| self.want(e, Ty::Int, lo.pos, "a loop bound"));
                let b = self.expr(hi, flow).and_then(|e| self.want(e, Ty::Int, hi.pos, "a loop bound"));
                let (var, body) = self.loop_body(var, Ty::Int, pos, body, flow);
                Some(TStmt::ForRange { var: var?, lo: a?, hi: b?, inclusive: *inclusive, body, line })
            }
            StmtKind::ForIn { var, list, body } => {
                let l = self.expr(list, flow);
                let Some(l) = l else {
                    self.broken.insert(var.clone());
                    self.loop_body("", Ty::Int, pos, body, flow);
                    return None;
                };
                let Ty::List(e) = l.ty else {
                    self.err(
                        Diag::error(list.pos, format!("cannot loop over {}", l.ty.name()))
                            .hint("loop over a list, a bank, or a range like 0..5; for letters use split(text, \"\")"),
                    );
                    return None;
                };
                let (var, body) = self.loop_body(var, e.ty(), pos, body, flow);
                Some(TStmt::ForIn { var: var?, list: l, body, line })
            }
            StmtKind::Require(e) => Some(TStmt::Require(self.cond(e, flow)?, line)),
            StmtKind::Reward(e) => {
                self.in_reward = true;
                let v = self.expr(e, flow);
                self.in_reward = false;
                Some(TStmt::Reward(self.want(v?, Ty::Real, e.pos, "a reward")?))
            }
            StmtKind::Say(role, e) => {
                self.preference |= *role == Role::Rejected;
                let v = self.expr(e, flow)?;
                Some(TStmt::Say(*role, self.want(v, Ty::Text, e.pos, "a message")?))
            }
            StmtKind::Tag(name, e) => {
                let v = self.expr(e, flow)?;
                if matches!(v.ty, Ty::Row(_) | Ty::List(Elem::Row(_))) {
                    self.err(Diag::error(e.pos, "a tag cannot hold a whole bank row").hint("tag one of its columns"));
                    return None;
                }
                Some(TStmt::Tag(self.pool.text(name), v))
            }
            StmtKind::Call(name, args) => self.tool_call(name, args, pos, flow),
            StmtKind::Fire(links) => self.fire(links, pos, flow),
            StmtKind::Return(e) => {
                let v = self.expr(e, flow);
                flow.set = None;
                let Some(f) = flow.in_fn else {
                    self.err(Diag::error(pos, "`return` only works in a function").hint("to finish the sample write `-> end`"));
                    return None;
                };
                let ret = self.fns[f].as_ref().unwrap().ret;
                Some(TStmt::Return(self.want(v?, ret, e.pos, "the return value")?))
            }
            StmtKind::Break | StmtKind::Continue => {
                flow.set = None;
                let Some(l) = flow.loops.last_mut() else {
                    self.err(Diag::error(pos, "this only works inside a loop"));
                    return None;
                };
                if matches!(s.kind, StmtKind::Break) {
                    *l = true;
                    Some(TStmt::Break)
                } else {
                    Some(TStmt::Continue)
                }
            }
        }
    }

    fn loop_body(&mut self, var: &str, ty: Ty, pos: Pos, body: &[Stmt], flow: &mut Flow) -> (Option<usize>, Vec<TStmt>) {
        let slot = if var.is_empty() { None } else { self.declare(var, ty, pos) };
        let before = flow.set.clone();
        if let (Some(v), Some(s)) = (slot, &mut flow.set) {
            s.insert(v);
        }
        flow.loops.push(false);
        let body = self.block(body, flow);
        flow.loops.pop();
        flow.set = before;
        (slot, body)
    }

    fn tool_call(&mut self, name: &str, args: &[(String, Expr)], pos: Pos, flow: &mut Flow) -> Option<TStmt> {
        let vals: Vec<Option<TExpr>> = args.iter().map(|(_, e)| self.expr(e, flow)).collect();
        let Some(t) = self.tools.iter().position(|t| t.name == name) else {
            let mut d = Diag::error(pos, format!("there is no tool named `{}`", name));
            d = match nearest(name, self.tools.iter().map(|t| t.name.as_str())) {
                Some(n) => d.hint(format!("did you mean `{}`?", n)),
                None => d.hint(format!("declare it first, outside any node: tool {}(city: text) \"What it does\"", name)),
            };
            self.err(d);
            return None;
        };
        let params = self.tools[t].params.clone();
        for (n, e) in args {
            if !params.iter().any(|p| p.0 == *n) {
                let d = Diag::error(e.pos, format!("tool `{}` has no parameter `{}`", name, n));
                self.err(d.hint(format!("it takes: {}", params.iter().map(|p| p.0.as_str()).collect::<Vec<_>>().join(", "))));
                return None;
            }
        }
        let mut out = vec![];
        for (p, ty) in &params {
            let Some(i) = args.iter().position(|a| a.0 == *p) else {
                self.err(Diag::error(pos, format!("this call to `{}` is missing `{}`", name, p)));
                return None;
            };
            let v = vals[i].clone()?;
            out.push(self.want(v, *ty, args[i].1.pos, &format!("`{}`", p))?);
        }
        Some(TStmt::Call(t, out))
    }

    fn fire(&mut self, links: &[Link], pos: Pos, flow: &mut Flow) -> Option<TStmt> {
        let set = flow.set.clone().unwrap_or_default();
        let mut out = vec![];
        let mut ok = true;
        for l in links {
            let target = if l.target == "end" {
                None
            } else {
                match self.nodes.get(&l.target) {
                    Some(i) => Some(*i),
                    None => {
                        self.unknown_node(&l.target, l.pos);
                        ok = false;
                        continue;
                    }
                }
            };
            self.weight_prefix = format!("{}->{}", self.prog.nodes[self.node_now].name, l.target);
            let when = l.when.as_ref().map(|e| self.cond(e, flow));
            let act = match &l.act {
                Activation::None => Some(TExpr::real(0.0, l.pos.line)),
                Activation::Share(p, false) => Some(TExpr::real((p / 100.0).ln(), l.pos.line)),
                Activation::Share(p, true) => Some(self.weight((p / 100.0).ln(), l.pos.line)),
                Activation::Expr(e) => {
                    flow.learnable = true;
                    let v = self.expr(e, flow);
                    flow.learnable = false;
                    v.and_then(|v| self.want_number(v, e.pos, "an activation"))
                }
            };
            flow.exits.push((target, set.clone()));
            let id = self.links.len();
            self.links.push((self.node_now, target));
            match (when, act) {
                (Some(None), _) | (_, None) => ok = false,
                (w, Some(act)) => out.push(TLink { target, when: w.flatten(), act, id }),
            }
        }
        flow.set = None;
        ok.then_some(TStmt::Fire(out, pos.line))
    }

    // ---- expressions ----

    fn weight(&mut self, init: f64, line: u32) -> TExpr {
        let i = self.weights.len();
        self.weights.push((self.weight_prefix.clone(), init));
        TExpr::new(TK::Weight(i), Ty::Real, line)
    }

    fn need(&mut self, slot: usize, pos: Pos, flow: &mut Flow) {
        if let Some(s) = &flow.set {
            if !s.contains(&slot) {
                flow.needs.push((slot, pos));
            }
        }
    }

    /// Checks a value against the type it must have, widening int to real.
    fn want(&mut self, e: TExpr, ty: Ty, pos: Pos, what: &str) -> Option<TExpr> {
        let e = match convert(e, ty) {
            Ok(e) => return Some(e),
            Err(e) => e,
        };
        if ty == Ty::Real && e.ty == Ty::Bool && what == "a reward" {
            return Some(widen(e));
        }
        let d = Diag::error(pos, format!("{} must be {}, but this is {}", what, ty.name(), e.ty.name()));
        self.err(match (ty, e.ty) {
            (Ty::Int, Ty::Real) => d.hint("round(x), floor(x) or int(x) make an int; `//` divides ints and gives an int"),
            (Ty::Text, Ty::Row(_)) => d.hint("use one of its columns, like it.name"),
            (Ty::Text, _) => d.hint("put it in text: \"{value}\""),
            _ => d,
        });
        None
    }

    fn want_number(&mut self, e: TExpr, pos: Pos, what: &str) -> Option<TExpr> {
        if e.ty == Ty::Bool {
            return Some(widen(e));
        }
        self.want(e, Ty::Real, pos, what)
    }

    fn unknown_name(&mut self, name: &str, pos: Pos) {
        if self.broken.contains(name) {
            return;
        }
        let known: Vec<String> = self
            .vars
            .keys()
            .chain(self.consts.keys())
            .cloned()
            .chain(self.banks.iter().map(|b| b.name.clone()))
            .chain(self.prog.neurons.iter().map(|n| n.name.clone()))
            .collect();
        let mut d = Diag::error(pos, format!("nothing named `{}` is set here", name));
        if let Some(n) = nearest(name, known.iter().map(|s| s.as_str())) {
            d = d.hint(format!("did you mean `{}`?", n));
        } else if self.nodes.contains_key(name) {
            d = d.hint("that is a node; jump to it with `->`");
        }
        self.err(d);
        self.broken.insert(name.to_string());
    }

    /// Compiled neurons for `name`, checking it on first use. Dependencies always come out first.
    fn neuron(&mut self, name: &str, pos: Pos, flow: &mut Flow) -> Option<Option<(usize, usize)>> {
        let prog = self.prog;
        let Some(i) = prog.neurons.iter().position(|n| n.name == name) else { return None };
        if flow.in_fn.is_some() {
            self.err(Diag::error(pos, "functions cannot read neurons").hint("pass the value in as a parameter"));
            return Some(None);
        }
        let decl = &prog.neurons[i];
        let width = decl.width.unwrap_or(1);
        match self.neuron_state[i] {
            NeuronState::Done(_) => {}
            NeuronState::Broken => return Some(None),
            NeuronState::Busy => {
                self.err(
                    Diag::error(pos, format!("neuron `{}` ends up feeding itself", name))
                        .hint("for a loop through time, save it in a node with `let last = ...` and read `last` in the neuron"),
                );
                return Some(None);
            }
            NeuronState::Waiting => {
                self.neuron_state[i] = NeuronState::Busy;
                let saved = std::mem::take(&mut self.weight_prefix);
                let mut units = vec![];
                for u in 0..width {
                    self.weight_prefix = if decl.width.is_some() { format!("{}[{}]", name, u) } else { name.to_string() };
                    let first = self.weights.len();
                    let mut inner = Flow::new(None);
                    inner.in_neuron = true;
                    inner.learnable = true;
                    inner.set = Some(Set::new());
                    let e = self.expr(&decl.expr, &mut inner).and_then(|e| self.want_number(e, decl.expr.pos, "a neuron"));
                    let Some(e) = e else { break };
                    let mut vars: Set = inner.needs.iter().map(|n| n.0).collect();
                    collect_neurons(&e, &mut |n| vars.extend(self.neuron_vars[n].iter().copied()));
                    self.spread_weights(first, width);
                    units.push((e, vars));
                }
                self.weight_prefix = saved;
                if units.len() != width {
                    self.neuron_state[i] = NeuronState::Broken;
                    return Some(None);
                }
                self.neuron_state[i] = NeuronState::Done(self.neurons.len());
                for (expr, vars) in units {
                    self.neurons.push(Neuron { name: name.to_string(), expr });
                    self.neuron_vars.push(vars);
                }
            }
        }
        let NeuronState::Done(first) = self.neuron_state[i] else { unreachable!() };
        for n in first..first + width {
            for v in self.neuron_vars[n].clone() {
                self.need(v, pos, flow);
            }
        }
        Some(Some((first, width)))
    }

    /// Dense weights inside neurons start small and different, or the units of a layer would all learn the same thing.
    fn spread_weights(&mut self, first: usize, width: usize) {
        let fan = (self.weights.len() - first + width) as f64;
        for i in first..self.weights.len() {
            if self.weights[i].1.is_nan() {
                let u = (rt::mix(i as u64 + 1) >> 11) as f64 / (1u64 << 53) as f64;
                self.weights[i].1 = (2.0 * u - 1.0) * (6.0 / fan).sqrt();
            }
        }
    }

    fn name(&mut self, name: &str, pos: Pos, flow: &mut Flow) -> Option<TExpr> {
        let line = pos.line;
        if let Some((slot, ty)) = self.vars.get(name).copied() {
            self.need(slot, pos, flow);
            return Some(TExpr::new(TK::Var(slot), ty, line));
        }
        if let Some(c) = self.consts.get(name) {
            return Some(TExpr { line, ..c.clone() });
        }
        if let Some(b) = self.banks.iter().find(|b| b.name == name) {
            return Some(TExpr::new(TK::Const(b.list), Ty::List(b.elem), line));
        }
        if let Some(n) = self.neuron(name, pos, flow) {
            let (first, _) = n?;
            if self.prog.neurons.iter().any(|n| n.name == name && n.width.is_some()) {
                self.err(
                    Diag::error(pos, format!("`{}` is a whole layer", name)).hint(format!("read all of it with ~({}), or one unit with {}[0]", name, name)),
                );
                return None;
            }
            return Some(TExpr::new(TK::Neuron(first), Ty::Real, line));
        }
        self.unknown_name(name, pos);
        None
    }

    fn expr(&mut self, e: &Expr, flow: &mut Flow) -> Option<TExpr> {
        let pos = e.pos;
        let line = pos.line;
        Some(match &e.kind {
            ExprKind::Int(n) => TExpr::int(*n, line),
            ExprKind::Real(x) => TExpr::real(*x, line),
            ExprKind::Bool(b) => TExpr::new(TK::Const(*b as u64), Ty::Bool, line),
            ExprKind::Text(parts) => self.text(parts, line, flow)?,
            ExprKind::Name(n) => self.name(n, pos, flow)?,
            ExprKind::Neg(a) => {
                let v = self.expr(a, flow)?;
                if !matches!(v.ty, Ty::Int | Ty::Real) {
                    self.err(Diag::error(pos, format!("cannot negate {}", v.ty.name())));
                    return None;
                }
                let ty = v.ty;
                TExpr::new(TK::Neg(Box::new(v)), ty, line)
            }
            ExprKind::Not(a) => TExpr::new(TK::Not(Box::new(self.cond(a, flow)?)), Ty::Bool, line),
            ExprKind::If(c, a, b) => {
                let c = self.cond(c, flow);
                let (a, b2) = (self.expr(a, flow), self.expr(b, flow));
                let (c, mut a, mut b2) = (c?, a?, b2?);
                if a.ty == Ty::Int && b2.ty == Ty::Real {
                    a = widen(a);
                } else if a.ty == Ty::Real && b2.ty == Ty::Int {
                    b2 = widen(b2);
                }
                if a.ty != b2.ty {
                    self.err(Diag::error(pos, format!("the two sides of this `if` are {} and {}", a.ty.name(), b2.ty.name())));
                    return None;
                }
                let ty = a.ty;
                TExpr::new(TK::If(Box::new(c), Box::new(a), Box::new(b2)), ty, line)
            }
            ExprKind::Bin(op, a, b) => {
                let (x, y) = (self.expr(a, flow), self.expr(b, flow));
                self.binary(*op, x?, y?, pos)?
            }
            ExprKind::Weight(init) => {
                self.weights_allowed(pos, flow)?;
                self.weight(*init, line)
            }
            ExprKind::Dense(inputs) => {
                self.weights_allowed(pos, flow)?;
                let mut feats = vec![];
                for i in inputs {
                    if let ExprKind::Name(n) = &i.kind {
                        if self.prog.neurons.iter().any(|d| d.name == *n && d.width.is_some()) && !self.vars.contains_key(n) {
                            let (first, width) = self.neuron(n, i.pos, flow)??;
                            feats.extend((first..first + width).map(|k| TExpr::new(TK::Neuron(k), Ty::Real, line)));
                            continue;
                        }
                    }
                    let v = self.expr(i, flow)?;
                    feats.push(self.want_number(v, i.pos, "a neuron input")?);
                }
                // NaN marks "pick a starting value"; links start at zero, neurons get spread out.
                let start = if flow.in_neuron { f64::NAN } else { 0.0 };
                let mut sum = self.weight(0.0, line);
                for x in feats {
                    let w = self.weight(start, line);
                    sum = TExpr::bin(Op::Add, sum, TExpr::bin(Op::Mul, w, x));
                }
                sum
            }
            ExprKind::Field(a, col) => {
                let v = self.expr(a, flow)?;
                let Ty::Row(b) = v.ty else {
                    self.err(Diag::error(pos, format!("{} has no columns", v.ty.name())).hint("only rows picked from a bank with named columns do"));
                    return None;
                };
                let bank = &self.banks[b as usize];
                match bank.cols.iter().find(|c| c.0 == *col) {
                    Some((_, elem, base)) => TExpr::new(TK::Field(*base, Box::new(v)), elem.ty(), line),
                    None => {
                        let cols: Vec<&str> = bank.cols.iter().map(|c| c.0.as_str()).collect();
                        let d = Diag::error(pos, format!("bank `{}` has no column `{}`", bank.name, col)).hint(format!("it has: {}", cols.join(", ")));
                        self.err(d);
                        return None;
                    }
                }
            }
            ExprKind::Index(a, i) => {
                if let ExprKind::Name(n) = &a.kind {
                    if let Some(d) = self.prog.neurons.iter().find(|d| d.name == *n) {
                        if let (Some(w), ExprKind::Int(k)) = (d.width, &i.kind) {
                            let (first, _) = self.neuron(n, pos, flow)??;
                            if *k < 0 || *k as usize >= w {
                                self.err(Diag::error(i.pos, format!("layer `{}` has units 0 to {}", n, w - 1)));
                                return None;
                            }
                            return Some(TExpr::new(TK::Neuron(first + *k as usize), Ty::Real, line));
                        }
                        self.err(Diag::error(i.pos, "a layer unit is chosen by a fixed number, like h[0]"));
                        return None;
                    }
                }
                let (v, i2) = (self.expr(a, flow), self.expr(i, flow));
                let (v, i2) = (v?, i2?);
                let i2 = self.want(i2, Ty::Int, i.pos, "a position")?;
                match v.ty {
                    Ty::List(e) => TExpr::new(TK::Index(Box::new(v), Box::new(i2)), e.ty(), line),
                    Ty::Text => TExpr::new(TK::Helper(rt::text_at, vec![v, i2]), Ty::Text, line),
                    t => {
                        self.err(Diag::error(pos, format!("cannot take a position from {}", t.name())));
                        return None;
                    }
                }
            }
            ExprKind::List(items) => {
                if let [Expr { kind: ExprKind::Name(n), .. }] = items.as_slice() {
                    if let Some(t) = crate::parser::type_name(n) {
                        let empty = self.pool.list(&[]);
                        return Some(TExpr::new(TK::Const(empty), ty_of(TypeExpr { base: t, list: true }), line));
                    }
                }
                if items.is_empty() {
                    self.err(Diag::error(pos, "an empty list needs a type").hint("write [int], [real], [text] or [bool]"));
                    return None;
                }
                let vals: Vec<Option<TExpr>> = items.iter().map(|i| self.expr(i, flow)).collect();
                let mut vals: Vec<TExpr> = vals.into_iter().collect::<Option<_>>()?;
                if vals.iter().any(|v| v.ty == Ty::Real) {
                    vals = vals.into_iter().map(|v| if v.ty == Ty::Int { widen(v) } else { v }).collect();
                }
                let ty = vals[0].ty;
                if let Some(k) = vals.iter().position(|v| v.ty != ty) {
                    self.err(Diag::error(items[k].pos, format!("this list mixes {} and {}", ty.name(), vals[k].ty.name())));
                    return None;
                }
                let Some(elem) = ty.elem() else {
                    self.err(Diag::error(pos, "lists of lists are not supported").hint("keep one flat list and work out positions, or use a function"));
                    return None;
                };
                TExpr::new(TK::List(vals), Ty::List(elem), line)
            }
            ExprKind::Call(name, args) => {
                let vals: Vec<Option<TExpr>> = args.iter().map(|a| self.expr(a, flow)).collect();
                let vals: Vec<TExpr> = vals.into_iter().collect::<Option<_>>()?;
                self.call(name, vals, args, pos, flow)?
            }
        })
    }

    fn weights_allowed(&mut self, pos: Pos, flow: &Flow) -> Option<()> {
        if !flow.learnable {
            self.err(Diag::error(pos, "a learnable `~` value only works in a neuron, a layer, or a link's activation"));
            return None;
        }
        Some(())
    }

    fn text(&mut self, parts: &[TextPart], line: u32, flow: &mut Flow) -> Option<TExpr> {
        let mut out = vec![];
        let mut ok = true;
        for p in parts {
            match p {
                TextPart::Lit(s) => out.push(TExpr::new(TK::Const(self.pool.text(s)), Ty::Text, line)),
                TextPart::Expr(e, fmt) => {
                    let v = self.expr(e, flow).and_then(|v| match fmt {
                        None => self.to_text(v, e.pos),
                        Some(f) => self.formatted(v, f, e.pos),
                    });
                    match v {
                        Some(v) => out.push(v),
                        None => ok = false,
                    }
                }
            }
        }
        if !ok {
            return None;
        }
        Some(match out.len() {
            0 => TExpr::new(TK::Const(self.pool.text("")), Ty::Text, line),
            1 => out.pop().unwrap(),
            _ => TExpr::new(TK::Concat(out), Ty::Text, line),
        })
    }

    fn to_text(&mut self, v: TExpr, pos: Pos) -> Option<TExpr> {
        if v.ty == Ty::Text {
            return Some(v);
        }
        if let Ty::Row(b) | Ty::List(Elem::Row(b)) = v.ty {
            let cols: Vec<&str> = self.banks[b as usize].cols.iter().map(|c| c.0.as_str()).collect();
            let d = Diag::error(pos, "a whole bank row cannot be written as text").hint(format!("use a column: {}", cols.join(", ")));
            self.err(d);
            return None;
        }
        let (line, code) = (v.line, TExpr::int(v.ty.code() as i64, v.line));
        Some(TExpr::new(TK::Helper(rt::to_text, vec![v, code]), Ty::Text, line))
    }

    /// `:.2` decimals, `:,` thousands commas, `:02` zero-padded width; they combine as `:,.2`.
    fn formatted(&mut self, v: TExpr, fmt: &str, pos: Pos) -> Option<TExpr> {
        let mut s = fmt.trim();
        let mut spec = 0u64;
        if let Some(rest) = s.strip_prefix(',') {
            spec |= 1 << 16;
            s = rest;
        }
        let (width, dec) = match s.split_once('.') {
            Some((w, d)) => (w, Some(d.trim_end_matches('f'))),
            None => (s, None),
        };
        let mut good = !fmt.trim().is_empty();
        if !width.is_empty() {
            match width.strip_prefix('0').and_then(|w| w.parse::<u64>().ok()) {
                Some(w) if w <= 100 => spec |= w << 8,
                _ => good = false,
            }
        }
        if let Some(d) = dec {
            match d.parse::<u64>() {
                Ok(d) if d <= 50 => spec |= d + 1,
                _ => good = false,
            }
        }
        if !good {
            self.err(Diag::error(pos, format!("unknown number format `:{}`", fmt)).hint("formats are :.2 (decimals), :, (commas), :,.2 (both) and :02 (zero-padded)"));
            return None;
        }
        if !matches!(v.ty, Ty::Int | Ty::Real) {
            self.err(Diag::error(pos, format!("formats like `:{}` only work on numbers, but this is {}", fmt, v.ty.name())));
            return None;
        }
        let line = v.line;
        let (spec, code) = (TExpr::int(spec as i64, line), TExpr::int(v.ty.code() as i64, line));
        Some(TExpr::new(TK::Helper(rt::fmt_num, vec![v, spec, code]), Ty::Text, line))
    }

    fn binary(&mut self, op: BinOp, mut a: TExpr, mut b: TExpr, pos: Pos) -> Option<TExpr> {
        let line = pos.line;
        let bx = Box::new;
        let done = |k, t| Some(TExpr::new(k, t, line));
        match op {
            BinOp::And | BinOp::Or => {
                let a = self.want(a, Ty::Bool, pos, "each side of and/or")?;
                let b = self.want(b, Ty::Bool, pos, "each side of and/or")?;
                return done(if op == BinOp::And { TK::And(bx(a), bx(b)) } else { TK::Or(bx(a), bx(b)) }, Ty::Bool);
            }
            BinOp::In => {
                return match (a.ty, b.ty) {
                    (Ty::Text, Ty::Text) => done(TK::Helper(rt::text_has, vec![b, a]), Ty::Bool),
                    (t, Ty::List(e)) if t == e.ty() || (t == Ty::Int && e == Elem::Real) => {
                        let a = if t != e.ty() { widen(a) } else { a };
                        done(TK::Helper(rt::list_has, vec![b, a, TExpr::int(e.code() as i64, line)]), Ty::Bool)
                    }
                    (x, y) => {
                        self.err(Diag::error(pos, format!("cannot look for {} in {}", x.name(), y.name())));
                        None
                    }
                };
            }
            _ => {}
        }
        if a.ty == Ty::Int && b.ty == Ty::Real {
            a = widen(a);
        } else if a.ty == Ty::Real && b.ty == Ty::Int {
            b = widen(b);
        }
        let ty = a.ty;
        let same = a.ty == b.ty;
        let cmp = match op {
            BinOp::Eq => Some(Cmp::Eq),
            BinOp::Ne => Some(Cmp::Ne),
            BinOp::Lt => Some(Cmp::Lt),
            BinOp::Le => Some(Cmp::Le),
            BinOp::Gt => Some(Cmp::Gt),
            BinOp::Ge => Some(Cmp::Ge),
            _ => None,
        };
        if let Some(cmp) = cmp {
            let equality = matches!(cmp, Cmp::Eq | Cmp::Ne);
            let negate = |e: TExpr| if cmp == Cmp::Ne { TExpr::new(TK::Not(bx(e)), Ty::Bool, line) } else { e };
            return match ty {
                Ty::Int | Ty::Real if same => done(TK::Cmp(cmp, bx(a), bx(b)), Ty::Bool),
                Ty::Bool | Ty::Row(_) if same && equality => done(TK::Cmp(cmp, bx(a), bx(b)), Ty::Bool),
                Ty::Text if same && equality => Some(negate(TExpr::new(TK::Helper(rt::text_eq, vec![a, b]), Ty::Bool, line))),
                Ty::Text if same => {
                    let order = TExpr::new(TK::Helper(rt::text_cmp, vec![a, b]), Ty::Int, line);
                    done(TK::Cmp(cmp, bx(order), bx(TExpr::int(0, line))), Ty::Bool)
                }
                Ty::List(e) if same && equality => {
                    let code = TExpr::int(e.code() as i64, line);
                    Some(negate(TExpr::new(TK::Helper(rt::list_eq, vec![a, b, code]), Ty::Bool, line)))
                }
                _ => {
                    self.err(Diag::error(pos, format!("cannot compare {} with {}", a.ty.name(), b.ty.name())));
                    None
                }
            };
        }
        if op == BinOp::Add && same {
            match ty {
                Ty::Text => return done(TK::Concat(vec![a, b]), Ty::Text),
                Ty::List(_) => return done(TK::Helper(rt::list_concat, vec![a, b]), ty),
                _ => {}
            }
        }
        if !same || !matches!(ty, Ty::Int | Ty::Real) {
            let d = Diag::error(pos, format!("cannot do this with {} and {}", a.ty.name(), b.ty.name()));
            self.err(match (a.ty, b.ty) {
                (Ty::Text, _) | (_, Ty::Text) if op == BinOp::Add => d.hint("put values in text with braces: \"{a} and {b}\""),
                (Ty::Text, Ty::Int) if op == BinOp::Mul => d.hint("repeat(text, n) repeats text"),
                (Ty::List(_), _) if op == BinOp::Add => d.hint("append(list, item) adds one item"),
                _ => d,
            });
            return None;
        }
        let real = ty == Ty::Real;
        match op {
            BinOp::Add => done(TK::Bin(Op::Add, bx(a), bx(b)), ty),
            BinOp::Sub => done(TK::Bin(Op::Sub, bx(a), bx(b)), ty),
            BinOp::Mul => done(TK::Bin(Op::Mul, bx(a), bx(b)), ty),
            BinOp::Div => {
                let (a, b) = if real { (a, b) } else { (widen(a), widen(b)) };
                done(TK::Bin(Op::Div, bx(a), bx(b)), Ty::Real)
            }
            BinOp::FloorDiv if real => done(TK::Helper(rt::real_floor_div, vec![a, b]), ty),
            BinOp::Mod if real => done(TK::Helper(rt::real_modulo, vec![a, b]), ty),
            BinOp::FloorDiv => done(TK::Bin(Op::FloorDiv, bx(a), bx(b)), ty),
            BinOp::Mod => done(TK::Bin(Op::Mod, bx(a), bx(b)), ty),
            BinOp::Pow if real => done(TK::Pow(bx(a), bx(b)), ty),
            BinOp::Pow => done(TK::Helper(rt::pow_int, vec![a, b]), ty),
            _ => unreachable!(),
        }
    }

    fn special_call(&mut self, name: &str, v: &[TExpr], args: &[Expr], pos: Pos) -> Option<Option<TExpr>> {
        let line = pos.line;
        let math = match name {
            "sigmoid" => Some(Math::Sigmoid),
            "tanh" => Some(Math::Tanh),
            "relu" => Some(Math::Relu),
            "exp" => Some(Math::Exp),
            "log" => Some(Math::Log),
            "sqrt" => Some(Math::Sqrt),
            "sin" => Some(Math::Sin),
            "cos" => Some(Math::Cos),
            _ => None,
        };
        if let Some(m) = math {
            if v.len() != 1 {
                self.err(Diag::error(pos, format!("{}(real) takes one value", name)));
                return Some(None);
            }
            let x = self.want_number(v[0].clone(), args[0].pos, &format!("{}'s input", name));
            return Some(x.map(|x| TExpr::new(TK::Math(m, Box::new(x)), Ty::Real, line)));
        }
        match (name, v) {
            ("abs", [x]) if x.ty == Ty::Real => Some(Some(TExpr::new(TK::Math(Math::Abs, Box::new(x.clone())), Ty::Real, line))),
            ("abs", [x]) if x.ty == Ty::Int => Some(Some(TExpr::new(TK::Helper(rt::abs_int, v.to_vec()), Ty::Int, line))),
            ("min" | "max", [_, _, ..]) => {
                if v.iter().any(|x| !matches!(x.ty, Ty::Int | Ty::Real)) {
                    self.err(Diag::error(pos, format!("{} compares numbers, or takes one list", name)));
                    return Some(None);
                }
                let real = v.iter().any(|x| x.ty == Ty::Real);
                let op = if name == "min" { Op::Min } else { Op::Max };
                let vals = v.iter().map(|x| if real && x.ty == Ty::Int { widen(x.clone()) } else { x.clone() });
                Some(vals.reduce(|a, b| TExpr::bin(op, a, b)))
            }
            ("text", [x]) => Some(self.to_text(x.clone(), args[0].pos)),
            ("json", [x]) => {
                if matches!(x.ty, Ty::Row(_) | Ty::List(Elem::Row(_))) {
                    return Some(self.to_text(x.clone(), args[0].pos));
                }
                let code = TExpr::int(x.ty.code() as i64, line);
                Some(Some(TExpr::new(TK::Helper(rt::to_json, vec![x.clone(), code]), Ty::Text, line)))
            }
            ("real", [x]) if x.ty == Ty::Real => Some(Some(x.clone())),
            ("real", [x]) if matches!(x.ty, Ty::Int | Ty::Bool) => Some(Some(widen(x.clone()))),
            ("int", [x]) if x.ty == Ty::Int => Some(Some(x.clone())),
            ("int", [x]) if x.ty == Ty::Bool => {
                let pick = |n| Box::new(TExpr::int(n, line));
                Some(Some(TExpr::new(TK::If(Box::new(x.clone()), pick(1), pick(0)), Ty::Int, line)))
            }
            ("rarity", [_] | [_, _]) => {
                if !self.in_reward {
                    self.err(Diag::error(pos, "rarity only works in a `reward`").hint("reward rarity(kind)"));
                    return Some(None);
                }
                let Some(key) = self.to_text(v[0].clone(), args[0].pos) else { return Some(None) };
                let share = match v.get(1) {
                    Some(s) => self.want(s.clone(), Ty::Real, args[1].pos, "the target share"),
                    None => Some(TExpr::real(0.0, line)),
                };
                Some(share.map(|s| TExpr::new(TK::Helper(rt::rarity, vec![key, s]), Ty::Real, line)))
            }
            _ => None,
        }
    }

    fn call(&mut self, name: &str, vals: Vec<TExpr>, args: &[Expr], pos: Pos, flow: &mut Flow) -> Option<TExpr> {
        let line = pos.line;
        if let Some(i) = self.prog.fns.iter().position(|f| f.name == name) {
            if flow.in_neuron {
                self.err(Diag::error(pos, "neurons cannot call your functions").hint("compute the value in a node with `let`, then read it here"));
                return None;
            }
            let sig = self.fns[i].as_ref().unwrap();
            let (params, ret) = (sig.params.clone(), sig.ret);
            if params.len() != vals.len() {
                self.err(Diag::error(pos, format!("`{}` takes {} values, not {}", name, params.len(), vals.len())));
                return None;
            }
            let mut out = vec![];
            for ((v, (p, ty)), a) in vals.into_iter().zip(&params).zip(args) {
                out.push(self.want(v, *ty, a.pos, &format!("`{}`", p))?);
            }
            return Some(TExpr::new(TK::CallFn(i, out), ret, line));
        }
        if let Some(r) = self.special_call(name, &vals, args, pos) {
            return r;
        }
        let overloads: Vec<&Builtin> = BUILTINS.iter().filter(|b| b.0 == name).collect();
        if overloads.is_empty() && !SPECIAL.contains(&name) {
            let known = BUILTINS.iter().map(|b| b.0).chain(SPECIAL.iter().copied()).chain(self.prog.fns.iter().map(|f| f.name.as_str()));
            let near = match name {
                "randint" | "random" | "randrange" => Some("rand"),
                "choice" | "choose" => Some("pick"),
                "str" | "string" | "format" => Some("text"),
                "print" | "emit" => Some("assistant"),
                "push" | "add" => Some("append"),
                "sorted" => Some("sort"),
                "length" | "size" => Some("len"),
                "float" => Some("real"),
                _ => nearest(name, known),
            };
            let mut d = Diag::error(pos, format!("there is no function named `{}`", name));
            if let Some(n) = near {
                d = d.hint(format!("did you mean `{}`?", n));
            }
            self.err(d);
            return None;
        }
        for b in &overloads {
            let Some((out, elem)) = fit(b, &vals, line) else { continue };
            if b.4 && flow.in_neuron {
                self.err(Diag::error(pos, format!("neurons cannot be random, so `{}` is not allowed here", name)).hint("draw it in a node with `let`"));
                return None;
            }
            let ty = match b.2 {
                'i' => Ty::Int,
                'r' => Ty::Real,
                'b' => Ty::Bool,
                't' => Ty::Text,
                'T' => Ty::List(Elem::Text),
                'I' => Ty::List(Elem::Int),
                'L' => Ty::List(elem?),
                _ => elem?.ty(),
            };
            return Some(TExpr::new(TK::Helper(b.3, out), ty, line));
        }
        let got: Vec<&str> = vals.iter().map(|v| v.ty.name()).collect();
        let sigs: Vec<String> = overloads.iter().map(|b| signature(b)).collect();
        let d = Diag::error(pos, format!("`{}` does not take ({})", name, got.join(", ")));
        self.err(if sigs.is_empty() { d.hint(format!("{} takes one number or value", name)) } else { d.hint(format!("use {}", sigs.join(" or "))) });
        None
    }
}

/// Matches arguments to one built-in, widening ints and filling in the element code.
fn fit(b: &Builtin, vals: &[TExpr], line: u32) -> Option<(Vec<TExpr>, Option<Elem>)> {
    let mut elem = None;
    let mut out = vec![];
    let mut it = vals.iter();
    for p in b.1.chars() {
        if p == 'k' {
            out.push(TExpr::int(elem.map_or(0, |e: Elem| e.code()) as i64, line));
            continue;
        }
        let v = it.next()?;
        let want = match p {
            'i' => Ty::Int,
            'r' => Ty::Real,
            'b' => Ty::Bool,
            't' => Ty::Text,
            'I' => Ty::List(Elem::Int),
            'R' => Ty::List(Elem::Real),
            'T' => Ty::List(Elem::Text),
            'L' => match v.ty {
                // Rows only make sense where order, equality and text do not matter.
                Ty::List(Elem::Row(_)) if matches!(b.0, "join" | "sort" | "min" | "max") => return None,
                Ty::List(e) => {
                    elem = Some(e);
                    v.ty
                }
                _ => return None,
            },
            _ => elem?.ty(),
        };
        out.push(convert(v.clone(), want).ok()?);
    }
    it.next().is_none().then_some((out, elem))
}

/// Whether a value of type `from` can stand in for `to`: ints for reals, alone or in lists.
fn widens(from: Ty, to: Ty) -> bool {
    matches!((from, to), (Ty::Int, Ty::Real) | (Ty::List(Elem::Int), Ty::List(Elem::Real)))
}

fn convert(e: TExpr, to: Ty) -> Result<TExpr, TExpr> {
    if e.ty == to {
        return Ok(e);
    }
    if !widens(e.ty, to) {
        return Err(e);
    }
    if to == Ty::Real {
        return Ok(widen(e));
    }
    let line = e.line;
    Ok(match e.kind {
        TK::List(items) => TExpr::new(TK::List(items.into_iter().map(widen).collect()), to, line),
        _ => TExpr::new(TK::Helper(rt::list_to_real, vec![e]), to, line),
    })
}

pub fn widen(e: TExpr) -> TExpr {
    let line = e.line;
    let mut e = TExpr::new(TK::ToReal(Box::new(e)), Ty::Real, line);
    fold::fold(&mut e, None, &[]);
    e
}

fn parser_type(name: &str) -> bool {
    crate::parser::type_name(name).is_some()
}

pub fn collect_neurons(e: &TExpr, go: &mut dyn FnMut(usize)) {
    if let TK::Neuron(n) = e.kind {
        go(n);
    }
    for c in e.children() {
        collect_neurons(c, go);
    }
}

fn writes(b: &[TStmt]) -> bool {
    b.iter().any(|s| match s {
        TStmt::Say(..) | TStmt::Call(..) => true,
        TStmt::If(_, a, b) => writes(a) || writes(b),
        TStmt::While(_, b, _) | TStmt::ForRange { body: b, .. } | TStmt::ForIn { body: b, .. } => writes(b),
        _ => false,
    })
}
