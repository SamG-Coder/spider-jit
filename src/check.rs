//! Syntax tree to typed program. Finds every mistake it can in one go.
//!
//! Nodes can jump to each other in any order, so whether a variable is set is worked out
//! over the whole jump graph: it must be set on every path that leads to its use.

use crate::ast::*;
use crate::diag::{nearest, Diag, Pos};
use crate::fold;
use crate::ir::*;
use crate::mirror::{address, assigned, calls, mentions, set_outside_counting, usable_name, Piece, Writer};
use crate::runtime::{self as rt, Helper};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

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

/// What the checker needs to know while inside a mirror.
#[derive(Clone)]
struct Mirrored {
    code: String,
    out: Option<usize>,
    steps: Option<usize>,
    /// Slot holding the line number the block starts on.
    line: usize,
    lines: HashMap<usize, usize>,
    conds: HashMap<usize, Vec<Piece>>,
}

/// Where we are while walking one body.
#[derive(Clone)]
struct Flow {
    in_fn: Option<usize>,
    in_neuron: bool,
    /// `~` is allowed: only where the JIT can work out a gradient.
    learnable: bool,
    /// Variables certainly set by this body so far; `None` once this point cannot be reached.
    set: Option<Set>,
    /// Uses that rely on another node having set the variable.
    needs: Vec<(usize, Pos)>,
    /// Code variables this body has started afresh: nothing in them is defined any more.
    restarted: BTreeSet<String>,
    /// Jumps out: target node (`None` = end), what this body had set by then, and what it restarted.
    exits: Vec<(Option<usize>, Set, BTreeSet<String>)>,
    loops: Vec<bool>,
}

impl Flow {
    fn new(in_fn: Option<usize>) -> Flow {
        Flow { in_fn, in_neuron: false, learnable: false, set: Some(Set::new()), needs: vec![], restarted: BTreeSet::new(), exits: vec![], loops: vec![] }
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
    in_function: bool,
    // ---- mirrors ----
    /// Set while checking code that must follow another language's rules.
    lang: Option<Lang>,
    mirror: Option<Mirrored>,
    /// Variables that belong to mirrored code, and those with a `name` statement.
    mirrored: HashSet<String>,
    renamed: BTreeSet<String>,
    /// Mirrored variables set by anything other than a counting loop.
    also_set: HashSet<String>,
    /// The different headers (language, out, slip, steps) of the mirrors on each code variable.
    headers: HashMap<String, Vec<Header>>,
    /// Per node and code variable, the mirror that no other mirror can follow.
    last_mirrors: HashSet<(usize, String, Pos)>,
    /// "x is defined in code c", kept as a made-up variable so the path checks cover it.
    facts: HashMap<(String, String), usize>,
    fact_code: HashMap<usize, String>,
    kinds: HashMap<usize, Ty>,
    lang_fns: HashMap<(usize, Lang), usize>,
    extra_fns: Vec<Option<Func>>,
    init: Vec<TStmt>,
}

type Header = (Lang, Option<String>, Option<String>, Option<String>);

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
        in_function: false,
        lang: None,
        mirror: None,
        mirrored: HashSet::new(),
        renamed: BTreeSet::new(),
        also_set: HashSet::new(),
        headers: HashMap::new(),
        last_mirrors: HashSet::new(),
        facts: HashMap::new(),
        fact_code: HashMap::new(),
        kinds: HashMap::new(),
        lang_fns: HashMap::new(),
        extra_fns: vec![],
        init: vec![],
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
        for n in &prog.nodes {
            self.find_mirrors(&n.body);
        }
        self.find_last_mirrors();
        let mut fns: Vec<Func> = prog.fns.iter().enumerate().map(|(i, f)| self.function(i, f)).collect();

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
            for (t, _, _) in &flow.exits {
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
            for (t, set, restarted) in &bodies[i].as_ref().unwrap().1.exits {
                let Some(t) = *t else { continue };
                let alive = |v: &usize| self.fact_code.get(v).is_none_or(|c| !restarted.contains(c));
                let out: Set = base.iter().copied().filter(alive).chain(set.iter().copied()).collect();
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
                        if let Some((what, code)) = name.split_once('\0') {
                            self.diags.push(undefined_in_mirror(*pos, what, code));
                            continue;
                        }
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
        if let Some(mix) = &prog.mix {
            let name = self.pool.text(&mix.tag);
            if !bodies.iter().flatten().any(|(b, _)| tags(b, name)) {
                self.err(Diag::error(mix.pos, format!("nothing sets the tag `{}` this mix is about", mix.tag)).hint(format!("write `tag {} = ...` in a node", mix.tag)));
            }
        }
        if self.diags.iter().any(|d| !d.warning) {
            return None;
        }
        fns.extend(std::mem::take(&mut self.extra_fns).into_iter().flatten());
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
            mix: prog.mix.clone(),
            share: prog.share.unwrap_or(1.0),
            init: std::mem::take(&mut self.init),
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
        let outer = (std::mem::replace(&mut self.in_function, true), self.mirror.take());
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
        (self.in_function, self.mirror) = outer;
        let shallow = self.lang.is_some();
        Func { name: f.name.clone(), params: f.params.len(), slots, ret: ty_of(f.ret), shallow, body, line: f.pos.line }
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
        if !self.in_function && self.lang.is_none() && self.mirrored.contains(name) {
            self.broken.insert(name.to_string());
            self.err(
                Diag::error(pos, format!("`{}` belongs to mirrored code, so only a mirror can change it", name))
                    .hint("use another name out here; a mirror writes outside values in as literals"),
            );
            return None;
        }
        if self.lang.is_some() && !usable_name(name) {
            self.err(Diag::error(pos, format!("`{}` already means something in Python or JavaScript", name)).hint("choose another name in mirrored code"));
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
        self.no_quiet_widening(v.ty, self.vars[name].1, pos)?;
        let v = convert(v, self.vars[name].1).ok()?;
        if let Some(s) = &mut flow.set {
            s.insert(slot);
        }
        self.define(name, flow);
        Some(TStmt::Let(slot, v))
    }

    /// Python tells 5 and 5.0 apart, so mirrored code has to say which it means.
    fn no_quiet_widening(&mut self, from: Ty, to: Ty, pos: Pos) -> Option<()> {
        if self.lang == Some(Lang::Python) && widens(from, to) {
            self.err(Diag::error(pos, "this is an int where the mirrored code needs a real, and Python would print them differently").hint("write 5.0, or real(x)"));
            return None;
        }
        Some(())
    }

    fn cond(&mut self, e: &Expr, flow: &mut Flow) -> Option<TExpr> {
        let c = self.expr(e, flow)?;
        self.want(c, Ty::Bool, e.pos, "a condition")
    }

    fn stmt(&mut self, s: &Stmt, flow: &mut Flow) -> Option<TStmt> {
        let made = self.stmt_inner(s, flow)?;
        let line = s.pos.line;
        let fresh = match &s.kind {
            StmtKind::Let(n, _) | StmtKind::Set(n, None, _) if !self.in_function && self.headers.contains_key(n) => Some(n),
            _ => None,
        };
        if let Some(code) = fresh {
            // The code starts again, so nothing is defined in it and no slip has been placed.
            if !flow.loops.is_empty() {
                self.err(Diag::error(s.pos, format!("mirrored code in `{}` cannot be started afresh inside a loop", code)).hint("loop over nodes instead, or use `+=`"));
            }
            let facts = &self.fact_code;
            if let Some(set) = &mut flow.set {
                set.retain(|v| facts.get(v) != Some(code));
            }
            flow.restarted.insert(code.clone());
            let mut all = vec![made];
            let placed = self.hidden(&format!("\0placed@{}", code), Ty::Int);
            all.push(TStmt::Let(placed, TExpr::int(0, line)));
            if self.headers[code].len() > 1 {
                let head = self.hidden(&format!("\0head@{}", code), Ty::Int);
                all.push(TStmt::Let(head, TExpr::int(0, line)));
            }
            for n in self.renamed.clone() {
                let used = self.hidden(&format!("{}\0used", n), Ty::Int);
                all.push(TStmt::Let(used, TExpr::int(0, line)));
            }
            return Some(TStmt::Block(all));
        }
        match (&s.kind, self.mirror.clone()) {
            (StmtKind::Let(n, _) | StmtKind::Set(n, ..), Some(m)) if m.steps.is_some() => {
                let note = self.assignment_step(&m, s, n);
                Some(TStmt::Block(vec![made, note]))
            }
            _ => Some(made),
        }
    }

    fn stmt_inner(&mut self, s: &Stmt, flow: &mut Flow) -> Option<TStmt> {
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
                StmtKind::Mirror(_) => "a mirror",
                StmtKind::Rename(..) => "name",
                StmtKind::Solve { .. } => "solve",
                StmtKind::Print(_) => "print",
                StmtKind::Use(_) => "use",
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
                        let old = self.name(name, pos, flow);
                        let v = self.expr(e, flow);
                        self.binary(*op, old?, v?, pos)?
                    }
                };
                self.assign(name, v, pos, flow)
            }
            StmtKind::If(c0, a, b) => {
                let c = self.cond(c0, flow);
                let before = flow.set.clone();
                let mut a = self.block(a, flow);
                let after_a = std::mem::replace(&mut flow.set, before);
                let mut b = self.block(b, flow);
                if let Some(m) = self.mirror.clone().filter(|m| m.steps.is_some()) {
                    a.insert(0, self.condition_step(&m, s, c0, true));
                    b.insert(0, self.condition_step(&m, s, c0, false));
                }
                flow.set = match (after_a, flow.set.take()) {
                    (Some(x), Some(y)) => Some(x.intersection(&y).copied().collect()),
                    (x, y) => x.or(y),
                };
                Some(TStmt::If(c?, a, b))
            }
            StmtKind::While(c0, body) => {
                let c = self.cond(c0, flow);
                let before = flow.set.clone();
                flow.loops.push(false);
                let body = self.block(body, flow);
                let breaks = flow.loops.pop().unwrap();
                let forever = matches!(&c, Some(c) if matches!(c.kind, TK::Const(1))) && !breaks;
                flow.set = if forever { None } else { before };
                if let Some(m) = self.mirror.clone().filter(|m| m.steps.is_some()) {
                    let (yes, no) = (self.condition_step(&m, s, c0, true), self.condition_step(&m, s, c0, false));
                    let mut all = vec![TStmt::If(c?, vec![yes], vec![no, TStmt::Break])];
                    all.extend(body);
                    return Some(TStmt::While(TExpr::new(TK::Const(1), Ty::Bool, line), all, line));
                }
                Some(TStmt::While(c?, body, line))
            }
            StmtKind::ForRange { var, lo, hi, inclusive, body } => {
                let a = self.expr(lo, flow).and_then(|e| self.want(e, Ty::Int, lo.pos, "a loop bound"));
                let b = self.expr(hi, flow).and_then(|e| self.want(e, Ty::Int, hi.pos, "a loop bound"));
                let name = var;
                let (var, mut body) = self.loop_body(var, Ty::Int, pos, body, flow);
                self.loop_step(s, name, &mut body);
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
                let name = var;
                let (var, mut body) = self.loop_body(var, e.ty(), pos, body, flow);
                self.loop_step(s, name, &mut body);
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
            StmtKind::Mirror(m) => self.mirror_block(m, pos, flow),
            StmtKind::Rename(var, e) => self.rename(var, e, pos, flow),
            StmtKind::Solve { count, vars, rules } => self.solve(count, vars, rules, pos, flow),
            StmtKind::Print(args) => self.print(s, args, flow),
            StmtKind::Use(f) => {
                let (Some(m), Some(lang)) = (self.mirror.clone(), self.lang) else {
                    self.err(Diag::error(pos, "`use` only works inside a mirror"));
                    return None;
                };
                let Some(i) = self.prog.fns.iter().position(|x| x.name == *f) else {
                    self.err(Diag::error(pos, format!("there is no function named `{}`", f)));
                    return None;
                };
                for i in self.with_helpers(i) {
                    self.lang_fn(i, lang);
                    let fact = self.fact(&format!("{}()", self.prog.fns[i].name), &m.code);
                    if let Some(set) = &mut flow.set {
                        set.insert(fact);
                    }
                }
                Some(TStmt::Block(vec![]))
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
        if slot.is_some() {
            self.define(var, flow);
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
            flow.exits.push((target, set.clone(), flow.restarted.clone()));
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
                match self.fact_code.get(&slot) {
                    Some(code) if flow.restarted.contains(code) => {
                        let what = self.var_names[slot].split('\0').next().unwrap_or("").to_string();
                        self.diags.push(undefined_in_mirror(pos, &what, code));
                    }
                    _ => flow.needs.push((slot, pos)),
                }
            }
        }
    }

    /// Checks a value against the type it must have, widening int to real.
    fn want(&mut self, e: TExpr, ty: Ty, pos: Pos, what: &str) -> Option<TExpr> {
        self.no_quiet_widening(e.ty, ty, pos)?;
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
            if let Some(m) = &self.mirror {
                if self.mirrored.contains(name) {
                    let code = m.code.clone();
                    let fact = self.fact(name, &code);
                    self.need(fact, pos, flow);
                }
            }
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
        let v = self.expr_inner(e, flow);
        if let (Some(_), Some(v)) = (self.lang, &v) {
            self.kinds.insert(address(e), v.ty);
        }
        v
    }

    fn js(&self) -> bool {
        self.lang == Some(Lang::JavaScript)
    }

    /// Int to real, by the rules of the language being mirrored if any.
    fn widen(&self, e: TExpr) -> TExpr {
        if self.lang.is_some() && e.ty == Ty::Int && !matches!(e.kind, TK::Const(_)) {
            let line = e.line;
            return TExpr::new(TK::Helper(rt::exact_real, vec![e]), Ty::Real, line);
        }
        widen(e)
    }

    fn expr_inner(&mut self, e: &Expr, flow: &mut Flow) -> Option<TExpr> {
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
                if self.js() && ty == Ty::Int {
                    return Some(TExpr::new(TK::Helper(rt::js_neg, vec![v]), ty, line));
                }
                TExpr::new(TK::Neg(Box::new(v)), ty, line)
            }
            ExprKind::Not(a) => TExpr::new(TK::Not(Box::new(self.cond(a, flow)?)), Ty::Bool, line),
            ExprKind::If(c, a, b) => {
                let c = self.cond(c, flow);
                let (a, b2) = (self.expr(a, flow), self.expr(b, flow));
                let (c, mut a, mut b2) = (c?, a?, b2?);
                self.no_quiet_widening(a.ty, b2.ty, pos)?;
                self.no_quiet_widening(b2.ty, a.ty, pos)?;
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
                    if let Some(k) = vals.iter().position(|v| v.ty == Ty::Int) {
                        self.no_quiet_widening(Ty::Int, Ty::Real, items[k].pos)?;
                    }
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
        if let Some(l) = self.lang {
            return self.foreign(v, flags(l), pos);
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
        if self.lang.is_some() {
            spec |= 1 << 17;
        }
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
            a = self.widen(a);
        } else if a.ty == Ty::Real && b.ty == Ty::Int {
            b = self.widen(b);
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
        if self.js() && !real {
            let whole = |e| Some(TExpr::new(TK::Helper(rt::js_int, vec![e]), Ty::Int, line));
            match op {
                BinOp::Add => return whole(TExpr::new(TK::Bin(Op::Add, bx(a), bx(b)), ty, line)),
                BinOp::Sub => return whole(TExpr::new(TK::Bin(Op::Sub, bx(a), bx(b)), ty, line)),
                BinOp::Pow => return whole(TExpr::new(TK::Helper(rt::pow_int, vec![a, b]), ty, line)),
                BinOp::Mul => return done(TK::Helper(rt::js_mul, vec![a, b, TExpr::int(rt::IS_TIMES, line)]), ty),
                BinOp::FloorDiv => return done(TK::Helper(rt::js_floor_div, vec![a, b, TExpr::int(rt::IS_DIVIDE, line)]), ty),
                BinOp::Mod => return done(TK::Helper(rt::js_rem, vec![a, b]), ty),
                _ => {}
            }
        }
        match op {
            BinOp::Add => done(TK::Bin(Op::Add, bx(a), bx(b)), ty),
            BinOp::Sub => done(TK::Bin(Op::Sub, bx(a), bx(b)), ty),
            BinOp::Mul => done(TK::Bin(Op::Mul, bx(a), bx(b)), ty),
            BinOp::Div => {
                let (a, b) = if real { (a, b) } else { (self.widen(a), self.widen(b)) };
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
                if let Some(TK::Const(b)) = v.get(1).map(|s| &s.kind) {
                    let x = if v[1].ty == Ty::Real { f64::from_bits(*b) } else { *b as i64 as f64 };
                    if !(x > 0.0 && x <= 1.0) {
                        self.err(Diag::error(args[1].pos, "a target share goes from 0 to 1").hint("write 0.3 for 30%"));
                        return Some(None);
                    }
                }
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
            if let Some(lang) = self.lang {
                if let Some(m) = &self.mirror {
                    let code = m.code.clone();
                    let fact = self.fact(&format!("{}()", name), &code);
                    self.need(fact, pos, flow);
                }
                let i = self.lang_fn(i, lang);
                return Some(TExpr::new(TK::CallFn(i, out), ret, line));
            }
            return Some(TExpr::new(TK::CallFn(i, out), ret, line));
        }
        if let Some(r) = self.foreign_call(name, &vals, line) {
            return Some(r);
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
            if name == "append" {
                self.no_quiet_widening(vals[1].ty, elem?.ty(), args[1].pos)?;
            }
            let made = TExpr::new(TK::Helper(b.3, out), ty, line);
            if self.js() && name == "sum" {
                return Some(TExpr::new(TK::Helper(rt::js_int, vec![made]), ty, line));
            }
            return Some(made);
        }
        let got: Vec<&str> = vals.iter().map(|v| v.ty.name()).collect();
        let sigs: Vec<String> = overloads.iter().map(|b| signature(b)).collect();
        let d = Diag::error(pos, format!("`{}` does not take ({})", name, got.join(", ")));
        if name == "int" && vals.len() == 2 {
            self.err(d.hint("for a random whole number, use rand(lo, hi)"));
            return None;
        }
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

fn flags(l: Lang) -> u64 {
    if l == Lang::Python { rt::PYTHON } else { rt::JAVASCRIPT }
}

fn undefined_in_mirror(pos: Pos, what: &str, code: &str) -> Diag {
    if let Some(f) = what.strip_suffix("()") {
        return Diag::error(pos, format!("`{}` may not be defined yet in the code in `{}`", f, code)).hint(format!("write `use {}` in the mirror before calling it", f));
    }
    Diag::error(pos, format!("`{}` may not be set yet in the code in `{}`", what, code))
        .hint("a mirror on every path to here has to set it first; a value from outside needs a name of its own")
}

fn tags(b: &[TStmt], name: u64) -> bool {
    b.iter().any(|s| match s {
        TStmt::Tag(n, _) => *n == name,
        TStmt::If(_, a, b) => tags(a, name) || tags(b, name),
        TStmt::While(_, b, _) | TStmt::ForRange { body: b, .. } | TStmt::ForIn { body: b, .. } | TStmt::Block(b) => tags(b, name),
        _ => false,
    })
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
        TStmt::While(_, b, _) | TStmt::ForRange { body: b, .. } | TStmt::ForIn { body: b, .. } | TStmt::Block(b) => writes(b),
        _ => false,
    })
}

// ---- mirrors ----

impl<'a> Checker<'a> {
    /// Finds out ahead of time which variables belong to mirrored code.
    fn find_mirrors(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            match &s.kind {
                StmtKind::Mirror(m) => {
                    let mut names = vec![];
                    assigned(&m.body, &mut names);
                    self.mirrored.extend(names);
                    set_outside_counting(&m.body, &mut self.also_set);
                    let Some(code) = &m.code else { continue };
                    let header = (m.lang, m.out.clone(), m.slip.clone(), m.steps.clone());
                    let known = self.headers.entry(code.clone()).or_default();
                    if !known.contains(&header) {
                        known.push(header);
                    }
                }
                StmtKind::Rename(n, _) => drop(self.renamed.insert(n.clone())),
                StmtKind::If(_, a, b) => {
                    self.find_mirrors(a);
                    self.find_mirrors(b);
                }
                StmtKind::While(_, b) | StmtKind::ForRange { body: b, .. } | StmtKind::ForIn { body: b, .. } => {
                    self.find_mirrors(b);
                }
                _ => {}
            }
        }
    }
    /// A slip has to land in the last mirror of a program at the latest, so find out which
    /// mirrors nothing can follow.
    fn find_last_mirrors(&mut self) {
        /// Mirrors (with whether they sit in a loop) and jump targets of a body.
        fn scan(b: &[Stmt], in_loop: bool, mirrors: &mut Vec<(String, Pos, bool)>, to: &mut Vec<String>) {
            for s in b {
                match &s.kind {
                    StmtKind::Mirror(Mirror { code: Some(c), .. }) => mirrors.push((c.clone(), s.pos, in_loop)),
                    StmtKind::Fire(links) => to.extend(links.iter().map(|l| l.target.clone())),
                    StmtKind::If(_, x, y) => {
                        scan(x, in_loop, mirrors, to);
                        scan(y, in_loop, mirrors, to);
                    }
                    StmtKind::While(_, x) | StmtKind::ForRange { body: x, .. } | StmtKind::ForIn { body: x, .. } => scan(x, true, mirrors, to),
                    _ => {}
                }
            }
        }
        let prog = self.prog;
        let index: HashMap<&str, usize> = prog.nodes.iter().enumerate().map(|(i, n)| (n.name.as_str(), i)).collect();
        let mut all = vec![];
        for n in &prog.nodes {
            let (mut mirrors, mut to) = (vec![], vec![]);
            scan(&n.body, false, &mut mirrors, &mut to);
            for (_, _, links) in prog.links.iter().filter(|l| l.0 == n.name) {
                to.extend(links.iter().map(|l| l.target.clone()));
            }
            all.push((mirrors, to.iter().filter_map(|t| index.get(t.as_str()).copied()).collect::<Vec<_>>()));
        }
        for i in 0..all.len() {
            let mut last: HashMap<&String, (Pos, bool)> = HashMap::new();
            for (code, pos, in_loop) in &all[i].0 {
                last.insert(code, (*pos, *in_loop));
            }
            if last.is_empty() {
                continue;
            }
            let (mut seen, mut queue) = (HashSet::new(), all[i].1.clone());
            while let Some(k) = queue.pop() {
                if seen.insert(k) {
                    queue.extend(&all[k].1);
                }
            }
            for (code, (pos, in_loop)) in last {
                if !in_loop && !seen.iter().any(|k| all[*k].0.iter().any(|m| m.0 == *code)) {
                    self.last_mirrors.insert((i, code.clone(), pos));
                }
            }
        }
    }

    /// A slot no program can name. It starts at zero.
    fn hidden(&mut self, name: &str, ty: Ty) -> usize {
        if let Some((slot, _)) = self.vars.get(name) {
            return *slot;
        }
        let slot = self.var_names.len();
        self.var_names.push(name.to_string());
        self.vars.insert(name.to_string(), (slot, ty));
        let zero = self.zero(ty);
        self.init.push(TStmt::Let(slot, zero));
        slot
    }

    fn zero(&mut self, ty: Ty) -> TExpr {
        let bits = match ty {
            Ty::Text => self.pool.text(""),
            Ty::List(_) => self.pool.list(&[]),
            _ => 0,
        };
        TExpr::new(TK::Const(bits), ty, 0)
    }

    fn fact(&mut self, what: &str, code: &str) -> usize {
        let key = (what.to_string(), code.to_string());
        if let Some(f) = self.facts.get(&key) {
            return *f;
        }
        let slot = self.var_names.len();
        self.var_names.push(format!("{}\0{}", what, code));
        self.facts.insert(key, slot);
        self.fact_code.insert(slot, code.to_string());
        slot
    }

    /// Notes that the mirrored code now sets `name`.
    fn define(&mut self, name: &str, flow: &mut Flow) {
        if let Some(m) = &self.mirror {
            let code = m.code.clone();
            let fact = self.fact(name, &code);
            if let Some(s) = &mut flow.set {
                s.insert(fact);
            }
        }
    }

    /// An existing text variable a mirror adds to.
    fn text_target(&mut self, name: &str, pos: Pos, flow: &mut Flow) -> Option<usize> {
        match self.vars.get(name).copied() {
            Some((slot, Ty::Text)) if !self.mirrored.contains(name) => {
                self.need(slot, pos, flow);
                Some(slot)
            }
            _ => {
                self.err(Diag::error(pos, format!("`{}` must be a text variable that is already set", name)).hint(format!("write `let {} = \"\"` before the mirror", name)));
                None
            }
        }
    }

    fn mirror_block(&mut self, m: &Mirror, pos: Pos, flow: &mut Flow) -> Option<TStmt> {
        let line = pos.line;
        let Some(code_name) = m.code.clone() else {
            self.err(Diag::error(pos, "a mirror needs somewhere to write its source").hint("let c = \"\"  mirror python (code: c) { ... }"));
            return None;
        };
        let code = self.text_target(&code_name, pos, flow);
        let mut target = |c: &mut Self, n: &Option<String>| match n {
            Some(n) => c.text_target(n, pos, flow).map(Some),
            None => Some(None),
        };
        let (out, slip, steps) = (target(self, &m.out), target(self, &m.slip), target(self, &m.steps));
        let (code, out, slip, steps) = (code?, out?, slip?, steps?);
        let mut different = vec![Some(code), out, slip, steps];
        different.retain(|x| x.is_some());
        let count = different.len();
        different.sort();
        different.dedup();
        if different.len() != count {
            self.err(Diag::error(pos, "code, out, slip and steps need a different variable each"));
            return None;
        }

        // First walk: only to learn the types, which decide how the source is written.
        let errors = |c: &Self| c.diags.iter().filter(|d| !d.warning).count();
        let (notes, before) = (self.diags.len(), errors(self));
        let start = self.hidden("\0line", Ty::Int);
        let context = Mirrored { code: code_name.clone(), out, steps: None, line: start, lines: HashMap::new(), conds: HashMap::new() };
        self.mirror_walk(m, context.clone(), &mut flow.clone());
        if errors(self) > before {
            return None;
        }
        self.diags.truncate(notes);

        let defs = self.definitions(m, pos)?;
        let fns: HashSet<String> = self.prog.fns.iter().map(|f| f.name.clone()).collect();
        let types: HashMap<String, Ty> = self.mirrored.iter().filter_map(|n| self.vars.get(n).map(|v| (n.clone(), v.1))).collect();
        for n in &fns {
            if types.contains_key(n) {
                self.err(Diag::error(pos, format!("mirrored code cannot use `{}` for both a function and a variable", n)));
                return None;
            }
        }
        let kinds = std::mem::take(&mut self.kinds);
        let mut w = Writer::new(m.lang, &types, &fns, &kinds, &defs, false);
        w.also_set = self.also_set.clone();
        let wrote = w.block(&m.body, 0);
        let (pieces, lines, conds) = (w.out, w.lines, w.conds);
        self.kinds = kinds;
        if let Err(d) = wrote {
            self.err(d);
            return None;
        }

        // Second walk: the real thing.
        let mut all = vec![];
        let known = &self.headers[&code_name];
        if known.len() > 1 {
            // Paths may differ in language, but one piece of code has to stick to one.
            let me = (m.lang, m.out.clone(), m.slip.clone(), m.steps.clone());
            let id = known.iter().position(|h| *h == me).unwrap() as i64 + 1;
            let head = self.hidden(&format!("\0head@{}", code_name), Ty::Int);
            let args = vec![TExpr::new(TK::Var(head), Ty::Int, line), TExpr::int(id, line)];
            all.push(TStmt::Let(head, TExpr::new(TK::Helper(rt::same_head, args), Ty::Int, line)));
        }
        if steps.is_some() {
            let so_far = TExpr::new(TK::Var(code), Ty::Text, line);
            all.push(TStmt::Let(start, TExpr::new(TK::Helper(rt::line_count, vec![so_far]), Ty::Int, line)));
        }
        let source = self.render(&pieces, m.lang, flow, line)?;
        all.push(self.add_text(code, source, line));
        for n in self.renamed.clone() {
            if pieces.iter().any(|p| matches!(p, Piece::Var(v) if *v == n)) {
                let used = self.hidden(&format!("{}\0used", n), Ty::Int);
                all.push(TStmt::Let(used, TExpr::int(1, line)));
            }
        }
        let mut ghost_flow = flow.clone();
        if slip.is_some() {
            all.push(TStmt::Mark);
        }
        all.extend(self.mirror_walk(m, Mirrored { steps, lines, conds, ..context.clone() }, flow));
        if let Some(slip) = slip {
            let notes = self.diags.len();
            let mut copy = self.mirror_walk(m, Mirrored { out: Some(slip), ..context }, &mut ghost_flow);
            self.diags.truncate(notes);
            all.extend(self.haunt(&mut copy, &code_name, pos));
        }
        Some(TStmt::Block(all))
    }

    fn mirror_walk(&mut self, m: &Mirror, context: Mirrored, flow: &mut Flow) -> Vec<TStmt> {
        let loops = std::mem::take(&mut flow.loops);
        let lang = self.lang.replace(m.lang);
        let old = self.mirror.replace(context);
        let body = self.block(&m.body, flow);
        self.mirror = old;
        self.lang = lang;
        flow.loops = loops;
        body
    }

    /// Turns a copy of a block's code into the faulty run: it works on variables of its own,
    /// and at most one spot in the whole program goes slightly wrong.
    fn haunt(&mut self, copy: &mut Vec<TStmt>, code: &str, pos: Pos) -> Vec<TStmt> {
        let line = pos.line;
        let mut own: HashMap<usize, usize> = HashMap::new();
        let mut names: Vec<String> = self.mirrored.iter().cloned().collect();
        names.sort();
        for n in names {
            if let Some((slot, ty)) = self.vars.get(&n).copied() {
                own.insert(slot, self.hidden(&format!("{}\0slip", n), ty));
            }
        }
        let site = self.hidden("\0site", Ty::Int);
        let placed = self.hidden(&format!("\0placed@{}", code), Ty::Int);
        let mut spots = 0;
        haunt_block(copy, &own, site, &mut spots);
        let var = |s| TExpr::new(TK::Var(s), Ty::Int, line);
        // It may be left for a later mirror if there can be one.
        let always = self.last_mirrors.contains(&(self.node_now, code.to_string(), pos)) as i64;
        let place = TExpr::new(TK::Helper(rt::place_slip, vec![var(placed), TExpr::int(spots, line), TExpr::int(always, line)]), Ty::Int, line);
        let here = TExpr::new(TK::Cmp(Cmp::Ge, Box::new(var(site)), Box::new(TExpr::int(0, line))), Ty::Bool, line);
        vec![
            TStmt::Let(site, place),
            TStmt::If(here, vec![TStmt::Let(placed, TExpr::int(1, line))], vec![]),
            TStmt::Ghost(std::mem::take(copy), line),
        ]
    }

    /// A function and everything it calls, deepest first.
    fn with_helpers(&self, i: usize) -> Vec<usize> {
        fn go(c: &Checker, i: usize, seen: &mut Vec<usize>, out: &mut Vec<usize>) {
            if seen.contains(&i) {
                return;
            }
            seen.push(i);
            let mut names = vec![];
            calls(&c.prog.fns[i].body, &mut names);
            for n in names {
                if let Some(k) = c.prog.fns.iter().position(|f| f.name == n) {
                    go(c, k, seen, out);
                }
            }
            out.push(i);
        }
        let mut out = vec![];
        go(self, i, &mut vec![], &mut out);
        out
    }

    /// The version of a function that follows another language's rules.
    fn lang_fn(&mut self, i: usize, lang: Lang) -> usize {
        if let Some(f) = self.lang_fns.get(&(i, lang)) {
            return *f;
        }
        let at = self.extra_fns.len();
        self.extra_fns.push(None);
        self.lang_fns.insert((i, lang), self.prog.fns.len() + at);
        let prog = self.prog;
        let old = self.lang.replace(lang);
        if !usable_name(&prog.fns[i].name) {
            self.err(Diag::error(prog.fns[i].pos, format!("`{}` already means something in Python or JavaScript", prog.fns[i].name)).hint("rename the function to mirror it"));
        }
        let f = self.function(i, &prog.fns[i]);
        self.lang = old;
        self.extra_fns[at] = Some(f);
        self.prog.fns.len() + at
    }

    /// Source for every function the mirror brings in with `use`.
    fn definitions(&mut self, m: &Mirror, pos: Pos) -> Option<HashMap<String, Vec<Piece>>> {
        let mut out = HashMap::new();
        let prog = self.prog;
        let fns: HashSet<String> = prog.fns.iter().map(|f| f.name.clone()).collect();
        for s in &m.body {
            let StmtKind::Use(name) = &s.kind else { continue };
            let i = prog.fns.iter().position(|f| f.name == *name)?;
            let mut pieces = vec![];
            for i in self.with_helpers(i) {
                let f = &prog.fns[i];
                let mut names = vec![];
                assigned(&f.body, &mut names);
                // Types of a function's own variables come from the checker, by expression.
                let mut types: HashMap<String, Ty> = names.into_iter().map(|n| (n, Ty::Int)).collect();
                types.extend(f.params.iter().map(|p| (p.name.clone(), ty_of(p.ty))));
                if let Some(n) = types.keys().find(|n| fns.contains(*n)) {
                    self.err(Diag::error(f.pos, format!("mirrored code cannot use `{}` for both a function and a variable", n)));
                    return None;
                }
                let empty = HashMap::new();
                let kinds = std::mem::take(&mut self.kinds);
                let mut w = Writer::new(m.lang, &types, &fns, &kinds, &empty, true);
                w.also_set.extend(f.params.iter().map(|p| p.name.clone()));
                set_outside_counting(&f.body, &mut w.also_set);
                let wrote = w.function(f);
                pieces.extend(w.out);
                self.kinds = kinds;
                if let Err(d) = wrote {
                    self.err(d);
                    return None;
                }
            }
            // Only fixed values can appear in a function, so all of it is known now.
            let mut text = String::new();
            for p in pieces {
                match p {
                    Piece::Lit(l) => text += &l,
                    Piece::Var(v) => text += &v,
                    Piece::Value(e, bracket) => text += &self.fixed_literal(&e, bracket, m.lang)?,
                }
            }
            out.insert(name.clone(), vec![Piece::Lit(text)]);
        }
        let _ = pos;
        Some(out)
    }

    fn fixed_literal(&mut self, e: &Expr, bracket: bool, lang: Lang) -> Option<String> {
        let v = self.constant(e)?;
        let TK::Const(bits) = v.kind else { return None };
        self.literal_text(bits, v.ty, bracket, lang, e.pos)
    }

    fn literal_text(&mut self, bits: u64, ty: Ty, bracket: bool, lang: Lang, pos: Pos) -> Option<String> {
        let f = flags(lang) | if bracket { rt::BRACKET_NEGATIVE } else { 0 };
        match unsafe { rt::literal(bits, ty.code(), f) } {
            Ok(s) => Some(s),
            Err(e) => {
                self.err(Diag::error(pos, e));
                None
            }
        }
    }

    /// Source pieces as one text value.
    fn render(&mut self, pieces: &[Piece], lang: Lang, flow: &mut Flow, line: u32) -> Option<TExpr> {
        let mut parts: Vec<TExpr> = vec![];
        let mut fixed = String::new();
        for p in pieces {
            let part = match p {
                Piece::Lit(l) => {
                    fixed += l;
                    continue;
                }
                Piece::Var(v) if !self.renamed.contains(v) => {
                    fixed += v;
                    continue;
                }
                Piece::Var(v) => TExpr::new(TK::Var(self.display_name(v)), Ty::Text, line),
                Piece::Value(e, bracket) => {
                    let mut v = self.expr(e, flow)?;
                    fold::fold(&mut v, None, &[]);
                    if matches!(v.ty, Ty::Row(_) | Ty::List(Elem::Row(_))) {
                        return self.to_text(v, e.pos);
                    }
                    if let TK::Const(b) = v.kind {
                        fixed += &self.literal_text(b, v.ty, *bracket, lang, e.pos)?;
                        continue;
                    }
                    let f = flags(lang) | rt::LITERAL | if *bracket { rt::BRACKET_NEGATIVE } else { 0 };
                    self.foreign(v, f, e.pos)?
                }
            };
            if !fixed.is_empty() {
                parts.push(TExpr::new(TK::Const(self.pool.text(&std::mem::take(&mut fixed))), Ty::Text, line));
            }
            parts.push(part);
        }
        if !fixed.is_empty() || parts.is_empty() {
            parts.push(TExpr::new(TK::Const(self.pool.text(&fixed)), Ty::Text, line));
        }
        Some(if parts.len() == 1 { parts.remove(0) } else { TExpr::new(TK::Concat(parts), Ty::Text, line) })
    }

    fn display_name(&mut self, var: &str) -> usize {
        let name = format!("{}\0name", var);
        let new = !self.vars.contains_key(&name);
        let slot = self.hidden(&name, Ty::Text);
        if new {
            let own = self.pool.text(var);
            self.init.push(TStmt::Let(slot, TExpr::new(TK::Const(own), Ty::Text, 0)));
        }
        slot
    }

    fn rename(&mut self, var: &str, e: &Expr, pos: Pos, flow: &mut Flow) -> Option<TStmt> {
        let line = pos.line;
        if self.mirror.is_some() || !self.mirrored.contains(var) {
            self.err(Diag::error(pos, format!("`name {}` needs a variable that mirrored code sets", var)).hint("write it before the first mirror"));
            return None;
        }
        let v = self.expr(e, flow)?;
        let mut v = self.want(v, Ty::Text, e.pos, "a name")?;
        let used = self.hidden(&format!("{}\0used", var), Ty::Int);
        v = TExpr::new(TK::Helper(rt::new_name, vec![v, TExpr::new(TK::Var(used), Ty::Int, line)]), Ty::Text, line);
        let mut others: Vec<String> = self.mirrored.iter().filter(|n| *n != var).cloned().collect();
        others.sort();
        let fixed: Vec<String> = self.prog.fns.iter().map(|f| f.name.clone()).collect();
        for n in others.into_iter().chain(fixed) {
            let other = if self.renamed.contains(&n) {
                TExpr::new(TK::Var(self.display_name(&n)), Ty::Text, line)
            } else {
                TExpr::new(TK::Const(self.pool.text(&n)), Ty::Text, line)
            };
            v = TExpr::new(TK::Helper(rt::distinct_name, vec![v, other]), Ty::Text, line);
        }
        Some(TStmt::Let(self.display_name(var), v))
    }

    // ---- what mirrored code prints and does ----

    fn foreign(&mut self, v: TExpr, f: u64, pos: Pos) -> Option<TExpr> {
        if f & 1 == rt::JAVASCRIPT && matches!(v.ty, Ty::List(_)) && f & rt::LITERAL == 0 {
            self.err(Diag::error(pos, "JavaScript shows lists in its own way, so they cannot be printed here").hint("print join(xs, \", \")"));
            return None;
        }
        let line = v.line;
        let (code, f) = (TExpr::int(v.ty.code() as i64, line), TExpr::int(f as i64, line));
        Some(TExpr::new(TK::Helper(rt::foreign, vec![v, code, f]), Ty::Text, line))
    }

    /// Built-ins whose result depends on the language.
    fn foreign_call(&mut self, name: &str, v: &[TExpr], line: u32) -> Option<TExpr> {
        let lang = self.lang?;
        let py = lang == Lang::Python;
        let real = |c: &Self, x: &TExpr| match x.ty {
            Ty::Real => Some(x.clone()),
            Ty::Int => Some(c.widen(x.clone())),
            _ => None,
        };
        let helper = |h: Helper, args: Vec<TExpr>, ty| Some(TExpr::new(TK::Helper(h, args), ty, line));
        let js_kind = match name {
            "int" => 0,
            "floor" => 1,
            "ceil" => 2,
            _ => 3,
        };
        match (name, v) {
            ("round", [x]) if py => helper(rt::py_round, vec![real(self, x)?], Ty::Int),
            ("round", [x, d]) if py && d.ty == Ty::Int => helper(rt::py_round_to, vec![real(self, x)?, d.clone()], Ty::Real),
            ("round" | "floor" | "ceil", [x]) if !py => helper(rt::js_to_int, vec![real(self, x)?, TExpr::int(js_kind, line)], Ty::Int),
            ("int", [x]) if !py && x.ty == Ty::Real => helper(rt::js_to_int, vec![x.clone(), TExpr::int(0, line)], Ty::Int),
            ("int", [x]) if x.ty == Ty::Text => helper(rt::plain_int, vec![x.clone()], Ty::Int),
            ("real", [x]) if x.ty == Ty::Int => Some(self.widen(x.clone())),
            _ => None,
        }
    }

    fn print(&mut self, s: &Stmt, args: &[Expr], flow: &mut Flow) -> Option<TStmt> {
        let (Some(m), Some(lang)) = (self.mirror.clone(), self.lang) else {
            self.err(Diag::error(s.pos, "`print` only works inside a mirror").hint("write messages with `user \"...\"` and `assistant \"...\"`"));
            return None;
        };
        let line = s.pos.line;
        let fixed = |c: &mut Self, t: &str| TExpr::new(TK::Const(c.pool.text(t)), Ty::Text, line);
        let mut parts = vec![];
        for (i, a) in args.iter().enumerate() {
            let v = self.expr(a, flow)?;
            if i > 0 {
                parts.push(fixed(self, " "));
            }
            if matches!(v.ty, Ty::Row(_) | Ty::List(Elem::Row(_))) {
                return self.to_text(v, a.pos).map(|_| TStmt::Block(vec![]));
            }
            // console.log looks for codes like %d in its first text if more follows.
            let coded = lang == Lang::JavaScript && i == 0 && args.len() > 1 && v.ty == Ty::Text;
            let v = if coded { TExpr::new(TK::Helper(rt::js_first, vec![v]), Ty::Text, line) } else { v };
            parts.push(if v.ty == Ty::Text { v } else { self.foreign(v, flags(lang) | rt::PRINT, a.pos)? });
        }
        parts.push(fixed(self, "\n"));
        let text = TExpr::new(TK::Concat(parts), Ty::Text, line);
        let mut all = vec![];
        if let Some(o) = m.out {
            all.push(self.add_text(o, text.clone(), line));
        }
        if m.steps.is_some() {
            let says = fixed(self, "prints ");
            all.push(self.step(&m, s, vec![says, text], false));
        }
        Some(TStmt::Block(all))
    }

    fn add_text(&mut self, slot: usize, text: TExpr, line: u32) -> TStmt {
        let old = TExpr::new(TK::Var(slot), Ty::Text, line);
        TStmt::Let(slot, TExpr::new(TK::Concat(vec![old, text]), Ty::Text, line))
    }

    /// Adds `line N: ...` to the step list.
    fn step(&mut self, m: &Mirrored, s: &Stmt, what: Vec<TExpr>, newline: bool) -> TStmt {
        let line = s.pos.line;
        let offset = m.lines.get(&address(s)).copied().unwrap_or(0) as i64 + 1;
        let number = TExpr::bin(Op::Add, TExpr::new(TK::Var(m.line), Ty::Int, line), TExpr::int(offset, line));
        let code = TExpr::int(Ty::Int.code() as i64, line);
        let mut parts = vec![
            TExpr::new(TK::Const(self.pool.text("line ")), Ty::Text, line),
            TExpr::new(TK::Helper(rt::to_text, vec![number, code]), Ty::Text, line),
            TExpr::new(TK::Const(self.pool.text(": ")), Ty::Text, line),
        ];
        parts.extend(what);
        if newline {
            parts.push(TExpr::new(TK::Const(self.pool.text("\n")), Ty::Text, line));
        }
        self.add_text(m.steps.unwrap(), TExpr::new(TK::Concat(parts), Ty::Text, line), line)
    }

    fn assignment_step(&mut self, m: &Mirrored, s: &Stmt, name: &str) -> TStmt {
        let line = s.pos.line;
        let shown = if self.renamed.contains(name) {
            TExpr::new(TK::Var(self.display_name(name)), Ty::Text, line)
        } else {
            TExpr::new(TK::Const(self.pool.text(name)), Ty::Text, line)
        };
        let is = TExpr::new(TK::Const(self.pool.text(" = ")), Ty::Text, line);
        let (slot, ty) = self.vars[name];
        let value = TExpr::new(TK::Var(slot), ty, line);
        let f = flags(self.lang.unwrap()) | rt::LITERAL;
        let args = vec![value, TExpr::int(ty.code() as i64, line), TExpr::int(f as i64, line)];
        let value = TExpr::new(TK::Helper(rt::foreign, args), Ty::Text, line);
        self.step(m, s, vec![shown, is, value], true)
    }

    fn condition_step(&mut self, m: &Mirrored, s: &Stmt, c: &Expr, holds: bool) -> TStmt {
        let line = s.pos.line;
        let lang = self.lang.unwrap();
        let pieces = m.conds.get(&address(c)).cloned().unwrap_or_default();
        // Values from outside follow Spider's rules, not the mirror's.
        let (l, old) = (self.lang.take(), self.mirror.take());
        let mut flow = Flow::new(None);
        let text = self.render(&pieces, lang, &mut flow, line);
        (self.lang, self.mirror) = (l, old);
        let text = text.unwrap_or_else(|| TExpr::new(TK::Const(self.pool.text("")), Ty::Text, line));
        let verdict = match (lang, holds) {
            (Lang::Python, true) => " is True",
            (Lang::Python, false) => " is False",
            (_, true) => " is true",
            (_, false) => " is false",
        };
        let verdict = TExpr::new(TK::Const(self.pool.text(verdict)), Ty::Text, line);
        self.step(m, s, vec![text, verdict], true)
    }

    fn loop_step(&mut self, s: &Stmt, name: &str, body: &mut Vec<TStmt>) {
        if let Some(m) = self.mirror.clone().filter(|m| m.steps.is_some()) {
            if self.vars.contains_key(name) {
                body.insert(0, self.assignment_step(&m, s, name));
            }
        }
    }

    // ---- solve ----

    /// Nested loops over every unknown, each rule tested as soon as its unknowns are known.
    /// Stops at the second solution: all that matters is none, exactly one, or more.
    fn solve(&mut self, count: &str, vars: &[(String, Domain)], rules: &[Expr], pos: Pos, flow: &mut Flow) -> Option<TStmt> {
        let line = pos.line;
        if vars.len() > 40 {
            self.err(Diag::error(pos, "a solve can have at most 40 unknowns"));
            return None;
        }
        let n = self.declare(count, Ty::Int, pos)?;
        let before = flow.set.clone();
        let mut made = vec![];
        let mut first = vec![];
        for (i, (name, domain)) in vars.iter().enumerate() {
            if vars[..i].iter().any(|v| v.0 == *name) || name == count {
                self.err(Diag::error(pos, format!("`{}` appears twice in this solve", name)));
                return None;
            }
            let (lo, hi, inclusive, ty) = match domain {
                Domain::Range(lo, hi, inc) => {
                    let (a, b) = (self.expr(lo, flow)?, self.expr(hi, flow)?);
                    (self.want(a, Ty::Int, lo.pos, "a range end")?, Some(self.want(b, Ty::Int, hi.pos, "a range end")?), *inc, Ty::Int)
                }
                Domain::List(xs) => {
                    let v = self.expr(xs, flow)?;
                    let Ty::List(e) = v.ty else {
                        self.err(Diag::error(xs.pos, format!("an unknown needs a range or a list to come from, not {}", v.ty.name())));
                        return None;
                    };
                    (v, None, false, e.ty())
                }
            };
            let slot = self.declare(name, ty, pos)?;
            if let Some(s) = &mut flow.set {
                s.insert(slot);
            }
            made.push((slot, lo, hi, inclusive));
            first.push(self.hidden(&format!("{}\0first", name), ty));
        }
        let mut at: Vec<Vec<TExpr>> = vec![vec![]; vars.len()];
        for r in rules {
            let Some(last) = vars.iter().rposition(|v| mentions(r, &v.0)) else {
                self.err(Diag::error(r.pos, "this rule does not mention any unknown").hint("check it with `require` instead"));
                return None;
            };
            at[last].push(self.cond(r, flow)?);
        }
        let int = |x| TExpr::int(x, line);
        let var = |s, t| TExpr::new(TK::Var(s), t, line);
        let test = |c, x| TExpr::new(TK::Cmp(c, Box::new(var(n, Ty::Int)), Box::new(int(x))), Ty::Bool, line);
        let ty_of_slot = |c: &Self, s: usize| c.vars[&c.var_names[s]].1;
        let mut save = vec![];
        for ((slot, ..), f) in made.iter().zip(&first) {
            save.push(TStmt::Let(*f, var(*slot, ty_of_slot(self, *slot))));
        }
        let mut inner = vec![TStmt::Let(n, TExpr::bin(Op::Add, var(n, Ty::Int), int(1))), TStmt::If(test(Cmp::Eq, 1), save, vec![])];
        for ((slot, lo, hi, inclusive), rules) in made.iter().zip(at).rev() {
            for r in rules.into_iter().rev() {
                inner = vec![TStmt::If(r, inner, vec![])];
            }
            inner.push(TStmt::If(test(Cmp::Ge, 2), vec![TStmt::Break], vec![]));
            inner = vec![match hi {
                Some(hi) => TStmt::ForRange { var: *slot, lo: lo.clone(), hi: hi.clone(), inclusive: *inclusive, body: inner, line },
                None => TStmt::ForIn { var: *slot, list: lo.clone(), body: inner, line },
            }];
        }
        let mut all = vec![TStmt::Let(n, int(0))];
        for f in &first {
            let ty = ty_of_slot(self, *f);
            let zero = self.zero(ty);
            all.push(TStmt::Let(*f, zero));
        }
        all.extend(inner);
        for ((slot, ..), f) in made.iter().zip(&first) {
            all.push(TStmt::Let(*slot, var(*f, ty_of_slot(self, *f))));
        }
        flow.set = before;
        if let Some(s) = &mut flow.set {
            s.insert(n);
            s.extend(made.iter().map(|m| m.0));
        }
        Some(TStmt::Block(all))
    }
}

fn haunt_block(b: &mut [TStmt], own: &HashMap<usize, usize>, site: usize, spots: &mut i64) {
    // Slips are written as something added, so nothing has to be worked out twice.
    let once = |k: i64, how: i64, line: u32| {
        let args = vec![TExpr::new(TK::Var(site), Ty::Int, line), TExpr::int(k, line), TExpr::int(how, line)];
        TExpr::new(TK::Helper(rt::slip, args), Ty::Int, line)
    };
    let when = |k: i64, yes: i64, no: i64, line: u32| {
        let here = TExpr::new(TK::Cmp(Cmp::Eq, Box::new(TExpr::new(TK::Var(site), Ty::Int, line)), Box::new(TExpr::int(k, line))), Ty::Bool, line);
        TExpr::new(TK::If(Box::new(here), Box::new(TExpr::int(yes, line)), Box::new(TExpr::int(no, line))), Ty::Int, line)
    };
    fn marked(args: &[TExpr], what: i64) -> bool {
        matches!(args, [_, _, TExpr { kind: TK::Const(m), .. }] if *m == what as u64)
    }
    type When<'a> = &'a dyn Fn(i64, i64, i64, u32) -> TExpr;
    type Once<'a> = &'a dyn Fn(i64, i64, u32) -> TExpr;
    fn up(a: &mut TExpr, b: &TExpr, mut spot: impl FnMut() -> i64, once: Once, line: u32) {
        if let TK::Const(d) = b.kind {
            if (d as i64) > 1 {
                let old = std::mem::replace(a, TExpr::int(0, line));
                let more = TExpr::bin(Op::Mul, once(spot(), 2, line), TExpr::int(d as i64 - 1, line));
                *a = TExpr::bin(Op::Add, old, more);
            }
        }
    }
    fn expr(e: &mut TExpr, own: &HashMap<usize, usize>, spots: &mut i64, when: When, once: Once) {
        for c in e.children_mut() {
            expr(c, own, spots, when, once);
        }
        let line = e.line;
        let mut spot = || {
            *spots += 1;
            *spots - 1
        };
        match &mut e.kind {
            TK::Var(v) => *v = own.get(v).copied().unwrap_or(*v),
            // A sum that comes out wrong, once.
            TK::Bin(Op::Add | Op::Sub, ..) if e.ty == Ty::Int => {
                let old = std::mem::replace(e, TExpr::int(0, line));
                *e = TExpr::bin(Op::Add, old, once(spot(), 0, line));
            }
            // A times table slip.
            TK::Bin(Op::Mul, _, b) if e.ty == Ty::Int => {
                let old = std::mem::replace(&mut **b, TExpr::int(0, line));
                **b = TExpr::bin(Op::Add, old, once(spot(), 1, line));
            }
            TK::Helper(_, args) if marked(args, rt::IS_TIMES) => {
                let old = std::mem::replace(&mut args[1], TExpr::int(0, line));
                args[1] = TExpr::bin(Op::Add, old, once(spot(), 1, line));
            }
            // Rounding up instead of down.
            TK::Bin(Op::FloorDiv, a, b) => up(a, b, spot, once, line),
            TK::Helper(_, args) if marked(args, rt::IS_DIVIDE) => {
                let (a, b) = args.split_at_mut(1);
                up(&mut a[0], &b[0], spot, once, line)
            }
            // < for <=, > for >=, and the other way round.
            TK::Cmp(c @ (Cmp::Lt | Cmp::Le | Cmp::Gt | Cmp::Ge), a, b) if a.ty == Ty::Int => {
                let d = if matches!(c, Cmp::Lt | Cmp::Ge) { 1 } else { -1 };
                let old = std::mem::replace(&mut **b, TExpr::int(0, line));
                **b = TExpr::bin(Op::Add, old, when(spot(), d, 0, line));
            }
            _ => {}
        }
    }
    for s in b {
        match s {
            TStmt::Let(v, e) => {
                *v = own.get(v).copied().unwrap_or(*v);
                expr(e, own, spots, &when, &once);
            }
            TStmt::If(c, a, b) => {
                expr(c, own, spots, &when, &once);
                haunt_block(a, own, site, spots);
                haunt_block(b, own, site, spots);
            }
            TStmt::While(c, b, _) => {
                expr(c, own, spots, &when, &once);
                haunt_block(b, own, site, spots);
            }
            TStmt::ForRange { var, lo, hi, inclusive, body, line } => {
                *var = own.get(var).copied().unwrap_or(*var);
                expr(lo, own, spots, &when, &once);
                expr(hi, own, spots, &when, &once);
                // One round too many or too few.
                let old = std::mem::replace(hi, TExpr::int(0, *line));
                *hi = TExpr::bin(Op::Add, old, when(*spots, if *inclusive { -1 } else { 1 }, 0, *line));
                *spots += 1;
                haunt_block(body, own, site, spots);
            }
            TStmt::ForIn { var, list, body, .. } => {
                *var = own.get(var).copied().unwrap_or(*var);
                expr(list, own, spots, &when, &once);
                haunt_block(body, own, site, spots);
            }
            TStmt::Block(b) => haunt_block(b, own, site, spots),
            _ => {}
        }
    }
}
