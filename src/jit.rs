//! The JIT. The whole net becomes one native function: nodes are code blocks, links are jumps.
//!
//! Two kinds of build come out of it:
//! - practice: weights are read from memory, and every fork also adds the gradient of
//!   its choice (reverse mode, generated inline) into `ctx.grads`;
//! - final: weights are constants in the code, forks that no longer depend on anything
//!   become a few compares, and rewards are gone.
//!
//! Register use: rbx = ctx, rsi = weights, rdi = gradients, rbp = frame. Results of
//! expressions land in rax, or xmm0 for reals. Everything else is scratch.

use crate::fold::fold_module;
use crate::ir::*;
use crate::runtime::{self as rt, trap, Ctx, Helper};
use crate::x64::*;
use std::mem::offset_of;

const TRAP: Mem = Mem(R::Rbx, offset_of!(Ctx, trap) as i32);
const LINE: Mem = Mem(R::Rbx, offset_of!(Ctx, line) as i32);
const FUEL: Mem = Mem(R::Rbx, offset_of!(Ctx, fuel) as i32);
const STACK_LIMIT: Mem = Mem(R::Rbx, offset_of!(Ctx, stack_limit) as i32);
const REWARD: Mem = Mem(R::Rbx, offset_of!(Ctx, reward) as i32);
const HITS: Mem = Mem(R::Rbx, offset_of!(Ctx, hits) as i32);
const MARK: Mem = Mem(R::Rbx, offset_of!(Ctx, mark) as i32);
const GHOST: Mem = Mem(R::Rbx, offset_of!(Ctx, ghost) as i32);
const DEPTH: Mem = Mem(R::Rbx, offset_of!(Ctx, depth) as i32);
const D0: Mem = Mem(R::Rbx, offset_of!(Ctx, d0) as i32);
const D1: Mem = Mem(R::Rbx, offset_of!(Ctx, d1) as i32);

pub type Pulse = unsafe extern "win64" fn(*mut Ctx);

pub struct Code {
    mem: ExecMem,
    entry: usize,
}

impl Code {
    pub fn size(&self) -> usize {
        self.mem.len
    }
    /// The raw machine code, for disassembly.
    pub fn bytes(&self) -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(self.mem.at(0), self.mem.len).to_vec() }
    }
    /// # Safety
    /// `ctx` must have been reset, with `hits` (and `weights`/`grads` for practice code)
    /// pointing at arrays sized for the module this code came from, and `stack_limit` set for this thread.
    pub unsafe fn run(&self, ctx: &mut Ctx) {
        let f: Pulse = std::mem::transmute(self.mem.at(self.entry));
        f(ctx);
        if ctx.ghost != 0 && ctx.trap != 0 {
            ctx.trap = trap::REJECT;
        }
    }
}

/// Where a loop's `break` and `continue` go.
struct Loop {
    out: Label,
    again: Label,
}

struct Stub {
    label: Label,
    code: u64,
    line: u32,
    exit: Label,
}

struct Jit<'a> {
    a: Asm,
    m: &'a Module,
    practice: bool,
    fn_labels: Vec<Label>,
    node_labels: Vec<Label>,
    /// Leaves the current function with whatever `ctx.trap` says.
    exit: Label,
    /// Bytes between rbp and the first slot (saved registers).
    base: i32,
    /// Next free slot, and the most ever used.
    top: usize,
    most: usize,
    /// First of the slots holding neuron values, then their gradients.
    neuron_slots: usize,
    adjoint_slots: usize,
    loops: Vec<Loop>,
    stubs: Vec<Stub>,
    in_fn: bool,
    /// Whether a neuron leads to any weight.
    neuron_learns: Vec<bool>,
}

/// Builds native code. With `weights`, they are baked in and learning code is left out.
pub fn compile(module: &Module, weights: Option<&[f64]>) -> Result<Code, String> {
    let mut m = module.clone();
    fold_module(&mut m, weights);
    let mut a = Asm::default();
    let fn_labels = m.fns.iter().map(|_| a.label()).collect();
    let node_labels = m.nodes.iter().map(|_| a.label()).collect();
    let exit = a.label();
    let mut learns: Vec<bool> = vec![];
    for n in &m.neurons {
        let l = learnable(&n.expr, &learns);
        learns.push(l);
    }
    let mut j = Jit {
        a,
        m: &m,
        practice: weights.is_none(),
        fn_labels,
        node_labels,
        exit,
        base: 0,
        top: 0,
        most: 0,
        neuron_slots: 0,
        adjoint_slots: 0,
        loops: vec![],
        stubs: vec![],
        in_fn: false,
        neuron_learns: learns,
    };
    for i in 0..m.fns.len() {
        j.function(i);
    }
    let entry = j.net();
    let (code, labels) = j.a.finish();
    if code.len() > i32::MAX as usize {
        return Err("this net is too large to compile".into());
    }
    let entry = labels[entry.0].unwrap();
    Ok(Code { mem: ExecMem::new(&code)?, entry })
}

fn learnable(e: &TExpr, neurons: &[bool]) -> bool {
    match &e.kind {
        TK::Weight(_) => true,
        TK::Neuron(n) => neurons[*n],
        // These pass a gradient through; anything else is a dead end for learning.
        TK::Bin(..) | TK::Pow(..) | TK::Neg(_) | TK::Math(..) => e.children().iter().any(|c| learnable(c, neurons)),
        TK::If(_, a, b) => learnable(a, neurons) || learnable(b, neurons),
        _ => false,
    }
}

impl Jit<'_> {
    // ---- frame slots ----

    fn slot(&self, i: usize) -> Mem {
        Mem(R::Rbp, -self.base - 8 * (i as i32 + 1))
    }
    /// `n` neighbouring slots; item 0 has the lowest address. Returns the first slot number.
    fn grab(&mut self, n: usize) -> usize {
        let s = self.top;
        self.top += n;
        self.most = self.most.max(self.top);
        s
    }
    /// Address of item `i` of `n` slots from `grab`, laid out in rising order.
    fn item(&self, first: usize, n: usize, i: usize) -> Mem {
        self.slot(first + n - 1 - i)
    }

    // ---- failing ----

    /// A label that reports `code` at `line` and leaves.
    fn trap(&mut self, code: u64, line: u32) -> Label {
        let label = self.a.label();
        self.stubs.push(Stub { label, code, line, exit: self.exit });
        label
    }
    fn flush_stubs(&mut self) {
        for s in std::mem::take(&mut self.stubs) {
            self.a.bind(s.label);
            self.a.store_imm(TRAP, s.code as i32);
            self.a.store_imm(LINE, s.line as i32);
            self.a.jmp(s.exit);
        }
    }
    fn check_trap(&mut self) {
        self.a.alu_mem_imm(Alu::Cmp, TRAP, 0);
        self.a.jcc(Cc::Ne, self.exit);
    }
    fn burn_fuel(&mut self, line: u32) {
        let l = self.trap(trap::FUEL, line);
        self.a.alu_mem_imm(Alu::Sub, FUEL, 1);
        self.a.jcc(Cc::S, l);
    }

    // ---- functions ----

    /// Entry code goes after the body, once the frame size is known.
    fn prologue(&mut self, entry: Label, body: Label, saved: &[R], line: u32) {
        self.a.bind(entry);
        self.a.push(R::Rbp);
        self.a.mov(R::Rbp, R::Rsp);
        for r in saved {
            self.a.push(*r);
        }
        // rsp must be a multiple of 16 at every call; 32 bytes at the bottom belong to callees.
        let used = 8 * self.most + 32;
        let odd = saved.len() % 2 == 1;
        let frame = used.div_ceil(16) * 16 + if odd { 8 } else { 0 };
        if self.in_fn {
            let l = self.trap(trap::STACK, line);
            self.a.lea(R::Rax, Mem(R::Rsp, -(frame as i32)));
            self.a.alu_mem(Alu::Cmp, R::Rax, STACK_LIMIT);
            self.a.jcc(Cc::B, l);
        }
        let mut left = frame;
        while left > 4096 {
            self.a.alu_imm(Alu::Sub, R::Rsp, 4096);
            self.a.touch_stack();
            left -= 4096;
        }
        self.a.alu_imm(Alu::Sub, R::Rsp, left as i32);
        self.a.jmp(body);
    }

    fn function(&mut self, i: usize) {
        let f = &self.m.fns[i];
        self.in_fn = true;
        self.base = 0;
        self.top = f.slots;
        self.most = f.slots;
        self.exit = self.a.label();
        let body = self.a.label();
        self.a.bind(body);
        for p in 0..f.params {
            self.a.load(R::Rax, Mem(R::Rdx, 8 * p as i32));
            self.a.store(self.slot(p), R::Rax);
        }
        self.burn_fuel(f.line);
        if f.shallow {
            let l = self.trap(trap::DEEP, f.line);
            self.a.alu_mem_imm(Alu::Add, DEPTH, 1);
            self.a.load(R::Rax, DEPTH);
            self.a.alu_imm(Alu::Cmp, R::Rax, rt::SHALLOW as i32);
            self.a.jcc(Cc::G, l);
        }
        self.block(&f.body);
        self.a.bind(self.exit);
        if f.shallow {
            self.a.alu_mem_imm(Alu::Sub, DEPTH, 1);
        }
        self.a.mov(R::Rsp, R::Rbp);
        self.a.pop(R::Rbp);
        self.a.ret();
        let entry = self.fn_labels[i];
        self.prologue(entry, body, &[], f.line);
        self.flush_stubs();
        self.in_fn = false;
    }

    fn net(&mut self) -> Label {
        let entry = self.a.label();
        let body = self.a.label();
        let count = self.m.neurons.len();
        self.base = 24;
        self.neuron_slots = self.m.slots;
        self.adjoint_slots = self.neuron_slots + count;
        self.top = self.adjoint_slots + if self.practice { count } else { 0 };
        self.most = self.top;
        self.exit = self.a.label();
        self.a.bind(body);
        self.a.mov(R::Rbx, R::Rcx);
        self.a.load(R::Rsi, Mem(R::Rbx, offset_of!(Ctx, weights) as i32));
        self.a.load(R::Rdi, Mem(R::Rbx, offset_of!(Ctx, grads) as i32));
        self.block(&self.m.init);
        self.a.jmp(self.node_labels[self.m.entry]);
        for (i, n) in self.m.nodes.iter().enumerate() {
            self.a.bind(self.node_labels[i]);
            if !n.reached {
                continue;
            }
            self.burn_fuel(n.line);
            self.block(&n.body);
            // Falling off the end of a node with no links finishes the sample.
            self.a.jmp(self.exit);
        }
        self.a.bind(self.exit);
        self.a.lea(R::Rsp, Mem(R::Rbp, -24));
        for r in [R::Rdi, R::Rsi, R::Rbx, R::Rbp] {
            self.a.pop(r);
        }
        self.a.ret();
        self.prologue(entry, body, &[R::Rbx, R::Rsi, R::Rdi], 0);
        self.flush_stubs();
        entry
    }

    // ---- statements ----

    fn block(&mut self, b: &[TStmt]) {
        for s in b {
            self.stmt(s);
        }
    }

    /// Leaves the value of a statement's expression in rax/xmm0, working out any neurons first.
    fn top_expr(&mut self, e: &TExpr) {
        self.ready_neurons(&[e]);
        self.expr(e);
    }

    fn save(&mut self, ty: Ty, m: Mem) {
        if ty == Ty::Real {
            self.a.storef(m, X::X0);
        } else {
            self.a.store(m, R::Rax);
        }
    }

    fn stmt(&mut self, s: &TStmt) {
        let top = self.top;
        match s {
            TStmt::Let(v, e) => {
                self.top_expr(e);
                let m = self.slot(*v);
                self.save(e.ty, m);
            }
            TStmt::If(c, yes, no) => {
                let (other, out) = (self.a.label(), self.a.label());
                self.ready_neurons(&[c]);
                self.branch_false(c, other);
                self.block(yes);
                if !no.is_empty() {
                    self.a.jmp(out);
                }
                self.a.bind(other);
                self.block(no);
                self.a.bind(out);
            }
            TStmt::While(c, body, line) => {
                let (again, out) = (self.a.label(), self.a.label());
                self.a.bind(again);
                self.burn_fuel(*line);
                self.ready_neurons(&[c]);
                self.branch_false(c, out);
                self.loops.push(Loop { out, again });
                self.block(body);
                self.loops.pop();
                self.a.jmp(again);
                self.a.bind(out);
            }
            TStmt::ForRange { var, lo, hi, inclusive, body, line } => {
                // The loop keeps its own counter, so code in the body may change the variable freely.
                let k = self.grab(2);
                let (at, end) = (self.slot(k), self.slot(k + 1));
                self.top_expr(lo);
                self.a.store(at, R::Rax);
                self.top_expr(hi);
                self.a.store(end, R::Rax);
                let (head, again, out) = (self.a.label(), self.a.label(), self.a.label());
                self.a.bind(head);
                self.burn_fuel(*line);
                self.a.load(R::Rax, at);
                self.a.alu_mem(Alu::Cmp, R::Rax, end);
                self.a.jcc(if *inclusive { Cc::G } else { Cc::Ge }, out);
                let v = self.slot(*var);
                self.a.store(v, R::Rax);
                self.loops.push(Loop { out, again });
                self.block(body);
                self.loops.pop();
                self.a.bind(again);
                self.a.alu_mem_imm(Alu::Add, at, 1);
                self.a.jcc(Cc::O, out);
                self.a.jmp(head);
                self.a.bind(out);
            }
            TStmt::ForIn { var, list, body, line } => {
                let k = self.grab(2);
                let (xs, at) = (self.slot(k), self.slot(k + 1));
                self.top_expr(list);
                self.a.store(xs, R::Rax);
                self.a.store_imm(at, 0);
                let (head, again, out) = (self.a.label(), self.a.label(), self.a.label());
                self.a.bind(head);
                self.burn_fuel(*line);
                self.a.load(R::Rcx, xs);
                self.a.load(R::Rax, at);
                self.a.alu_mem(Alu::Cmp, R::Rax, Mem(R::Rcx, 0));
                self.a.jcc(Cc::Ae, out);
                self.a.load_indexed(R::Rax, R::Rcx, R::Rax, 8);
                let v = self.slot(*var);
                self.a.store(v, R::Rax);
                self.loops.push(Loop { out, again });
                self.block(body);
                self.loops.pop();
                self.a.bind(again);
                self.a.alu_mem_imm(Alu::Add, at, 1);
                self.a.jmp(head);
                self.a.bind(out);
            }
            TStmt::Require(c, line) => {
                let l = self.trap(trap::REJECT, *line);
                self.ready_neurons(&[c]);
                self.branch_false(c, l);
            }
            TStmt::Reward(e) => {
                if self.practice {
                    self.top_expr(e);
                    self.a.sse_mem(Sse::Add, X::X0, REWARD);
                    self.a.storef(REWARD, X::X0);
                }
            }
            TStmt::Say(role, t) => {
                self.top_expr(t);
                self.a.mov(R::R8, R::Rax);
                self.a.mov_imm(R::Rdx, *role as u64);
                self.helper(rt::say, t.line);
            }
            TStmt::Tag(name, v) => {
                self.top_expr(v);
                if v.ty == Ty::Real {
                    self.a.x_to_bits(R::R9, X::X0);
                } else {
                    self.a.mov(R::R9, R::Rax);
                }
                self.a.mov_imm(R::R8, v.ty.code());
                self.a.mov_imm(R::Rdx, *name);
                self.helper(rt::tag, v.line);
            }
            TStmt::Call(tool, args) => {
                let refs: Vec<&TExpr> = args.iter().collect();
                self.ready_neurons(&refs);
                let first = self.pack(args);
                let n = args.len();
                self.a.lea(R::R8, self.item(first, n.max(1), 0));
                self.a.mov_imm(R::Rdx, *tool as u64);
                self.helper(rt::call_tool, args.first().map_or(0, |a| a.line));
            }
            TStmt::Fire(links, line) => self.fire(links, *line),
            TStmt::Return(e) => {
                self.top_expr(e);
                self.a.jmp(self.exit);
            }
            TStmt::Block(b) => self.block(b),
            TStmt::Mark => {
                self.a.load(R::Rax, FUEL);
                self.a.store(MARK, R::Rax);
            }
            TStmt::Ghost(b, _) => {
                // A slip can turn a loop endless, so it may only do a few times the real work.
                let fuel = self.grab(1);
                self.a.load(R::Rax, FUEL);
                self.a.store(self.slot(fuel), R::Rax);
                self.a.load(R::Rcx, MARK);
                self.a.alu(Alu::Sub, R::Rcx, R::Rax);
                self.a.alu(Alu::Add, R::Rcx, R::Rcx);
                self.a.alu(Alu::Add, R::Rcx, R::Rcx);
                self.a.alu_imm(Alu::Add, R::Rcx, 1000);
                self.a.store(FUEL, R::Rcx);
                self.a.store_imm(GHOST, 1);
                self.block(b);
                self.a.store_imm(GHOST, 0);
                self.a.load(R::Rax, self.slot(fuel));
                self.a.store(FUEL, R::Rax);
            }
            TStmt::Break => {
                let l = self.loops.last().unwrap().out;
                self.a.jmp(l);
            }
            TStmt::Continue => {
                let l = self.loops.last().unwrap().again;
                self.a.jmp(l);
            }
        }
        self.top = top;
    }

    // ---- links ----

    fn go(&mut self, l: &TLink) {
        self.a.load(R::Rcx, HITS);
        self.a.alu_mem_imm(Alu::Add, Mem(R::Rcx, 8 * l.id as i32), 1);
        let to = l.target.map_or(self.exit, |t| self.node_labels[t]);
        self.a.jmp(to);
    }

    fn fire(&mut self, links: &[TLink], line: u32) {
        if let [l] = links {
            if l.when.is_none() {
                return self.go(l);
            }
        }
        let n = links.len();
        let fixed: Option<Vec<f64>> = links
            .iter()
            .map(|l| match (&l.when, &l.act.kind) {
                (None, TK::Const(b)) => Some(f64::from_bits(*b)),
                _ => None,
            })
            .collect();
        if let Some(mut p) = fixed {
            // Nothing left to work out: compare one random number with constants.
            if !self.practice && rt::softmax(&mut p) {
                self.helper(rt::unit, line);
                self.a.bits_to_x(X::X0, R::Rax);
                let mut sum = 0.0;
                for (l, p) in links.iter().zip(&p).take(n - 1) {
                    sum += p;
                    let next = self.a.label();
                    self.realf(X::X1, sum);
                    self.a.ucomi(X::X1, X::X0);
                    self.a.jcc(Cc::Be, next);
                    self.go(l);
                    self.a.bind(next);
                }
                return self.go(&links[n - 1]);
            }
        }
        let mut all: Vec<&TExpr> = vec![];
        for l in links {
            all.extend(l.when.as_ref());
            all.push(&l.act);
        }
        self.ready_neurons(&all);
        let odds = self.grab(n);
        for (i, l) in links.iter().enumerate() {
            let m = self.item(odds, n, i);
            let done = self.a.label();
            if let Some(w) = &l.when {
                let open = self.a.label();
                let closed = self.a.label();
                self.branch_false(w, closed);
                self.a.jmp(open);
                self.a.bind(closed);
                self.realf(X::X0, f64::NEG_INFINITY);
                self.a.storef(m, X::X0);
                self.a.jmp(done);
                self.a.bind(open);
            }
            self.expr(&l.act);
            self.a.storef(m, X::X0);
            self.a.bind(done);
        }
        self.a.lea(R::Rdx, self.item(odds, n, 0));
        self.a.mov_imm(R::R8, n as u64);
        self.helper(rt::fire, line);
        let choice = self.grab(1);
        self.a.store(self.slot(choice), R::Rax);
        if self.practice && links.iter().any(|l| learnable(&l.act, &self.neuron_learns)) {
            self.learn_choice(links, odds, choice);
        }
        for (i, l) in links.iter().enumerate() {
            let next = self.a.label();
            if i + 1 < n {
                self.a.load(R::Rax, self.slot(choice));
                self.a.alu_imm(Alu::Cmp, R::Rax, i as i32);
                self.a.jcc(Cc::Ne, next);
            }
            self.go(l);
            self.a.bind(next);
        }
    }

    /// Adds d(log probability of the choice)/d(weights). For softmax that starts as
    /// (1 if chosen else 0) - probability at each activation, and flows backwards from there.
    fn learn_choice(&mut self, links: &[TLink], probs: usize, choice: usize) {
        let mut used = vec![];
        for l in links {
            if learnable(&l.act, &self.neuron_learns) {
                self.closure(&l.act, &mut used);
            }
        }
        used.retain(|n| self.neuron_learns[*n]);
        used.sort_unstable();
        self.a.zero(X::X0);
        for n in &used {
            self.a.storef(self.slot(self.adjoint_slots + n), X::X0);
        }
        for (i, l) in links.iter().enumerate() {
            if !learnable(&l.act, &self.neuron_learns) {
                continue;
            }
            let adj = self.grab(1);
            let (skip, other) = (self.a.label(), self.a.label());
            self.a.loadf(X::X1, self.item(probs, links.len(), i));
            self.a.zero(X::X0);
            // A closed link has probability 0 and its activation was never worked out.
            self.a.ucomi(X::X1, X::X0);
            self.a.jcc(Cc::E, skip);
            self.a.load(R::Rax, self.slot(choice));
            self.a.alu_imm(Alu::Cmp, R::Rax, i as i32);
            self.a.jcc(Cc::Ne, other);
            self.realf(X::X0, 1.0);
            self.a.bind(other);
            self.a.sse(Sse::Sub, X::X0, X::X1);
            self.a.storef(self.slot(adj), X::X0);
            self.backward(&l.act, adj);
            self.a.bind(skip);
            self.top = adj;
        }
        for n in used.iter().rev() {
            self.backward(&self.m.neurons[*n].expr, self.adjoint_slots + n);
        }
    }

    /// Sends the gradient in slot `adj` down through `e` to the weights.
    fn backward(&mut self, e: &TExpr, adj: usize) {
        if !learnable(e, &self.neuron_learns) {
            return;
        }
        let top = self.top;
        let line = e.line;
        let slot = |i| TExpr::new(TK::Slot(i), Ty::Real, line);
        let mul = |a, b| TExpr::bin(Op::Mul, a, b);
        // Works out a derivative expression into a new slot and carries on down.
        macro_rules! down {
            ($to:expr, $value:expr) => {{
                if learnable($to, &self.neuron_learns) {
                    let v = $value;
                    let s = self.stash(&v);
                    self.backward($to, s);
                }
            }};
        }
        match &e.kind {
            TK::Weight(w) => self.add_to(Mem(R::Rdi, 8 * *w as i32), adj),
            TK::Neuron(n) => self.add_to(self.slot(self.adjoint_slots + n), adj),
            TK::Neg(a) => down!(a, TExpr::new(TK::Neg(Box::new(slot(adj))), Ty::Real, line)),
            TK::Bin(Op::Add, a, b) => {
                self.backward(a, adj);
                self.backward(b, adj);
            }
            TK::Bin(Op::Sub, a, b) => {
                self.backward(a, adj);
                down!(b, TExpr::new(TK::Neg(Box::new(slot(adj))), Ty::Real, line));
            }
            TK::Bin(Op::Mul, a, b) => {
                down!(a, mul(slot(adj), (**b).clone()));
                down!(b, mul(slot(adj), (**a).clone()));
            }
            TK::Bin(Op::Div, a, b) => {
                let d = self.stash(b);
                let da = TExpr::bin(Op::Div, slot(adj), slot(d));
                let s = self.stash(&da);
                self.backward(a, s);
                down!(b, TExpr::new(TK::Neg(Box::new(TExpr::bin(Op::Div, mul(slot(s), (**a).clone()), slot(d)))), Ty::Real, line));
            }
            TK::Bin(op @ (Op::Min | Op::Max), a, b) => {
                let cmp = if *op == Op::Min { Cmp::Lt } else { Cmp::Gt };
                let (x, y) = (self.stash(a), self.stash(b));
                let first = TExpr::new(TK::Cmp(cmp, Box::new(slot(x)), Box::new(slot(y))), Ty::Bool, line);
                self.either(&first, a, b, adj);
            }
            TK::If(c, a, b) => self.either(c, a, b, adj),
            TK::Pow(a, b) => {
                let (x, y) = (self.stash(a), self.stash(b));
                let less = TExpr::bin(Op::Sub, slot(y), TExpr::real(1.0, line));
                let p = TExpr::new(TK::Pow(Box::new(slot(x)), Box::new(less)), Ty::Real, line);
                down!(a, mul(slot(adj), mul(slot(y), p)));
                // d/db a^b = a^b ln a, which only exists for a > 0.
                let positive = TExpr::new(TK::Cmp(Cmp::Gt, Box::new(slot(x)), Box::new(TExpr::real(0.0, line))), Ty::Bool, line);
                let whole = TExpr::new(TK::Pow(Box::new(slot(x)), Box::new(slot(y))), Ty::Real, line);
                let ln = TExpr::new(TK::Math(Math::Log, Box::new(slot(x))), Ty::Real, line);
                let db = mul(slot(adj), mul(whole, ln));
                down!(b, TExpr::new(TK::If(Box::new(positive), Box::new(db), Box::new(TExpr::real(0.0, line))), Ty::Real, line));
            }
            TK::Math(f, x) => {
                let one = || TExpr::real(1.0, line);
                let step = |x: usize, no: f64| {
                    let up = TExpr::new(TK::Cmp(Cmp::Gt, Box::new(slot(x)), Box::new(TExpr::real(0.0, line))), Ty::Bool, line);
                    TExpr::new(TK::If(Box::new(up), Box::new(one()), Box::new(TExpr::real(no, line))), Ty::Real, line)
                };
                let slope = match f {
                    Math::Sigmoid => {
                        let v = self.stash(e);
                        mul(slot(v), TExpr::bin(Op::Sub, one(), slot(v)))
                    }
                    Math::Tanh => {
                        let v = self.stash(e);
                        TExpr::bin(Op::Sub, one(), mul(slot(v), slot(v)))
                    }
                    Math::Exp => slot(self.stash(e)),
                    Math::Sqrt => {
                        let v = self.stash(e);
                        TExpr::bin(Op::Div, TExpr::real(0.5, line), slot(v))
                    }
                    Math::Log => {
                        let v = self.stash(x);
                        TExpr::bin(Op::Div, one(), slot(v))
                    }
                    Math::Relu => {
                        let v = self.stash(x);
                        step(v, 0.0)
                    }
                    Math::Abs => {
                        let v = self.stash(x);
                        step(v, -1.0)
                    }
                    Math::Sin => TExpr::new(TK::Math(Math::Cos, x.clone()), Ty::Real, line),
                    Math::Cos => TExpr::new(TK::Neg(Box::new(TExpr::new(TK::Math(Math::Sin, x.clone()), Ty::Real, line))), Ty::Real, line),
                };
                down!(x, mul(slot(adj), slope));
            }
            _ => {}
        }
        self.top = top;
    }

    fn either(&mut self, c: &TExpr, a: &TExpr, b: &TExpr, adj: usize) {
        let (other, out) = (self.a.label(), self.a.label());
        self.branch_false(c, other);
        self.backward(a, adj);
        self.a.jmp(out);
        self.a.bind(other);
        self.backward(b, adj);
        self.a.bind(out);
    }
    fn add_to(&mut self, m: Mem, adj: usize) {
        self.a.loadf(X::X0, m);
        self.a.sse_mem(Sse::Add, X::X0, self.slot(adj));
        self.a.storef(m, X::X0);
    }
    /// Works `e` out into a new slot.
    fn stash(&mut self, e: &TExpr) -> usize {
        // The slot is taken afterwards, so long sums do not pile up one slot per term.
        self.expr(e);
        let s = self.grab(1);
        let m = self.slot(s);
        self.save(e.ty, m);
        s
    }

    // ---- neurons ----

    fn closure(&self, e: &TExpr, out: &mut Vec<usize>) {
        crate::check::collect_neurons(e, &mut |n| {
            if !out.contains(&n) {
                out.push(n);
                self.closure(&self.m.neurons[n].expr, out);
            }
        });
    }

    /// Brings every neuron these expressions read up to date, in dependency order.
    fn ready_neurons(&mut self, es: &[&TExpr]) {
        let mut used = vec![];
        for e in es {
            self.closure(e, &mut used);
        }
        used.sort_unstable();
        for n in used {
            self.expr(&self.m.neurons[n].expr);
            self.a.storef(self.slot(self.neuron_slots + n), X::X0);
        }
    }

    // ---- expressions ----

    /// Loads a real constant. Clobbers rax.
    fn realf(&mut self, x: X, v: f64) {
        if v.to_bits() == 0 {
            self.a.zero(x);
        } else {
            self.a.mov_imm(R::Rax, v.to_bits());
            self.a.bits_to_x(x, R::Rax);
        }
    }

    /// Operands that sit in memory already.
    fn place(&self, e: &TExpr) -> Option<Mem> {
        Some(match e.kind {
            TK::Var(v) | TK::Slot(v) => self.slot(v),
            TK::Weight(w) => Mem(R::Rsi, 8 * w as i32),
            TK::Neuron(n) => self.slot(self.neuron_slots + n),
            _ => return None,
        })
    }
    fn simple(&self, e: &TExpr) -> bool {
        matches!(e.kind, TK::Const(_)) || self.place(e).is_some()
    }
    /// A simple operand's bits into any register.
    fn load_simple(&mut self, r: R, e: &TExpr) {
        match (e.kind.clone(), self.place(e)) {
            (_, Some(m)) => self.a.load(r, m),
            (TK::Const(b), _) => self.a.mov_imm(r, b),
            _ => unreachable!(),
        }
    }

    /// a in rax, b in rcx (or xmm0 and xmm1), with `a` worked out first.
    fn pair(&mut self, a: &TExpr, b: &TExpr) {
        let real = a.ty == Ty::Real;
        if self.simple(b) {
            self.expr(a);
            match (real, self.place(b), &b.kind) {
                (true, Some(m), _) => self.a.loadf(X::X1, m),
                (true, None, TK::Const(v)) => self.realf(X::X1, f64::from_bits(*v)),
                _ => self.load_simple(R::Rcx, b),
            }
            return;
        }
        if self.simple(a) {
            self.expr(b);
            if real {
                self.a.movf(X::X1, X::X0);
                self.expr(a);
            } else {
                self.a.mov(R::Rcx, R::Rax);
                self.load_simple(R::Rax, a);
            }
            return;
        }
        // weight * input, the bulk of any neuron: no need to go through memory.
        if let (true, TK::Bin(Op::Mul, p, q)) = (real, &b.kind) {
            if let (Some(p), Some(q)) = (self.place(p), self.place(q)) {
                self.expr(a);
                self.a.loadf(X::X1, p);
                self.a.sse_mem(Sse::Mul, X::X1, q);
                return;
            }
        }
        let top = self.top;
        let s = self.stash(a);
        self.expr(b);
        if real {
            self.a.movf(X::X1, X::X0);
            self.a.loadf(X::X0, self.slot(s));
        } else {
            self.a.mov(R::Rcx, R::Rax);
            self.a.load(R::Rax, self.slot(s));
        }
        self.top = top;
    }

    /// Calls a runtime function whose arguments are in rdx, r8, r9. The result is in rax.
    fn helper(&mut self, h: Helper, line: u32) {
        self.a.store_imm(LINE, line as i32);
        self.a.mov(R::Rcx, R::Rbx);
        self.a.mov_imm(R::Rax, h as *const () as u64);
        self.a.call_rax();
        self.check_trap();
    }

    /// Works values out into neighbouring slots, item 0 lowest.
    fn pack(&mut self, es: &[TExpr]) -> usize {
        let n = es.len().max(1);
        let first = self.grab(n);
        for (i, e) in es.iter().enumerate() {
            self.expr(e);
            let m = self.item(first, n, i);
            self.save(e.ty, m);
        }
        first
    }

    /// Jumps to `l` when the condition is false, falls through when true.
    fn branch_false(&mut self, e: &TExpr, l: Label) {
        match &e.kind {
            TK::Const(0) => self.a.jmp(l),
            TK::Const(_) => {}
            TK::Not(a) => {
                let yes = self.a.label();
                self.branch_false(a, yes);
                self.a.jmp(l);
                self.a.bind(yes);
            }
            TK::And(a, b) => {
                self.branch_false(a, l);
                self.branch_false(b, l);
            }
            TK::Or(a, b) => {
                let (second, yes) = (self.a.label(), self.a.label());
                self.branch_false(a, second);
                self.a.jmp(yes);
                self.a.bind(second);
                self.branch_false(b, l);
                self.a.bind(yes);
            }
            TK::Cmp(c, a, b) if a.ty != Ty::Real => {
                self.pair(a, b);
                self.a.alu(Alu::Cmp, R::Rax, R::Rcx);
                self.a.jcc(opposite(*c), l);
            }
            _ => {
                self.expr(e);
                self.a.test_rax();
                self.a.jcc(Cc::E, l);
            }
        }
    }

    fn expr(&mut self, e: &TExpr) {
        let top = self.top;
        let line = e.line;
        match &e.kind {
            TK::Const(b) if e.ty == Ty::Real => self.realf(X::X0, f64::from_bits(*b)),
            TK::Const(b) => self.a.mov_imm(R::Rax, *b),
            TK::Var(_) | TK::Slot(_) | TK::Weight(_) | TK::Neuron(_) => {
                let m = self.place(e).unwrap();
                if e.ty == Ty::Real {
                    self.a.loadf(X::X0, m)
                } else {
                    self.a.load(R::Rax, m)
                }
            }
            TK::Bin(op, a, b) if e.ty == Ty::Real => {
                self.pair(a, b);
                let op = match op {
                    Op::Add => Sse::Add,
                    Op::Sub => Sse::Sub,
                    Op::Mul => Sse::Mul,
                    Op::Min => Sse::Min,
                    Op::Max => Sse::Max,
                    _ => {
                        let l = self.trap(trap::DIV_ZERO, line);
                        let fine = self.a.label();
                        // xmm0 is needed, so test against zero with the bits: +0 and -0 both shift to 0.
                        self.a.x_to_bits(R::Rax, X::X1);
                        self.a.alu(Alu::Add, R::Rax, R::Rax);
                        self.a.test_rax();
                        self.a.jcc(Cc::Ne, fine);
                        self.a.jmp(l);
                        self.a.bind(fine);
                        Sse::Div
                    }
                };
                self.a.sse(op, X::X0, X::X1);
            }
            TK::Bin(op, a, b) => {
                self.pair(a, b);
                match op {
                    Op::Add | Op::Sub | Op::Mul => {
                        match op {
                            Op::Add => self.a.alu(Alu::Add, R::Rax, R::Rcx),
                            Op::Sub => self.a.alu(Alu::Sub, R::Rax, R::Rcx),
                            _ => self.a.imul(R::Rax, R::Rcx),
                        }
                        let l = self.trap(trap::OVERFLOW, line);
                        self.a.jcc(Cc::O, l);
                    }
                    Op::Min | Op::Max => {
                        self.a.alu(Alu::Cmp, R::Rax, R::Rcx);
                        self.a.cmov(if *op == Op::Min { Cc::G } else { Cc::L }, R::Rax, R::Rcx);
                    }
                    Op::FloorDiv | Op::Mod | Op::Div => {
                        self.a.mov(R::Rdx, R::Rax);
                        self.a.mov(R::R8, R::Rcx);
                        self.helper(if *op == Op::Mod { rt::modulo } else { rt::floor_div }, line);
                    }
                }
            }
            TK::Pow(a, b) => {
                self.pair(a, b);
                self.a.x_to_bits(R::Rdx, X::X0);
                self.a.x_to_bits(R::R8, X::X1);
                self.helper(rt::pow_real, line);
                self.a.bits_to_x(X::X0, R::Rax);
            }
            TK::Cmp(c, a, b) if a.ty == Ty::Real => {
                self.pair(a, b);
                // Written so that every comparison with an undefined number is false, except `!=`.
                match c {
                    Cmp::Lt | Cmp::Le => {
                        self.a.ucomi(X::X1, X::X0);
                        self.a.set_rax(if *c == Cmp::Lt { Cc::A } else { Cc::Ae });
                    }
                    Cmp::Gt | Cmp::Ge => {
                        self.a.ucomi(X::X0, X::X1);
                        self.a.set_rax(if *c == Cmp::Gt { Cc::A } else { Cc::Ae });
                    }
                    Cmp::Eq => {
                        self.a.ucomi(X::X0, X::X1);
                        self.a.set_rax(Cc::E);
                        self.a.ucomi(X::X0, X::X1);
                        self.a.set_rcx(Cc::Np);
                        self.a.alu(Alu::And, R::Rax, R::Rcx);
                    }
                    Cmp::Ne => {
                        self.a.ucomi(X::X0, X::X1);
                        self.a.set_rax(Cc::Ne);
                        self.a.ucomi(X::X0, X::X1);
                        self.a.set_rcx(Cc::P);
                        self.a.alu(Alu::Or, R::Rax, R::Rcx);
                    }
                }
            }
            TK::Cmp(c, a, b) => {
                self.pair(a, b);
                self.a.alu(Alu::Cmp, R::Rax, R::Rcx);
                self.a.set_rax(match c {
                    Cmp::Eq => Cc::E,
                    Cmp::Ne => Cc::Ne,
                    Cmp::Lt => Cc::L,
                    Cmp::Le => Cc::Le,
                    Cmp::Gt => Cc::G,
                    Cmp::Ge => Cc::Ge,
                });
            }
            TK::And(..) | TK::Or(..) => {
                let (no, out) = (self.a.label(), self.a.label());
                self.branch_false(e, no);
                self.a.mov_imm(R::Rax, 1);
                self.a.jmp(out);
                self.a.bind(no);
                self.a.mov_imm(R::Rax, 0);
                self.a.bind(out);
            }
            TK::Not(a) => {
                self.expr(a);
                self.a.test_rax();
                self.a.set_rax(Cc::E);
            }
            TK::Neg(a) if e.ty == Ty::Real => {
                self.expr(a);
                self.a.x_to_bits(R::Rax, X::X0);
                self.a.mov_imm(R::Rcx, 1 << 63);
                self.a.alu(Alu::Xor, R::Rax, R::Rcx);
                self.a.bits_to_x(X::X0, R::Rax);
            }
            TK::Neg(a) => {
                self.expr(a);
                self.a.neg(R::Rax);
                let l = self.trap(trap::OVERFLOW, line);
                self.a.jcc(Cc::O, l);
            }
            TK::ToReal(a) => {
                self.expr(a);
                self.a.int_to_x(X::X0, R::Rax);
            }
            TK::If(c, a, b) => {
                let (other, out) = (self.a.label(), self.a.label());
                self.branch_false(c, other);
                self.expr(a);
                self.a.jmp(out);
                self.a.bind(other);
                self.expr(b);
                self.a.bind(out);
            }
            TK::Math(f, x) => {
                self.expr(x);
                let h: Helper = match f {
                    Math::Relu => {
                        // max(x, 0) with x first keeps undefined numbers from slipping through as x.
                        self.a.zero(X::X1);
                        self.a.sse(Sse::Max, X::X0, X::X1);
                        return;
                    }
                    Math::Abs => {
                        self.a.x_to_bits(R::Rax, X::X0);
                        self.a.mov_imm(R::Rcx, !(1 << 63));
                        self.a.alu(Alu::And, R::Rax, R::Rcx);
                        self.a.bits_to_x(X::X0, R::Rax);
                        return;
                    }
                    Math::Sigmoid => rt::m_sigmoid,
                    Math::Tanh => rt::m_tanh,
                    Math::Exp => rt::m_exp,
                    Math::Log => rt::m_log,
                    Math::Sqrt => rt::m_sqrt,
                    Math::Sin => rt::m_sin,
                    Math::Cos => rt::m_cos,
                };
                self.a.x_to_bits(R::Rdx, X::X0);
                self.helper(h, line);
                self.a.bits_to_x(X::X0, R::Rax);
            }
            TK::Helper(h, args) => {
                let regs = [R::Rdx, R::R8, R::R9];
                let slots: Vec<Option<usize>> =
                    args.iter().map(|a| if self.simple(a) { None } else { Some(self.stash(a)) }).collect();
                for (i, a) in args.iter().enumerate() {
                    match slots[i] {
                        Some(s) => self.a.load(regs[i], self.slot(s)),
                        None => self.load_simple(regs[i], a),
                    }
                }
                self.helper(*h, line);
                if e.ty == Ty::Real {
                    self.a.bits_to_x(X::X0, R::Rax);
                }
            }
            TK::CallFn(f, args) => {
                let first = self.pack(args);
                self.a.lea(R::Rdx, self.item(first, args.len().max(1), 0));
                self.a.call(self.fn_labels[*f]);
                self.check_trap();
            }
            TK::Concat(parts) => {
                let first = self.pack(parts);
                self.a.lea(R::Rdx, self.item(first, parts.len(), 0));
                self.a.mov_imm(R::R8, parts.len() as u64);
                self.helper(rt::concat, line);
            }
            TK::List(items) => {
                let first = self.pack(items);
                self.a.lea(R::Rdx, self.item(first, items.len().max(1), 0));
                self.a.mov_imm(R::R8, items.len() as u64);
                self.helper(rt::make_list, line);
            }
            TK::Index(xs, i) => {
                self.pair(xs, i);
                // xs in rax, position in rcx. One unsigned compare also catches negative positions.
                let (fine, bad) = (self.a.label(), self.trap(trap::INDEX, line));
                self.a.alu_mem(Alu::Cmp, R::Rcx, Mem(R::Rax, 0));
                self.a.jcc(Cc::B, fine);
                self.a.store(D0, R::Rcx);
                self.a.load(R::Rax, Mem(R::Rax, 0));
                self.a.store(D1, R::Rax);
                self.a.jmp(bad);
                self.a.bind(fine);
                self.a.load_indexed(R::Rax, R::Rax, R::Rcx, 8);
                if e.ty == Ty::Real {
                    self.a.bits_to_x(X::X0, R::Rax);
                }
            }
            TK::Field(col, row) => {
                self.expr(row);
                self.a.mov_imm(R::Rcx, *col);
                self.a.load_indexed(R::Rax, R::Rcx, R::Rax, 8);
                if e.ty == Ty::Real {
                    self.a.bits_to_x(X::X0, R::Rax);
                }
            }
        }
        self.top = top;
    }
}

fn opposite(c: Cmp) -> Cc {
    match c {
        Cmp::Eq => Cc::Ne,
        Cmp::Ne => Cc::E,
        Cmp::Lt => Cc::Ge,
        Cmp::Le => Cc::G,
        Cmp::Gt => Cc::Le,
        Cmp::Ge => Cc::L,
    }
}
