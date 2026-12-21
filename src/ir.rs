//! The typed program: names are resolved, overloads are picked, and every value is
//! one 64-bit word (an integer, a float's bits, a bool, or a pointer to text or a list).

use crate::ast::{Learn, Role};
use crate::diag::Diag;
use crate::runtime::Helper;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    Int,
    Real,
    Bool,
    Text,
    Row(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    Int,
    Real,
    Bool,
    Text,
    /// A row of a bank with named columns.
    Row(u32),
    List(Elem),
}

impl Elem {
    pub fn ty(self) -> Ty {
        match self {
            Elem::Int => Ty::Int,
            Elem::Real => Ty::Real,
            Elem::Bool => Ty::Bool,
            Elem::Text => Ty::Text,
            Elem::Row(b) => Ty::Row(b),
        }
    }
    /// Element code handed to runtime helpers that work on any list.
    pub fn code(self) -> u64 {
        match self {
            Elem::Int => 0,
            Elem::Real => 1,
            Elem::Bool => 2,
            Elem::Text => 3,
            Elem::Row(_) => 0,
        }
    }
}

/// Added to an element code to mean "a list of these".
pub const LIST: u64 = 8;

impl Ty {
    pub fn elem(self) -> Option<Elem> {
        Some(match self {
            Ty::Int => Elem::Int,
            Ty::Real => Elem::Real,
            Ty::Bool => Elem::Bool,
            Ty::Text => Elem::Text,
            Ty::Row(b) => Elem::Row(b),
            Ty::List(_) => return None,
        })
    }
    pub fn code(self) -> u64 {
        match self {
            Ty::List(e) => e.code() + LIST,
            t => t.elem().unwrap().code(),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Ty::Int => "int",
            Ty::Real => "real",
            Ty::Bool => "bool",
            Ty::Text => "text",
            Ty::Row(_) => "bank row",
            Ty::List(Elem::Int) => "[int]",
            Ty::List(Elem::Real) => "[real]",
            Ty::List(Elem::Bool) => "[bool]",
            Ty::List(Elem::Text) => "[text]",
            Ty::List(Elem::Row(_)) => "list of bank rows",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Add,
    Sub,
    Mul,
    /// Real division only; both operands are real.
    Div,
    FloorDiv,
    Mod,
    Min,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Real functions the JIT can differentiate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Math {
    Sigmoid,
    Tanh,
    Relu,
    Exp,
    Log,
    Sqrt,
    Sin,
    Cos,
    Abs,
}

#[derive(Clone, Debug)]
pub struct TExpr {
    pub kind: TK,
    pub ty: Ty,
    pub line: u32,
}

#[derive(Clone, Debug)]
pub enum TK {
    /// Any constant, already in its 64-bit form.
    Const(u64),
    Var(usize),
    Weight(usize),
    Neuron(usize),
    /// A frame slot the JIT made up; never produced by the checker.
    Slot(usize),
    Bin(Op, Box<TExpr>, Box<TExpr>),
    /// Real power.
    Pow(Box<TExpr>, Box<TExpr>),
    Cmp(Cmp, Box<TExpr>, Box<TExpr>),
    And(Box<TExpr>, Box<TExpr>),
    Or(Box<TExpr>, Box<TExpr>),
    Not(Box<TExpr>),
    Neg(Box<TExpr>),
    ToReal(Box<TExpr>),
    If(Box<TExpr>, Box<TExpr>, Box<TExpr>),
    Math(Math, Box<TExpr>),
    Helper(Helper, Vec<TExpr>),
    CallFn(usize, Vec<TExpr>),
    Concat(Vec<TExpr>),
    List(Vec<TExpr>),
    Index(Box<TExpr>, Box<TExpr>),
    /// `row.column`: base address of the column, then the row number.
    Field(u64, Box<TExpr>),
}

impl TExpr {
    pub fn new(kind: TK, ty: Ty, line: u32) -> TExpr {
        TExpr { kind, ty, line }
    }
    pub fn real(x: f64, line: u32) -> TExpr {
        TExpr::new(TK::Const(x.to_bits()), Ty::Real, line)
    }
    pub fn int(x: i64, line: u32) -> TExpr {
        TExpr::new(TK::Const(x as u64), Ty::Int, line)
    }
    pub fn bin(op: Op, a: TExpr, b: TExpr) -> TExpr {
        let (ty, line) = (a.ty, a.line);
        TExpr::new(TK::Bin(op, Box::new(a), Box::new(b)), ty, line)
    }

    pub fn children(&self) -> Vec<&TExpr> {
        match &self.kind {
            TK::Const(_) | TK::Var(_) | TK::Weight(_) | TK::Neuron(_) | TK::Slot(_) => vec![],
            TK::Bin(_, a, b) | TK::Pow(a, b) | TK::Cmp(_, a, b) | TK::And(a, b) | TK::Or(a, b) | TK::Index(a, b) => {
                vec![a, b]
            }
            TK::Not(a) | TK::Neg(a) | TK::ToReal(a) | TK::Math(_, a) | TK::Field(_, a) => vec![a],
            TK::If(a, b, c) => vec![a, b, c],
            TK::Helper(_, v) | TK::CallFn(_, v) | TK::Concat(v) | TK::List(v) => v.iter().collect(),
        }
    }
    pub fn children_mut(&mut self) -> Vec<&mut TExpr> {
        match &mut self.kind {
            TK::Const(_) | TK::Var(_) | TK::Weight(_) | TK::Neuron(_) | TK::Slot(_) => vec![],
            TK::Bin(_, a, b) | TK::Pow(a, b) | TK::Cmp(_, a, b) | TK::And(a, b) | TK::Or(a, b) | TK::Index(a, b) => {
                vec![a, b]
            }
            TK::Not(a) | TK::Neg(a) | TK::ToReal(a) | TK::Math(_, a) | TK::Field(_, a) => vec![a],
            TK::If(a, b, c) => vec![a, b, c],
            TK::Helper(_, v) | TK::CallFn(_, v) | TK::Concat(v) | TK::List(v) => v.iter_mut().collect(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TLink {
    /// `None` means `end`.
    pub target: Option<usize>,
    pub when: Option<TExpr>,
    /// Log-odds of taking this link.
    pub act: TExpr,
    /// Position in `Module::links`, for traffic counts.
    pub id: usize,
}

#[derive(Clone, Debug)]
pub enum TStmt {
    Let(usize, TExpr),
    If(TExpr, Vec<TStmt>, Vec<TStmt>),
    While(TExpr, Vec<TStmt>, u32),
    ForRange { var: usize, lo: TExpr, hi: TExpr, inclusive: bool, body: Vec<TStmt>, line: u32 },
    ForIn { var: usize, list: TExpr, body: Vec<TStmt>, line: u32 },
    Require(TExpr, u32),
    Reward(TExpr),
    Say(Role, TExpr),
    /// Interned tag name, then the value.
    Tag(u64, TExpr),
    /// Tool number, then arguments in declared order.
    Call(usize, Vec<TExpr>),
    Fire(Vec<TLink>, u32),
    Return(TExpr),
    Block(Vec<TStmt>),
    /// Remembers how much work has been done so far, for the `Ghost` that follows.
    Mark,
    /// A second run that is allowed to go wrong: any failure in it rejects the pulse.
    Ghost(Vec<TStmt>, u32),
    Break,
    Continue,
}

#[derive(Clone, Debug)]
pub struct Node {
    pub name: String,
    pub body: Vec<TStmt>,
    pub line: u32,
    pub reached: bool,
}

#[derive(Clone, Debug)]
pub struct Neuron {
    pub name: String,
    pub expr: TExpr,
}

#[derive(Clone, Debug)]
pub struct Func {
    pub name: String,
    pub params: usize,
    pub slots: usize,
    pub ret: Ty,
    /// Stands for a Python or JavaScript function, which could not call itself this deeply.
    pub shallow: bool,
    pub body: Vec<TStmt>,
    pub line: u32,
}

#[derive(Clone, Debug)]
pub struct ToolSpec {
    pub name: String,
    pub about: Option<String>,
    pub params: Vec<(String, Ty)>,
}

/// Text and lists that live as long as the program. Layout matches the runtime's: a length word, then data.
#[derive(Default, Clone)]
pub struct Pool {
    mem: Vec<std::sync::Arc<[u64]>>,
    texts: HashMap<String, u64>,
}

impl Pool {
    pub fn text(&mut self, s: &str) -> u64 {
        if let Some(p) = self.texts.get(s) {
            return *p;
        }
        let mut words = vec![0u64; 1 + s.len().div_ceil(8)];
        words[0] = s.len() as u64;
        for (i, b) in s.bytes().enumerate() {
            words[1 + i / 8] |= (b as u64) << (8 * (i % 8));
        }
        let p = self.keep(words);
        self.texts.insert(s.to_string(), p);
        p
    }
    pub fn list(&mut self, items: &[u64]) -> u64 {
        let mut words = vec![items.len() as u64];
        words.extend_from_slice(items);
        self.keep(words)
    }
    fn keep(&mut self, words: Vec<u64>) -> u64 {
        let a: std::sync::Arc<[u64]> = words.into();
        let p = a.as_ptr() as u64;
        self.mem.push(a);
        p
    }
}

#[derive(Clone)]
pub struct Module {
    pub name: String,
    pub seed: Option<u64>,
    pub learn: Option<Learn>,
    pub mix: Option<crate::ast::Mix>,
    pub share: f64,
    pub pool: Pool,
    pub slots: usize,
    /// Runs before the first node.
    pub init: Vec<TStmt>,
    pub nodes: Vec<Node>,
    pub entry: usize,
    /// In dependency order: a neuron only reads neurons before it.
    pub neurons: Vec<Neuron>,
    /// Name and starting value of every learnable weight.
    pub weights: Vec<(String, f64)>,
    pub fns: Vec<Func>,
    pub tools: Vec<ToolSpec>,
    /// From and to, for reports. `None` is `end`.
    pub links: Vec<(usize, Option<usize>)>,
    /// The program writes `rejected` answers, so it makes preference pairs.
    pub preference: bool,
    pub warnings: Vec<Diag>,
}
