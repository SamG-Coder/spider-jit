//! The untyped program, exactly as written.

use crate::diag::Pos;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    In,
}

#[derive(Clone, Debug)]
pub struct Expr {
    pub kind: ExprKind,
    pub pos: Pos,
}

#[derive(Clone, Debug)]
pub enum ExprKind {
    Int(i64),
    Real(f64),
    Bool(bool),
    Text(Vec<TextPart>),
    Name(String),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Neg(Box<Expr>),
    Not(Box<Expr>),
    If(Box<Expr>, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
    Index(Box<Expr>, Box<Expr>),
    Field(Box<Expr>, String),
    List(Vec<Expr>),
    /// `~0.5`: a learnable number and its starting value.
    Weight(f64),
    /// `~(a, b)`: every input times its own learnable weight, plus a learnable bias.
    Dense(Vec<Expr>),
}

#[derive(Clone, Debug)]
pub enum TextPart {
    Lit(String),
    Expr(Expr, Option<String>),
}

#[derive(Clone, Debug)]
pub enum Activation {
    None,
    Expr(Expr),
    /// `60%` or `~60%` (learnable).
    Share(f64, bool),
}

/// One outgoing link: `target when cond : activation`.
#[derive(Clone, Debug)]
pub struct Link {
    pub target: String,
    pub when: Option<Expr>,
    pub act: Activation,
    pub pos: Pos,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Result,
    Rejected,
}

#[derive(Clone, Debug)]
pub struct Stmt {
    pub kind: StmtKind,
    pub pos: Pos,
}

#[derive(Clone, Debug)]
pub enum StmtKind {
    Let(String, Expr),
    /// `x = e` or `x += e`: the variable must already exist.
    Set(String, Option<BinOp>, Expr),
    If(Expr, Vec<Stmt>, Vec<Stmt>),
    While(Expr, Vec<Stmt>),
    ForRange { var: String, lo: Expr, hi: Expr, inclusive: bool, body: Vec<Stmt> },
    ForIn { var: String, list: Expr, body: Vec<Stmt> },
    Require(Expr),
    Reward(Expr),
    Say(Role, Expr),
    Tag(String, Expr),
    Call(String, Vec<(String, Expr)>),
    /// `-> a : x, b : y`: leave for one of these nodes.
    Fire(Vec<Link>),
    Return(Expr),
    Break,
    Continue,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypeName {
    Int,
    Real,
    Bool,
    Text,
}

/// `int` or `[int]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TypeExpr {
    pub base: TypeName,
    pub list: bool,
}

#[derive(Clone, Debug)]
pub struct Param {
    pub name: String,
    pub ty: TypeExpr,
}

#[derive(Clone, Debug)]
pub struct BankDecl {
    pub name: String,
    pub cols: Vec<String>,
    pub rows: Vec<(Pos, Vec<Expr>)>,
    pub pos: Pos,
}

#[derive(Clone, Debug)]
pub struct NeuronDecl {
    pub name: String,
    /// `Some(n)` for `layer name[n]`.
    pub width: Option<usize>,
    pub expr: Expr,
    pub pos: Pos,
}

#[derive(Clone, Debug)]
pub struct FnDecl {
    pub name: String,
    pub params: Vec<Param>,
    pub ret: TypeExpr,
    pub body: Vec<Stmt>,
    pub pos: Pos,
}

#[derive(Clone, Debug)]
pub struct ToolDecl {
    pub name: String,
    pub params: Vec<Param>,
    pub about: Option<String>,
    pub pos: Pos,
}

#[derive(Clone, Debug)]
pub struct NodeDecl {
    pub name: String,
    pub body: Vec<Stmt>,
    pub pos: Pos,
}

#[derive(Clone, Debug)]
pub struct Learn {
    pub pulses: u64,
    pub rate: f64,
    pub entropy: f64,
    pub reject: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Program {
    pub name: String,
    pub seed: Option<u64>,
    pub learn: Option<Learn>,
    pub consts: Vec<(String, Expr)>,
    pub banks: Vec<BankDecl>,
    pub neurons: Vec<NeuronDecl>,
    pub fns: Vec<FnDecl>,
    pub tools: Vec<ToolDecl>,
    pub nodes: Vec<NodeDecl>,
    /// `a -> b` written outside any node: source, then its links.
    pub links: Vec<(String, Pos, Vec<Link>)>,
}
