//! Works constants out ahead of time. After learning, weights count as constants too,
//! so the second compile burns what was learned straight into the machine code.

use crate::ir::*;
use crate::runtime as rt;

fn f(e: &TExpr) -> Option<f64> {
    match e.kind {
        TK::Const(b) => Some(f64::from_bits(b)),
        _ => None,
    }
}

/// Calls the same runtime function the generated code would call, so results are bit-identical.
fn math(m: Math, x: f64) -> Option<f64> {
    let h: rt::Helper = match m {
        Math::Sigmoid => rt::m_sigmoid,
        Math::Tanh => rt::m_tanh,
        Math::Exp => rt::m_exp,
        Math::Sin => rt::m_sin,
        Math::Cos => rt::m_cos,
        Math::Log if x > 0.0 => rt::m_log,
        Math::Sqrt if x >= 0.0 => rt::m_sqrt,
        Math::Relu => return Some(if x > 0.0 { x } else { 0.0 }),
        Math::Abs => return Some(x.abs()),
        _ => return None,
    };
    let mut ctx = rt::Ctx::new(&[]);
    Some(f64::from_bits(unsafe { h(&mut ctx, x.to_bits(), 0, 0) }))
}

/// `weights` and `neurons` are what those references stand for, when known.
pub fn fold(e: &mut TExpr, weights: Option<&[f64]>, neurons: &[Option<f64>]) {
    for c in e.children_mut() {
        fold(c, weights, neurons);
    }
    let real = |x: f64| Some(x.to_bits());
    let value: Option<u64> = match &e.kind {
        TK::Weight(w) => weights.map(|ws| ws[*w].to_bits()),
        TK::Neuron(n) => neurons.get(*n).copied().flatten().map(f64::to_bits),
        TK::Neg(a) if a.ty == Ty::Real => f(a).and_then(|x| real(-x)),
        TK::Neg(a) => match a.kind {
            TK::Const(b) => (b as i64).checked_neg().map(|v| v as u64),
            _ => None,
        },
        TK::ToReal(a) => match a.kind {
            TK::Const(b) => real(b as i64 as f64),
            _ => None,
        },
        TK::Math(m, a) => f(a).and_then(|x| math(*m, x)).and_then(real),
        TK::Bin(op, a, b) if e.ty == Ty::Real => match (f(a), f(b)) {
            (Some(x), Some(y)) => match op {
                Op::Add => real(x + y),
                Op::Sub => real(x - y),
                Op::Mul => real(x * y),
                Op::Div if y != 0.0 => real(x / y),
                Op::Min => real(if x < y { x } else { y }),
                Op::Max => real(if x > y { x } else { y }),
                _ => None,
            },
            _ => None,
        },
        TK::Bin(op, a, b) => match (&a.kind, &b.kind) {
            (TK::Const(x), TK::Const(y)) => {
                let (x, y) = (*x as i64, *y as i64);
                match op {
                    Op::Add => x.checked_add(y),
                    Op::Sub => x.checked_sub(y),
                    Op::Mul => x.checked_mul(y),
                    Op::Min => Some(x.min(y)),
                    Op::Max => Some(x.max(y)),
                    _ => None,
                }
                .map(|v| v as u64)
            }
            _ => None,
        },
        _ => None,
    };
    if let Some(v) = value {
        e.kind = TK::Const(v);
    }
}

fn stmt_exprs(s: &mut TStmt, go: &mut dyn FnMut(&mut TExpr)) {
    let block = |b: &mut Vec<TStmt>, go: &mut dyn FnMut(&mut TExpr)| b.iter_mut().for_each(|s| stmt_exprs(s, go));
    match s {
        TStmt::Let(_, e) | TStmt::Require(e, _) | TStmt::Reward(e) | TStmt::Say(_, e) | TStmt::Tag(_, e) | TStmt::Return(e) => go(e),
        TStmt::If(c, a, b) => {
            go(c);
            block(a, go);
            block(b, go);
        }
        TStmt::While(c, b, _) => {
            go(c);
            block(b, go);
        }
        TStmt::ForRange { lo, hi, body, .. } => {
            go(lo);
            go(hi);
            block(body, go);
        }
        TStmt::ForIn { list, body, .. } => {
            go(list);
            block(body, go);
        }
        TStmt::Call(_, args) => args.iter_mut().for_each(go),
        TStmt::Fire(links, _) => {
            for l in links {
                if let Some(w) = &mut l.when {
                    go(w);
                }
                go(&mut l.act);
            }
        }
        TStmt::Block(b) | TStmt::Ghost(b, _) => block(b, go),
        TStmt::Break | TStmt::Continue | TStmt::Mark => {}
    }
}

/// Folds the whole module; with `weights`, bakes them in.
pub fn fold_module(m: &mut Module, weights: Option<&[f64]>) {
    let mut known: Vec<Option<f64>> = Vec::new();
    for n in &mut m.neurons {
        fold(&mut n.expr, weights, &known);
        known.push(f(&n.expr));
    }
    let mut go = |e: &mut TExpr| fold(e, weights, &known);
    m.init.iter_mut().for_each(|s| stmt_exprs(s, &mut go));
    for n in &mut m.nodes {
        n.body.iter_mut().for_each(|s| stmt_exprs(s, &mut go));
    }
    for n in &mut m.fns {
        n.body.iter_mut().for_each(|s| stmt_exprs(s, &mut go));
    }
}
