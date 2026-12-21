//! Spider: a native, JIT-compiled neural-net language whose programs generate LLM data.
//!
//! Pipeline: source -> lexer -> parser -> checker (typed IR) -> x86-64 JIT -> learn -> re-JIT -> data.

#[cfg(not(target_arch = "x86_64"))]
compile_error!("Spider compiles programs to x86-64 machine code and has no fallback for other CPUs");

pub mod ast;
pub mod check;
pub mod clean;
pub mod diag;
pub mod fold;
pub mod ir;
pub mod jit;
pub mod learn;
pub mod lexer;
pub mod mirror;
pub mod output;
pub mod parser;
pub mod run;
pub mod runtime;
pub mod x64;

/// Source text to a checked module, or every problem found.
pub fn compile_source(src: &str) -> Result<ir::Module, Vec<diag::Diag>> {
    let src = src.replace("\r\n", "\n");
    let tokens = lexer::lex(&src).map_err(|d| vec![d])?;
    let program = parser::parse(tokens)?;
    check::check(&program)
}
