//! Source text to tokens. Strings are split into literal and `{expr}` parts here,
//! so interpolated expressions keep their real line and column.

use crate::diag::{Diag, Pos};

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Ident(String),
    Int(i64),
    Real(f64),
    Str(Vec<Part>),
    Sym(&'static str),
    Eof,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Lit(String),
    /// Tokens of the expression, then the format spec after `:` if any.
    Expr(Vec<Token>, Option<String>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub tok: Tok,
    pub pos: Pos,
}

/// Longest first, so that `..=` wins over `..`.
const SYMBOLS: &[&str] = &[
    "..=", "->", "..", "//", "**", "==", "!=", "<=", ">=", "+=", "-=", "*=", "(", ")", "[", "]", "{", "}", ",", ":",
    ".", "+", "-", "*", "/", "%", "<", ">", "=", "~",
];

/// Stands for a newline written as `\n`, which must not count as a source line when dedenting.
const ESCAPED_NEWLINE: char = '\u{F8FF}';

struct Lexer {
    chars: Vec<char>,
    i: usize,
    line: u32,
    col: u32,
}

pub fn lex(src: &str) -> Result<Vec<Token>, Diag> {
    let src = src.strip_prefix('\u{FEFF}').unwrap_or(src);
    let mut lx = Lexer { chars: src.chars().collect(), i: 0, line: 1, col: 1 };
    let mut out = lx.tokens(false)?;
    out.push(Token { tok: Tok::Eof, pos: lx.pos() });
    Ok(out)
}

impl Lexer {
    fn pos(&self) -> Pos {
        Pos { line: self.line, col: self.col }
    }
    fn peek(&self, k: usize) -> char {
        self.chars.get(self.i + k).copied().unwrap_or('\0')
    }
    fn eof(&self) -> bool {
        self.i >= self.chars.len()
    }
    fn bump(&mut self) -> char {
        let c = self.peek(0);
        self.i += 1;
        if c == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        c
    }
    fn skip(&mut self, n: usize) {
        for _ in 0..n {
            self.bump();
        }
    }
    fn looking_at(&self, s: &str) -> bool {
        s.chars().enumerate().all(|(k, c)| self.peek(k) == c)
    }

    /// With `in_braces`, stops at the `}` or `:` that ends an interpolated expression.
    fn tokens(&mut self, in_braces: bool) -> Result<Vec<Token>, Diag> {
        let mut out = Vec::new();
        let mut depth = 0i32;
        loop {
            while !self.eof() && (self.peek(0).is_whitespace() || self.peek(0) == ';') {
                self.bump();
            }
            if self.eof() {
                return Ok(out);
            }
            let c = self.peek(0);
            let pos = self.pos();
            if c == '#' {
                while !self.eof() && self.peek(0) != '\n' {
                    self.bump();
                }
                continue;
            }
            if in_braces && depth == 0 && (c == '}' || c == ':') {
                return Ok(out);
            }
            if c == '"' || (c == 'r' && self.peek(1) == '"') {
                let parts = self.string()?;
                out.push(Token { tok: Tok::Str(parts), pos });
                continue;
            }
            if c.is_ascii_digit() {
                let tok = self.number()?;
                out.push(Token { tok, pos });
                continue;
            }
            if c.is_alphabetic() || c == '_' {
                let mut s = String::new();
                while self.peek(0).is_alphanumeric() || self.peek(0) == '_' {
                    s.push(self.bump());
                }
                out.push(Token { tok: Tok::Ident(s), pos });
                continue;
            }
            // Spellings from other languages that mean exactly one thing here.
            let alias = if self.looking_at("&&") {
                Some(("and", 2))
            } else if self.looking_at("||") {
                Some(("or", 2))
            } else if c == '!' && self.peek(1) != '=' {
                Some(("not", 1))
            } else {
                None
            };
            if let Some((word, n)) = alias {
                self.skip(n);
                out.push(Token { tok: Tok::Ident(word.into()), pos });
                continue;
            }
            match SYMBOLS.iter().find(|s| self.looking_at(s)) {
                Some(s) => {
                    self.skip(s.len());
                    match *s {
                        "(" | "[" | "{" => depth += 1,
                        ")" | "]" | "}" => depth -= 1,
                        _ => {}
                    }
                    out.push(Token { tok: Tok::Sym(s), pos });
                }
                None if c == '\'' => {
                    return Err(Diag::error(pos, "strings use double quotes").hint("write \"text\", not 'text'"))
                }
                None => return Err(Diag::error(pos, format!("unexpected character `{}`", c))),
            }
        }
    }

    fn number(&mut self) -> Result<Tok, Diag> {
        let pos = self.pos();
        let mut s = String::new();
        let mut real = false;
        loop {
            let c = self.peek(0);
            if c.is_ascii_digit() {
                s.push(self.bump());
            } else if c == '_' && self.peek(1).is_ascii_digit() {
                self.bump();
            } else if c == '.' && !real && self.peek(1).is_ascii_digit() {
                real = true;
                s.push(self.bump());
            } else if (c == 'e' || c == 'E')
                && (self.peek(1).is_ascii_digit() || (matches!(self.peek(1), '+' | '-') && self.peek(2).is_ascii_digit()))
            {
                real = true;
                s.push(self.bump());
                s.push(self.bump());
                while self.peek(0).is_ascii_digit() {
                    s.push(self.bump());
                }
                break;
            } else {
                break;
            }
        }
        if real {
            Ok(Tok::Real(s.parse().map_err(|_| Diag::error(pos, "malformed number"))?))
        } else {
            s.parse().map(Tok::Int).map_err(|_| {
                Diag::error(pos, "integer is too large").hint("integers are 64-bit; the largest is 9223372036854775807")
            })
        }
    }

    fn string(&mut self) -> Result<Vec<Part>, Diag> {
        let start = self.pos();
        let raw = self.peek(0) == 'r';
        if raw {
            self.bump();
        }
        let triple = self.looking_at("\"\"\"");
        let quote = if triple { "\"\"\"" } else { "\"" };
        self.skip(quote.len());
        let mut parts = Vec::new();
        let mut lit = String::new();
        loop {
            if self.eof() || (!triple && self.peek(0) == '\n') {
                return Err(Diag::error(start, "string is never closed")
                    .hint("use \"\"\"...\"\"\" for text that spans several lines"));
            }
            if self.looking_at(quote) {
                self.skip(quote.len());
                break;
            }
            let pos = self.pos();
            let c = self.bump();
            if raw {
                lit.push(c);
                continue;
            }
            match c {
                '\\' => lit.push(match self.bump() {
                    'n' => ESCAPED_NEWLINE,
                    't' => '\t',
                    'r' => '\r',
                    '"' => '"',
                    '\\' => '\\',
                    '{' => '{',
                    '}' => '}',
                    c => {
                        return Err(Diag::error(pos, format!("unknown escape `\\{}`", c))
                            .hint("escapes are \\n \\t \\r \\\" \\\\ ; use r\"...\" to turn escapes off"))
                    }
                }),
                '{' if self.peek(0) == '{' => {
                    self.bump();
                    lit.push('{');
                }
                '}' if self.peek(0) == '}' => {
                    self.bump();
                    lit.push('}');
                }
                '}' => return Err(Diag::error(pos, "single `}` in text").hint("write }} for a literal brace")),
                '{' => {
                    let mut toks = self.tokens(true)?;
                    let mut fmt = None;
                    if self.peek(0) == ':' {
                        self.bump();
                        let mut f = String::new();
                        while !self.eof() && self.peek(0) != '}' && self.peek(0) != '\n' {
                            f.push(self.bump());
                        }
                        fmt = Some(f);
                    }
                    if self.peek(0) != '}' || toks.is_empty() {
                        return Err(Diag::error(pos, "`{` starts an expression that is empty or never closed")
                            .hint("write {{ and }} for literal braces"));
                    }
                    toks.push(Token { tok: Tok::Eof, pos: self.pos() });
                    self.bump();
                    parts.push(Part::Lit(std::mem::take(&mut lit)));
                    parts.push(Part::Expr(toks, fmt));
                }
                c => lit.push(c),
            }
        }
        parts.push(Part::Lit(lit));
        if triple {
            dedent(&mut parts);
        }
        for p in &mut parts {
            if let Part::Lit(s) = p {
                *s = s.replace(ESCAPED_NEWLINE, "\n");
            }
        }
        parts.retain(|p| !matches!(p, Part::Lit(s) if s.is_empty()));
        Ok(parts)
    }
}

/// Drops the line breaks next to the triple quotes and the indentation shared by all lines.
fn dedent(parts: &mut [Part]) {
    let opens_with_newline = matches!(&parts[0], Part::Lit(s) if s.trim_start_matches([' ', '\t']).starts_with('\n'));
    if let (true, Part::Lit(s)) = (opens_with_newline, &mut parts[0]) {
        *s = s[s.find('\n').unwrap()..].to_string();
    }
    let several = parts.len() > 1;
    if let Some(Part::Lit(s)) = parts.last_mut() {
        if let Some(k) = s.rfind('\n') {
            // In a one-line string the break after the opening quotes is not also the closing one.
            if s[k..].trim().is_empty() && (k > 0 || several || !opens_with_newline) {
                s.truncate(k);
            }
        }
    }
    let count = parts.len();
    let mut indent = usize::MAX;
    for (pi, p) in parts.iter().enumerate() {
        if let Part::Lit(s) = p {
            let lines: Vec<&str> = s.split('\n').collect();
            for (li, l) in lines.iter().enumerate().skip(1) {
                let runs_into_expr = li + 1 == lines.len() && pi + 1 < count;
                if runs_into_expr || !l.trim_matches([' ', '\t']).is_empty() {
                    indent = indent.min(l.len() - l.trim_start_matches([' ', '\t']).len());
                }
            }
        }
    }
    if indent == usize::MAX {
        indent = 0;
    }
    for p in parts.iter_mut() {
        if let Part::Lit(s) = p {
            let mut out = String::new();
            for (li, l) in s.split('\n').enumerate() {
                if li > 0 {
                    out.push('\n');
                    let ws = l.len() - l.trim_start_matches([' ', '\t']).len();
                    out.push_str(&l[ws.min(indent)..]);
                } else {
                    out.push_str(l);
                }
            }
            *s = out;
        }
    }
    if let (true, Part::Lit(s)) = (opens_with_newline, &mut parts[0]) {
        if s.starts_with('\n') {
            s.remove(0);
        }
    }
}
