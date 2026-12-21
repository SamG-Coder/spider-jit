//! Problems reported to whoever (usually an AI) wrote the program.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Pos {
    pub line: u32,
    pub col: u32,
}

#[derive(Clone, Debug)]
pub struct Diag {
    pub warning: bool,
    pub pos: Pos,
    pub msg: String,
    pub hint: Option<String>,
}

impl Diag {
    pub fn error(pos: Pos, msg: impl Into<String>) -> Diag {
        Diag { warning: false, pos, msg: msg.into(), hint: None }
    }
    pub fn warn(pos: Pos, msg: impl Into<String>) -> Diag {
        Diag { warning: true, pos, msg: msg.into(), hint: None }
    }
    pub fn hint(mut self, h: impl Into<String>) -> Diag {
        self.hint = Some(h.into());
        self
    }

    /// Human form: message, the source line, a caret, and the hint.
    pub fn render(&self, file: &str, src: &str) -> String {
        let kind = if self.warning { "warning" } else { "error" };
        let mut s = format!("{}:{}:{}: {}: {}\n", file, self.pos.line, self.pos.col, kind, self.msg);
        if let Some(line) = src.lines().nth(self.pos.line.saturating_sub(1) as usize) {
            let pad: String = line
                .chars()
                .take(self.pos.col.saturating_sub(1) as usize)
                .map(|c| if c == '\t' { '\t' } else { ' ' })
                .collect();
            s += &format!("  | {}\n  | {}^\n", line, pad);
        }
        if let Some(h) = &self.hint {
            s += &format!("  = hint: {}\n", h);
        }
        s
    }

    pub fn json(&self) -> String {
        use crate::output::json_str;
        format!(
            "{{\"severity\":{},\"line\":{},\"col\":{},\"message\":{},\"hint\":{}}}",
            json_str(if self.warning { "warning" } else { "error" }),
            self.pos.line,
            self.pos.col,
            json_str(&self.msg),
            self.hint.as_deref().map(json_str).unwrap_or_else(|| "null".into())
        )
    }
}

/// Closest known name, for "did you mean" hints.
pub fn nearest<'a>(name: &str, known: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    known
        .map(|k| (distance(name, k), k))
        .filter(|(d, k)| *d <= 1 + k.len().max(name.len()) / 4)
        .min()
        .map(|(_, k)| k)
}

fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = prev + (ca != *cb) as usize;
            prev = row[j + 1];
            row[j + 1] = cost.min(prev + 1).min(row[j] + 1);
        }
    }
    row[b.len()]
}
