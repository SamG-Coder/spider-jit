//! What generated machine code calls into: text, lists, randomness, sampling and output.
//!
//! Every helper has the same shape, `(ctx, a, b, c) -> word`, with reals passed as their bits.
//! A helper that fails sets `ctx.trap`; the generated code checks it right after the call.

use crate::ast::Role;
use crate::ir::{ToolSpec, Ty, LIST};
use std::collections::HashMap;

pub type Helper = unsafe extern "win64" fn(*mut Ctx, u64, u64, u64) -> u64;

pub mod trap {
    pub const REJECT: u64 = 1;
    pub const FUEL: u64 = 2;
    pub const STACK: u64 = 3;
    pub const OVERFLOW: u64 = 4;
    pub const DIV_ZERO: u64 = 5;
    pub const INDEX: u64 = 6;
    pub const MEMORY: u64 = 7;
    pub const NO_LINK: u64 = 8;
    /// Anything else; the text is in `ctx.why`.
    pub const OTHER: u64 = 9;
    pub const DEEP: u64 = 10;
}

/// The first fields are read and written by generated code at fixed offsets.
#[repr(C)]
pub struct Ctx {
    pub trap: u64,
    pub line: u64,
    pub fuel: i64,
    pub stack_limit: u64,
    pub reward: f64,
    pub logp: f64,
    pub hits: *mut u64,
    pub weights: *const f64,
    pub grads: *mut f64,
    pub d0: u64,
    pub d1: u64,
    /// Set while a mirror's faulty copy runs.
    pub ghost: u64,
    /// The slip happens after this many times past its spot; -1 once it has.
    pub slip_skip: i64,
    pub slip_by: i64,
    /// Fuel left when the last mirror began.
    pub mark: u64,
    /// How many mirrored functions are active.
    pub depth: u64,

    pub rng: u64,
    pub why: String,
    pub arena: Arena,
    pub msgs: Vec<Msg>,
    pub tags: Vec<(u64, u64, u64)>,
    pub rejected: Option<u64>,
    pub tools: *const ToolSpec,
    pub freq: Frequencies,
}

pub enum Msg {
    Say(Role, u64),
    /// Tool number, then its arguments as JSON.
    Call(usize, String),
}

/// How often each `rarity` key has come up lately. Only used while learning.
#[derive(Default)]
pub struct Frequencies {
    pub counts: HashMap<String, f64>,
    pub total: f64,
    pub pulse_keys: Vec<String>,
}

/// Python stops at about 1000 nested calls.
pub const SHALLOW: u64 = 900;
pub const FUEL_PER_PULSE: i64 = 20_000_000;
const ARENA_LIMIT: usize = 8 << 20; // words, 64 MB
const CHUNK: usize = 8 << 10;
const MAX_MESSAGES: usize = 10_000;

/// Bump memory, emptied after every pulse.
pub struct Arena {
    chunks: Vec<Vec<u64>>,
    chunk: usize,
    used: usize,
    total: usize,
}

impl Arena {
    fn new() -> Arena {
        Arena { chunks: vec![vec![0; CHUNK]], chunk: 0, used: 0, total: 0 }
    }
    fn reset(&mut self) {
        // Big one-off blocks are not kept around.
        self.chunks.retain(|c| c.len() == CHUNK);
        self.chunk = 0;
        self.used = 0;
        self.total = 0;
    }
    fn alloc(&mut self, words: usize) -> Option<*mut u64> {
        self.total = self.total.checked_add(words)?;
        if self.total > ARENA_LIMIT {
            return None;
        }
        if words > CHUNK {
            let mut big = vec![0; words];
            let p = big.as_mut_ptr();
            // Goes in front of the current chunk, which stays current.
            self.chunks.insert(self.chunk, big);
            self.chunk += 1;
            return Some(p);
        }
        if self.used + words > CHUNK {
            self.chunk += 1;
            self.used = 0;
            if self.chunk == self.chunks.len() {
                self.chunks.push(vec![0; CHUNK]);
            }
        }
        let p = unsafe { self.chunks[self.chunk].as_mut_ptr().add(self.used) };
        self.used += words;
        Some(p)
    }
}

static EMPTY: u64 = 0;
fn empty() -> u64 {
    &EMPTY as *const u64 as u64
}

pub fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

impl Ctx {
    pub fn new(tools: &[ToolSpec]) -> Ctx {
        Ctx {
            trap: 0,
            line: 0,
            fuel: 0,
            stack_limit: 0,
            reward: 0.0,
            logp: 0.0,
            hits: std::ptr::null_mut(),
            weights: std::ptr::null(),
            grads: std::ptr::null_mut(),
            d0: 0,
            d1: 0,
            ghost: 0,
            slip_skip: -1,
            slip_by: 0,
            mark: 0,
            depth: 0,
            rng: 0,
            why: String::new(),
            arena: Arena::new(),
            msgs: Vec::new(),
            tags: Vec::new(),
            rejected: None,
            tools: tools.as_ptr(),
            freq: Frequencies::default(),
        }
    }

    /// Ready for pulse number `pulse`. Its randomness depends on nothing but these two numbers.
    pub fn reset(&mut self, seed: u64, pulse: u64) {
        self.trap = 0;
        self.line = 0;
        self.fuel = FUEL_PER_PULSE;
        self.reward = 0.0;
        self.logp = 0.0;
        self.ghost = 0;
        self.depth = 0;
        self.rng = mix(mix(seed.wrapping_add(0x9E3779B97F4A7C15)) ^ pulse.wrapping_mul(0xD1342543DE82EF95));
        self.arena.reset();
        self.msgs.clear();
        self.tags.clear();
        self.rejected = None;
        self.freq.pulse_keys.clear();
    }

    pub fn next(&mut self) -> u64 {
        self.rng = self.rng.wrapping_add(0x9E3779B97F4A7C15);
        mix(self.rng)
    }
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
    fn below(&mut self, n: u64) -> u64 {
        ((self.next() as u128 * n as u128) >> 64) as u64
    }

    pub fn fail(&mut self, code: u64) -> u64 {
        if self.trap == 0 {
            self.trap = code;
        }
        empty()
    }
    fn other(&mut self, why: impl Into<String>) -> u64 {
        if self.trap == 0 {
            self.trap = trap::OTHER;
            self.why = why.into();
        }
        empty()
    }

    fn make_text(&mut self, len: usize, fill: impl FnOnce(&mut [u8])) -> u64 {
        match self.arena.alloc(1 + len.div_ceil(8)) {
            None => self.fail(trap::MEMORY),
            Some(p) => unsafe {
                *p = len as u64;
                fill(std::slice::from_raw_parts_mut(p.add(1) as *mut u8, len));
                p as u64
            },
        }
    }
    fn text(&mut self, s: &str) -> u64 {
        self.make_text(s.len(), |b| b.copy_from_slice(s.as_bytes()))
    }
    fn list(&mut self, items: &[u64]) -> u64 {
        match self.arena.alloc(1 + items.len()) {
            None => self.fail(trap::MEMORY),
            Some(p) => unsafe {
                *p = items.len() as u64;
                std::ptr::copy_nonoverlapping(items.as_ptr(), p.add(1), items.len());
                p as u64
            },
        }
    }

    /// What went wrong, in words.
    pub fn trap_message(&self) -> String {
        match self.trap {
            trap::REJECT => "rejected by `require`".into(),
            trap::FUEL => "this pulse ran too long (over 20 million steps); is there a loop that never ends?".into(),
            trap::DEEP => "a mirrored function calls itself over 900 deep, which Python would refuse".into(),
            trap::STACK => "functions call themselves too deeply".into(),
            trap::OVERFLOW => "integer overflow: the result does not fit in 64 bits".into(),
            trap::DIV_ZERO => "division by zero".into(),
            trap::INDEX => format!("index {} is outside a list of length {}", self.d0 as i64, self.d1),
            trap::MEMORY => "this pulse used more than 64 MB of text and lists".into(),
            trap::NO_LINK => "no link is open: every `when` was false".into(),
            _ => self.why.clone(),
        }
    }
}

/// # Safety
/// `p` must be a text value made by this runtime or a `Pool`, still alive.
pub unsafe fn txt<'a>(p: u64) -> &'a str {
    let len = *(p as *const u64) as usize;
    std::str::from_utf8_unchecked(std::slice::from_raw_parts((p as *const u8).add(8), len))
}
/// # Safety
/// `p` must be a list value made by this runtime or a `Pool`, still alive.
pub unsafe fn lst<'a>(p: u64) -> &'a [u64] {
    std::slice::from_raw_parts((p as *const u64).add(1), *(p as *const u64) as usize)
}

fn r(bits: u64) -> f64 {
    f64::from_bits(bits)
}

// ---- turning values into text ----

/// Up to 12 significant digits, so 0.1 + 0.2 reads 0.3.
pub fn fmt_real(x: f64) -> String {
    let y: f64 = format!("{:.11e}", x).parse().unwrap_or(x);
    if y == 0.0 {
        "0".into()
    } else {
        format!("{}", y)
    }
}

fn group(digits: &str) -> String {
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Any value as text. Text itself is quoted only when it sits inside a list.
pub unsafe fn show(v: u64, code: u64, quote: bool, out: &mut String) -> Result<(), String> {
    if out.len() > ARENA_LIMIT * 8 {
        return Err("this text is larger than 64 MB".into());
    }
    if code >= LIST {
        out.push('[');
        for (i, x) in lst(v).iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            show(*x, code - LIST, true, out)?;
        }
        out.push(']');
        return Ok(());
    }
    match code {
        0 => out.push_str(&(v as i64).to_string()),
        1 if !r(v).is_finite() => return Err("a number here is infinite or undefined, so it cannot be written".into()),
        1 => out.push_str(&fmt_real(r(v))),
        2 => out.push_str(if v != 0 { "true" } else { "false" }),
        _ if quote => crate::output::push_json_str(out, txt(v)),
        _ => out.push_str(txt(v)),
    }
    Ok(())
}

unsafe fn shown(c: *mut Ctx, v: u64, code: u64, quote: bool) -> u64 {
    let mut s = String::new();
    match show(v, code, quote, &mut s) {
        Ok(()) => (*c).text(&s),
        Err(e) => (*c).other(e),
    }
}

// ---- numbers and values as Python and JavaScript write them ----

pub const PYTHON: u64 = 0;
pub const JAVASCRIPT: u64 = 1;
/// Ride along as an unused last argument, so that slips can tell which helper calls are sums.
pub const IS_TIMES: i64 = 0x51_1b_00_01;
pub const IS_DIVIDE: i64 = 0x51_1b_00_02;
/// Flags next to the language.
pub const BRACKET_NEGATIVE: u64 = 2;
pub const LITERAL: u64 = 4;
pub const PRINT: u64 = 8;
/// The largest whole number a JavaScript number holds exactly.
const JS_MAX: u64 = 1 << 53;

/// Digits and exponent of the shortest text that reads back as `x`.
fn scientific(x: f64) -> (String, i32) {
    let short = format!("{:e}", x);
    let digits = short.bytes().take_while(|b| *b != b'e').filter(u8::is_ascii_digit).count();
    // Halfway between two equally short spellings, Python and JavaScript take the even digit.
    let even = format!("{:.*e}", digits - 1, x);
    let s = if even.parse() == Ok(x) { even } else { short };
    let (m, e) = s.split_once('e').unwrap();
    (m.to_string(), e.parse().unwrap())
}

/// Digits laid out in full, without an exponent.
fn spelled_out(m: &str, e: i32) -> String {
    let (sign, m) = m.strip_prefix('-').map_or(("", m), |m| ("-", m));
    let digits = m.replace('.', "");
    if e < 0 {
        return format!("{}0.{}{}", sign, "0".repeat(-e as usize - 1), digits);
    }
    let whole = e as usize + 1;
    if digits.len() <= whole {
        return format!("{}{}{}", sign, digits, "0".repeat(whole - digits.len()));
    }
    format!("{}{}.{}", sign, &digits[..whole], &digits[whole..])
}

pub fn python_real(x: f64) -> String {
    let (m, e) = scientific(x);
    if x != 0.0 && !(-4..16).contains(&e) {
        return format!("{}e{}{:02}", m, if e < 0 { '-' } else { '+' }, e.abs());
    }
    let s = spelled_out(&m, e);
    if s.contains('.') { s } else { s + ".0" }
}

pub fn js_real(x: f64) -> String {
    let (m, e) = scientific(x);
    if x == 0.0 {
        "0".into()
    } else if !(-7 < e && e < 21) {
        format!("{}e{}{}", m, if e < 0 { '-' } else { '+' }, e.abs())
    } else {
        spelled_out(&m, e)
    }
}

fn python_text(s: &str, out: &mut String) -> Result<(), String> {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    out.push(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c)
            }
            c if (' '..='~').contains(&c) || c.is_alphanumeric() => out.push(c),
            c => return Err(format!("not sure how Python would show {:?} in a list", c)),
        }
    }
    out.push(q);
    Ok(())
}

unsafe fn show_as(v: u64, code: u64, flags: u64, inside: bool, out: &mut String) -> Result<(), String> {
    let js = flags & 1 == JAVASCRIPT;
    let literal = flags & LITERAL != 0;
    if out.len() > ARENA_LIMIT * 8 {
        return Err("this text is larger than 64 MB".into());
    }
    if code >= LIST {
        out.push('[');
        for (i, x) in lst(v).iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            show_as(*x, code - LIST, flags & !BRACKET_NEGATIVE, true, out)?;
        }
        out.push(']');
        return Ok(());
    }
    let number = |s: String, out: &mut String| {
        let wrap = flags & BRACKET_NEGATIVE != 0 && s.starts_with('-');
        out.push_str(&if wrap { format!("({})", s) } else { s });
    };
    match code {
        0 if js && (v as i64).unsigned_abs() > JS_MAX => return Err("this whole number is too large for JavaScript to hold exactly".into()),
        0 => number((v as i64).to_string(), out),
        1 if !r(v).is_finite() => return Err("a number here is infinite or undefined, so it cannot be written".into()),
        1 if js && r(v) == 0.0 && r(v).is_sign_negative() && (literal || flags & PRINT != 0) => number("-0".into(), out),
        1 => number(if js { js_real(r(v)) } else { python_real(r(v)) }, out),
        2 if js => out.push_str(if v != 0 { "true" } else { "false" }),
        2 => out.push_str(if v != 0 { "True" } else { "False" }),
        _ => {
            if js && txt(v).chars().any(|c| c as u32 > 0xFFFF) {
                return Err("JavaScript counts characters like this one as two, so it cannot be mirrored".into());
            }
            if literal {
                crate::output::push_json_str(out, txt(v))
            } else if inside {
                python_text(txt(v), out)?
            } else {
                out.push_str(txt(v))
            }
        }
    }
    Ok(())
}

/// A value as source code, for constants.
///
/// # Safety
/// As for `show`.
pub unsafe fn literal(v: u64, code: u64, flags: u64) -> Result<String, String> {
    let mut s = String::new();
    show_as(v, code, flags | LITERAL, false, &mut s)?;
    Ok(s)
}

macro_rules! helpers {
    ($($(#[$doc:meta])* $name:ident($c:ident, $a:pat, $b:pat, $d:pat) $body:block)*) => {
        $($(#[$doc])* pub unsafe extern "win64" fn $name(ctx: *mut Ctx, $a: u64, $b: u64, $d: u64) -> u64 {
            #[allow(unused_variables)]
            let $c = &mut *ctx;
            $body
        })*
    };
}

fn case_word(s: &str) -> String {
    let mut cs = s.chars();
    match cs.next() {
        Some(f) => f.to_uppercase().collect::<String>() + cs.as_str(),
        None => String::new(),
    }
}

unsafe fn same(a: u64, b: u64, code: u64) -> bool {
    match code {
        1 => r(a) == r(b),
        3 => txt(a) == txt(b),
        _ => a == b,
    }
}
unsafe fn order(a: u64, b: u64, code: u64) -> std::cmp::Ordering {
    match code {
        1 => r(a).total_cmp(&r(b)),
        3 => txt(a).cmp(txt(b)),
        _ => (a as i64).cmp(&(b as i64)),
    }
}

fn to_int(c: &mut Ctx, x: f64) -> u64 {
    if x.is_finite() && x.abs() < 9.2e18 {
        x as i64 as u64
    } else {
        c.other("this number is too large (or undefined) to become an int")
    }
}

fn number_words(n: i64) -> String {
    const ONES: [&str; 20] = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    ];
    const TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
    const SCALES: [(u64, &str); 6] = [
        (1_000_000_000_000_000_000, "quintillion"),
        (1_000_000_000_000_000, "quadrillion"),
        (1_000_000_000_000, "trillion"),
        (1_000_000_000, "billion"),
        (1_000_000, "million"),
        (1_000, "thousand"),
    ];
    fn small(n: u64) -> String {
        let mut s = String::new();
        if n >= 100 {
            s = format!("{} hundred", ONES[(n / 100) as usize]);
            if n % 100 > 0 {
                s.push(' ');
            }
        }
        let m = (n % 100) as usize;
        if m >= 20 {
            s += TENS[m / 10];
            if m % 10 > 0 {
                s.push('-');
                s += ONES[m % 10];
            }
        } else if m > 0 || n == 0 {
            s += ONES[m];
        }
        s
    }
    let mut parts = Vec::new();
    let mut u = n.unsigned_abs();
    for (size, name) in SCALES {
        if u >= size {
            parts.push(format!("{} {}", small(u / size), name));
            u %= size;
        }
    }
    if u > 0 || parts.is_empty() {
        parts.push(small(u));
    }
    format!("{}{}", if n < 0 { "minus " } else { "" }, parts.join(" "))
}

fn plural_of(w: &str) -> String {
    let lower = w.to_lowercase();
    let vowel_before_y = lower.len() >= 2 && "aeiou".contains(lower.chars().rev().nth(1).unwrap_or('x'));
    if lower.ends_with('y') && !vowel_before_y {
        format!("{}ies", &w[..w.len() - 1])
    } else if ["s", "x", "z", "ch", "sh"].iter().any(|e| lower.ends_with(e)) {
        format!("{}es", w)
    } else {
        format!("{}s", w)
    }
}

fn article(w: &str) -> &'static str {
    let l = w.to_lowercase();
    let silent_h = ["hour", "honest", "honor", "honour", "heir"].iter().any(|p| l.starts_with(p));
    let sounds_like_you = ["uni", "use", "usu", "eu", "one", "once", "ute"].iter().any(|p| l.starts_with(p))
        && !["unin", "unim"].iter().any(|p| l.starts_with(p));
    if silent_h || (l.starts_with(['a', 'e', 'i', 'o', 'u']) && !sounds_like_you) {
        "an"
    } else {
        "a"
    }
}

/// Clamped `[a, b)`; negative positions count from the end.
fn clamp_range(a: i64, b: i64, len: usize) -> (usize, usize) {
    let fix = |x: i64| (if x < 0 { x.saturating_add(len as i64) } else { x }).clamp(0, len as i64) as usize;
    let (a, b) = (fix(a), fix(b));
    (a, b.max(a))
}

fn int_pow(c: &mut Ctx, base: i64, exp: i64) -> u64 {
    if exp < 0 {
        return c.other("int ** negative int is not an int; write 2.0 ** -1 for a real result");
    }
    let r = if (-1..=1).contains(&base) {
        Some(if exp == 0 || base == 1 || (base == -1 && exp % 2 == 0) { 1 } else { base })
    } else {
        u32::try_from(exp).ok().and_then(|e| base.checked_pow(e))
    };
    match r {
        Some(v) => v as u64,
        None => c.fail(trap::OVERFLOW),
    }
}

fn gcd(a: i64, b: i64) -> u64 {
    let (mut a, mut b) = (a.unsigned_abs(), b.unsigned_abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Log-odds to probabilities, in place. False if they are not finite numbers.
pub fn softmax(x: &mut [f64]) -> bool {
    let top = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !top.is_finite() || x.iter().any(|v| v.is_nan()) {
        return false;
    }
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - top).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
    true
}

helpers! {
    // ---- the net ----

    /// Picks a link. `a` points at `n` log-odds (-inf when closed) and holds probabilities afterwards.
    fire(c, a, n, _) {
        let x = std::slice::from_raw_parts_mut(a as *mut f64, n as usize);
        if x.iter().all(|v| *v == f64::NEG_INFINITY) {
            return c.fail(trap::NO_LINK);
        }
        if !softmax(x) {
            return c.other("a link's activation is infinite or undefined");
        }
        let u = c.unit();
        let mut sum = 0.0;
        let mut pick = 0;
        for (i, p) in x.iter().enumerate() {
            if *p > 0.0 {
                pick = i;
                sum += *p;
                if u < sum {
                    break;
                }
            }
        }
        c.logp += x[pick].ln();
        pick as u64
    }
    unit(c, _, _, _) { c.unit().to_bits() }
    /// ln(share / how often this key has come up): positive for rare keys, negative for common ones.
    rarity(c, key, share, _) {
        let key = txt(key);
        c.freq.pulse_keys.push(key.to_string());
        let kinds = c.freq.counts.len().max(1) as f64;
        let share = if r(share) > 0.0 { r(share) } else { 1.0 / kinds };
        let seen = c.freq.counts.get(key).copied().unwrap_or(0.0) + 0.5;
        let freq = seen / (c.freq.total + 0.5 * kinds);
        (share / freq).ln().clamp(-5.0, 5.0).to_bits()
    }

    // ---- output ----

    say(c, role, t, _) {
        let role = [Role::System, Role::User, Role::Assistant, Role::Result, Role::Rejected][role as usize];
        if role == Role::Rejected { c.rejected = Some(t); return 0 }
        if c.msgs.len() >= MAX_MESSAGES { return c.other("one pulse wrote more than 10,000 messages") }
        c.msgs.push(Msg::Say(role, t));
        0
    }
    tag(c, name, code, v) {
        // Names are interned, so equal names have equal addresses. The last value wins.
        match c.tags.iter_mut().find(|t| t.0 == name) { Some(t) => *t = (name, code, v), None => c.tags.push((name, code, v)) }
        0
    }
    call_tool(c, tool, args, _) {
        let spec = &*c.tools.add(tool as usize);
        let args = std::slice::from_raw_parts(args as *const u64, spec.params.len());
        let mut s = String::from("{");
        for ((name, ty), v) in spec.params.iter().zip(args) {
            if s.len() > 1 { s.push_str(", ") }
            crate::output::push_json_str(&mut s, name);
            s.push_str(": ");
            if let Err(e) = show(*v, Ty::code(*ty), true, &mut s) { return c.other(e) }
        }
        s.push('}');
        if c.msgs.len() >= MAX_MESSAGES { return c.other("one pulse wrote more than 10,000 messages") }
        c.msgs.push(Msg::Call(tool as usize, s));
        0
    }

    // ---- randomness ----

    rand(c, lo, hi, _) {
        let (lo, hi) = (lo as i64, hi as i64);
        if lo > hi { return c.other(format!("rand({}, {}): the low end is above the high end", lo, hi)) }
        let span = (hi as i128 - lo as i128 + 1) as u128;
        let k = if span > u64::MAX as u128 { c.next() } else { c.below(span as u64) };
        (lo as u64).wrapping_add(k)
    }
    uniform(c, lo, hi, _) { let u = c.unit(); (r(lo) + (r(hi) - r(lo)) * u).to_bits() }
    normal(c, mean, sd, _) {
        let (u, v) = (1.0 - c.unit(), c.unit());
        (r(mean) + r(sd) * (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()).to_bits()
    }
    chance(c, p, _, _) { (c.unit() < r(p)) as u64 }
    pick(c, xs, _, _) {
        let xs = lst(xs);
        if xs.is_empty() { return c.other("pick from an empty list") }
        xs[c.below(xs.len() as u64) as usize]
    }
    pick_weighted(c, xs, ws, _) {
        let (xs, ws) = (lst(xs), lst(ws));
        if xs.len() != ws.len() {
            return c.other(format!("pick_weighted needs one weight per item, got {} items and {} weights", xs.len(), ws.len()));
        }
        let total: f64 = ws.iter().map(|w| r(*w)).sum();
        if !(total > 0.0) || !total.is_finite() || ws.iter().any(|w| r(*w) < 0.0) {
            return c.other("pick_weighted needs weights that are zero or more, and not all zero");
        }
        let u = c.unit() * total;
        let mut sum = 0.0;
        let mut last = 0;
        for (i, w) in ws.iter().enumerate() {
            if r(*w) > 0.0 {
                last = i;
                sum += r(*w);
                if u < sum { break }
            }
        }
        xs[last]
    }
    shuffle(c, xs, _, _) {
        let mut v = lst(xs).to_vec();
        for i in (1..v.len()).rev() { let j = c.below(i as u64 + 1) as usize; v.swap(i, j); }
        c.list(&v)
    }
    sample(c, xs, n, _) {
        let mut v = lst(xs).to_vec();
        let n = n as i64;
        if n < 0 || n as usize > v.len() {
            return c.other(format!("sample of {} from a list of length {}", n, v.len()));
        }
        for i in 0..n as usize { let j = i + c.below((v.len() - i) as u64) as usize; v.swap(i, j); }
        c.list(&v[..n as usize])
    }

    // ---- numbers ----

    floor_div(c, a, b, _) {
        let (a, b) = (a as i64, b as i64);
        if b == 0 { return c.fail(trap::DIV_ZERO) }
        match a.checked_div(b) {
            Some(q) => (q - (a % b != 0 && (a < 0) != (b < 0)) as i64) as u64,
            None => c.fail(trap::OVERFLOW),
        }
    }
    modulo(c, a, b, _) {
        let (a, b) = (a as i64, b as i64);
        if b == 0 { return c.fail(trap::DIV_ZERO) }
        let m = a.wrapping_rem(b);
        (if m != 0 && (m < 0) != (b < 0) { m + b } else { m }) as u64
    }
    real_floor_div(c, a, b, _) {
        if r(b) == 0.0 { return c.fail(trap::DIV_ZERO) }
        (r(a) / r(b)).floor().to_bits()
    }
    real_modulo(c, a, b, _) {
        if r(b) == 0.0 { return c.fail(trap::DIV_ZERO) }
        let m = r(a) % r(b);
        (if m != 0.0 && (m < 0.0) != (r(b) < 0.0) { m + r(b) } else { m }).to_bits()
    }
    pow_int(c, a, b, _) { int_pow(c, a as i64, b as i64) }
    pow_real(c, a, b, _) { r(a).powf(r(b)).to_bits() }
    abs_int(c, a, _, _) { match (a as i64).checked_abs() { Some(v) => v as u64, None => c.fail(trap::OVERFLOW) } }
    gcd_int(c, a, b, _) { gcd(a as i64, b as i64) }
    lcm_int(c, a, b, _) {
        let g = gcd(a as i64, b as i64);
        if g == 0 { return 0 }
        match ((a as i64).unsigned_abs() / g).checked_mul((b as i64).unsigned_abs()).filter(|v| *v <= i64::MAX as u64) {
            Some(v) => v,
            None => c.fail(trap::OVERFLOW),
        }
    }
    floor(c, x, _, _) { to_int(c, r(x).floor()) }
    ceil(c, x, _, _) { to_int(c, r(x).ceil()) }
    round(c, x, _, _) { to_int(c, r(x).round()) }
    trunc(c, x, _, _) { to_int(c, r(x).trunc()) }
    round_to(c, x, d, _) {
        let k = 10f64.powi((d as i64).clamp(-300, 300) as i32);
        ((r(x) * k).round() / k).to_bits()
    }
    parse_int(c, t, _, _) {
        match txt(t).trim().replace(',', "").parse::<i64>() {
            Ok(n) => n as u64,
            Err(_) => c.other(format!("int(\"{}\"): this text is not a whole number", txt(t))),
        }
    }
    parse_real(c, t, _, _) {
        match txt(t).trim().replace(',', "").parse::<f64>() {
            Ok(n) if n.is_finite() => n.to_bits(),
            _ => c.other(format!("real(\"{}\"): this text is not a number", txt(t))),
        }
    }
    m_sigmoid(c, x, _, _) { (1.0 / (1.0 + (-r(x)).exp())).to_bits() }
    m_tanh(c, x, _, _) { r(x).tanh().to_bits() }
    m_exp(c, x, _, _) { r(x).exp().to_bits() }
    m_log(c, x, _, _) {
        if r(x) <= 0.0 { return c.other(format!("log({}): only numbers above zero have a log", fmt_real(r(x)))) }
        r(x).ln().to_bits()
    }
    m_sqrt(c, x, _, _) {
        if r(x) < 0.0 { return c.other(format!("sqrt({}): negative numbers have no real root", fmt_real(r(x)))) }
        r(x).sqrt().to_bits()
    }
    m_sin(c, x, _, _) { r(x).sin().to_bits() }
    m_cos(c, x, _, _) { r(x).cos().to_bits() }

    // ---- text ----

    concat(c, parts, n, _) {
        let parts = std::slice::from_raw_parts(parts as *const u64, n as usize);
        let len = parts.iter().map(|p| txt(*p).len()).sum();
        c.make_text(len, |out| {
            let mut at = 0;
            for p in parts { let s = txt(*p).as_bytes(); out[at..at + s.len()].copy_from_slice(s); at += s.len(); }
        })
    }
    to_text(c, v, code, _) { shown(c, v, code, false) }
    to_json(c, v, code, _) { shown(c, v, code, true) }
    /// `spec` packs decimals + 1 (low byte), zero-padded width (next byte) and commas (bit 16).
    fmt_num(c, v, spec, code) {
        let (dec, width, commas) = (spec & 255, (spec >> 8 & 255) as usize, spec >> 16 & 1 == 1);
        let s = if code == 1 {
            if !r(v).is_finite() { return c.other("a number here is infinite or undefined, so it cannot be written") }
            if dec > 0 { format!("{:.*}", dec as usize - 1, r(v)) } else { fmt_real(r(v)) }
        } else if dec > 0 && spec >> 17 & 1 == 1 { format!("{:.*}", dec as usize - 1, v as i64 as f64) }
        else if dec > 0 { format!("{}.{}", v as i64, "0".repeat(dec as usize - 1)).trim_end_matches('.').to_string() }
        else { (v as i64).to_string() };
        let zero = s.trim_start_matches('-').chars().all(|c| c == '0' || c == '.');
        // Python keeps the sign of a number that rounds to zero.
        let (sign, body) = match s.strip_prefix('-') { Some(b) => (if zero && spec >> 17 & 1 == 0 { "" } else { "-" }, b), None => ("", s.as_str()) };
        let (whole, frac) = body.split_once('.').map(|(w, f)| (w, format!(".{}", f))).unwrap_or((body, String::new()));
        let whole = if commas { group(whole) } else { whole.to_string() };
        let pad = "0".repeat(width.saturating_sub(sign.len() + whole.len() + frac.len()));
        let out = format!("{}{}{}{}", sign, pad, whole, frac);
        c.text(&out)
    }
    text_eq(c, a, b, _) { (txt(a) == txt(b)) as u64 }
    text_cmp(c, a, b, _) { txt(a).cmp(txt(b)) as i64 as u64 }
    text_len(c, t, _, _) { txt(t).chars().count() as u64 }
    text_at(c, t, i, _) {
        match usize::try_from(i as i64).ok().and_then(|i| txt(t).chars().nth(i)) {
            Some(ch) => { let mut b = [0; 4]; let s = ch.encode_utf8(&mut b); c.text(s) }
            None => c.other(format!("position {} is outside text of length {}", i as i64, txt(t).chars().count())),
        }
    }
    upper(c, t, _, _) { let s = txt(t).to_uppercase(); c.text(&s) }
    lower(c, t, _, _) { let s = txt(t).to_lowercase(); c.text(&s) }
    capitalize(c, t, _, _) { let s = case_word(txt(t)); c.text(&s) }
    title(c, t, _, _) { let s = txt(t).split(' ').map(case_word).collect::<Vec<_>>().join(" "); c.text(&s) }
    trim(c, t, _, _) { c.text(txt(t).trim()) }
    replace(c, t, from, to) {
        if txt(from).is_empty() { return c.other("replace needs something to look for, not empty text") }
        if txt(t).matches(txt(from)).count().saturating_mul(txt(to).len()) > ARENA_LIMIT * 8 { return c.fail(trap::MEMORY) }
        let s = txt(t).replace(txt(from), txt(to));
        c.text(&s)
    }
    text_has(c, t, x, _) { txt(t).contains(txt(x)) as u64 }
    starts_with(c, t, x, _) { txt(t).starts_with(txt(x)) as u64 }
    ends_with(c, t, x, _) { txt(t).ends_with(txt(x)) as u64 }
    find(c, t, x, _) {
        match txt(t).find(txt(x)) { Some(b) => txt(t)[..b].chars().count() as u64, None => -1i64 as u64 }
    }
    join(c, xs, sep, code) {
        let mut s = String::new();
        for (i, x) in lst(xs).iter().enumerate() {
            if i > 0 { s.push_str(txt(sep)) }
            if let Err(e) = show(*x, code, false, &mut s) { return c.other(e) }
        }
        c.text(&s)
    }
    split(c, t, sep, _) {
        let parts: Vec<&str> = if txt(sep).is_empty() {
            txt(t).split("").filter(|s| !s.is_empty()).collect()
        } else { txt(t).split(txt(sep)).collect() };
        let v: Vec<u64> = parts.iter().map(|s| c.text(s)).collect();
        c.list(&v)
    }
    repeat(c, t, n, _) {
        let (s, n) = (txt(t), (n as i64).max(0) as usize);
        match s.len().checked_mul(n) {
            Some(len) if len / 8 < ARENA_LIMIT => c.make_text(len, |out| {
                if !s.is_empty() { out.chunks_mut(s.len()).for_each(|o| o.copy_from_slice(s.as_bytes())) }
            }),
            _ => c.fail(trap::MEMORY),
        }
    }
    text_reverse(c, t, _, _) { let s: String = txt(t).chars().rev().collect(); c.text(&s) }
    text_slice(c, t, a, b) {
        let cs: Vec<char> = txt(t).chars().collect();
        let (a, b) = clamp_range(a as i64, b as i64, cs.len());
        let s: String = cs[a..b].iter().collect();
        c.text(&s)
    }
    words(c, n, _, _) { let s = number_words(n as i64); c.text(&s) }
    ordinal(c, n, _, _) {
        let n = n as i64;
        let u = n.unsigned_abs();
        let end = match (u % 10, u % 100) { (_, 11..=13) => "th", (1, _) => "st", (2, _) => "nd", (3, _) => "rd", _ => "th" };
        c.text(&format!("{}{}", n, end))
    }
    plural(c, n, w, _) { if n == 1 { w } else { let s = plural_of(txt(w)); c.text(&s) } }
    plural_or(c, n, one, many) { if n == 1 { one } else { many } }
    an(c, w, _, _) { let s = format!("{} {}", article(txt(w)), txt(w)); c.text(&s) }

    // ---- mirrored code ----

    /// `flags`: language, and how the value is being written.
    foreign(c, v, code, flags) {
        let mut s = String::new();
        match show_as(v, code, flags, false, &mut s) { Ok(()) => c.text(&s), Err(e) => c.other(e) }
    }
    line_count(c, t, _, _) { txt(t).bytes().filter(|b| *b == b'\n').count() as u64 }
    /// Which spot gets the slip in this block: one of `n`, or -1 for none.
    place_slip(c, placed, n, always) {
        if placed != 0 || n == 0 || (always == 0 && c.unit() < 0.5) { return -1i64 as u64 }
        // A sum goes wrong once, usually early on. Being out by one is commoner than by ten.
        c.slip_skip = [0, 0, 0, 1, 1, 2][c.below(6) as usize];
        c.slip_by = [1, 1, 1, -1, -1, -1, 10, -10][c.below(8) as usize];
        c.below(n)
    }
    /// How far out this spot is, this time. `how`: 0 by one or ten, 1 by one, 2 one or nothing.
    slip(c, site, me, how) {
        if site != me || c.slip_skip < 0 { return 0 }
        c.slip_skip -= 1;
        if c.slip_skip >= 0 { return 0 }
        match how { 0 => c.slip_by as u64, 1 => c.slip_by.signum() as u64, _ => 1 }
    }
    same_head(c, now, id, _) {
        if now != 0 && now != id { return c.other("this code was started by a mirror with another language, or another out, slip or steps") }
        id
    }
    new_name(c, name, used, _) {
        if used != 0 { return c.other("the mirrored code already uses this variable's old name; give names before the first mirror") }
        if !crate::mirror::usable_name(txt(name)) {
            return c.other(format!("\"{}\" cannot be a variable name in Python or JavaScript", txt(name)));
        }
        name
    }
    distinct_name(c, name, other, _) {
        if txt(name) == txt(other) { return c.other(format!("two things in the mirrored code would both be called {}", txt(name))) }
        name
    }
    /// An int that has to become a real without losing digits.
    exact_real(c, v, _, _) {
        if (v as i64).unsigned_abs() > JS_MAX { return c.other("this whole number is too large to become a real exactly") }
        (v as i64 as f64).to_bits()
    }
    js_first(c, t, _, _) {
        if txt(t).contains('%') { return c.other("console.log treats % specially in its first text when more follows; print one joined text instead") }
        t
    }
    js_int(c, v, _, _) {
        if (v as i64).unsigned_abs() > JS_MAX { return c.other("this whole number is too large for JavaScript to hold exactly") }
        v
    }
    // JavaScript has a negative zero that whole numbers here do not. Such pulses are thrown away.
    js_mul(c, a, b, _) {
        let (a, b) = (a as i64, b as i64);
        match a.checked_mul(b) {
            Some(0) if a < 0 || b < 0 => c.fail(trap::REJECT),
            Some(v) if v.unsigned_abs() <= JS_MAX => v as u64,
            _ => c.other("this whole number is too large for JavaScript to hold exactly"),
        }
    }
    js_neg(c, a, _, _) { if a == 0 { c.fail(trap::REJECT) } else { (a as i64).wrapping_neg() as u64 } }
    js_floor_div(c, a, b, _) {
        if a == 0 && (b as i64) < 0 { return c.fail(trap::REJECT) }
        let q = floor_div(c, a, b, 0);
        // Math.floor(a / b) goes through a rounded real.
        if c.trap == 0 && (a as i64 as f64 / b as i64 as f64).floor() as i64 as u64 != q {
            return c.other("these whole numbers are too large for JavaScript to divide exactly");
        }
        q
    }
    js_rem(c, a, b, _) {
        let (a, b) = (a as i64, b as i64);
        if b == 0 { return c.fail(trap::DIV_ZERO) }
        let m = a.wrapping_rem(b);
        if m == 0 && a < 0 { c.fail(trap::REJECT) } else { m as u64 }
    }
    /// `how`: 0 trunc, 1 floor, 2 ceil, 3 round.
    js_to_int(c, x, how, _) {
        let x = r(x);
        let y = match how { 0 => x.trunc(), 1 => x.floor(), 2 => x.ceil(), _ => if x - x.floor() >= 0.5 { x.floor() + 1.0 } else { x.floor() } };
        if y == 0.0 && x.is_sign_negative() { return c.fail(trap::REJECT) }
        if y.abs() > JS_MAX as f64 { return c.other("this number is too large to be a whole number in JavaScript") }
        to_int(c, y)
    }
    py_round(c, x, _, _) { to_int(c, r(x).round_ties_even()) }
    py_round_to(c, x, d, _) {
        match d as i64 {
            0..=15 if r(x).is_finite() => format!("{:.*}", d as usize, r(x)).parse::<f64>().unwrap().to_bits(),
            _ => c.other("mirrored round(x, digits) takes 0 to 15 digits"),
        }
    }
    plain_int(c, t, _, _) {
        match txt(t).trim().parse::<i64>() { Ok(n) => n as u64, Err(_) => c.other(format!("int(\"{}\"): this text is not a whole number", txt(t))) }
    }

    // ---- lists ----

    make_list(c, items, n, _) { c.list(std::slice::from_raw_parts(items as *const u64, n as usize)) }
    list_to_real(c, xs, _, _) { let l: Vec<u64> = lst(xs).iter().map(|x| (*x as i64 as f64).to_bits()).collect(); c.list(&l) }
    list_len(c, xs, _, _) { lst(xs).len() as u64 }
    append(c, xs, v, _) { let mut l = lst(xs).to_vec(); l.push(v); c.list(&l) }
    list_concat(c, a, b, _) { let l = [lst(a), lst(b)].concat(); c.list(&l) }
    list_eq(c, a, b, code) {
        let (a, b) = (lst(a), lst(b));
        (a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same(*x, *y, code))) as u64
    }
    sort(c, xs, code, _) { let mut l = lst(xs).to_vec(); l.sort_by(|a, b| order(*a, *b, code)); c.list(&l) }
    list_reverse(c, xs, _, _) { let mut l = lst(xs).to_vec(); l.reverse(); c.list(&l) }
    unique(c, xs, code, _) {
        let mut l: Vec<u64> = Vec::new();
        for x in lst(xs) { if !l.iter().any(|y| same(*x, *y, code)) { l.push(*x) } }
        c.list(&l)
    }
    list_slice(c, xs, a, b) {
        let l = lst(xs);
        let (a, b) = clamp_range(a as i64, b as i64, l.len());
        c.list(&l[a..b])
    }
    index_of(c, xs, v, code) { lst(xs).iter().position(|x| same(*x, v, code)).map_or(-1i64 as u64, |i| i as u64) }
    list_has(c, xs, v, code) { lst(xs).iter().any(|x| same(*x, v, code)) as u64 }
    count(c, xs, v, code) { lst(xs).iter().filter(|x| same(**x, v, code)).count() as u64 }
    sum_int(c, xs, _, _) {
        match lst(xs).iter().try_fold(0i64, |s, x| s.checked_add(*x as i64)) { Some(v) => v as u64, None => c.fail(trap::OVERFLOW) }
    }
    sum_real(c, xs, _, _) { lst(xs).iter().map(|x| r(*x)).sum::<f64>().to_bits() }
    list_min(c, xs, code, _) {
        match lst(xs).iter().copied().min_by(|a, b| order(*a, *b, code)) { Some(v) => v, None => c.other("min of an empty list") }
    }
    list_max(c, xs, code, _) {
        match lst(xs).iter().copied().max_by(|a, b| order(*a, *b, code)) { Some(v) => v, None => c.other("max of an empty list") }
    }
    range(c, lo, hi, _) {
        let (lo, hi) = (lo as i64, hi as i64);
        if (hi as i128 - lo as i128) >= ARENA_LIMIT as i128 { return c.fail(trap::MEMORY) }
        let v: Vec<u64> = (lo..hi).map(|x| x as u64).collect();
        c.list(&v)
    }
}
