//! Which finished samples go into the data: exact shares, no near-copies, and a test part
//! that shares no question with the training part.

use crate::ir::Module;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

fn hash<T: Hash + ?Sized>(x: &T) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    x.hash(&mut h);
    h.finish()
}

fn wide(body: &str) -> u128 {
    let first = hash(body);
    (first as u128) << 64 | hash(&(first, body)) as u128
}

/// Same steps on every machine and in every version, because it decides what is in a test set.
pub fn steady(s: &str, seed: u64) -> u64 {
    let mut h = 0xcbf29ce484222325 ^ seed.wrapping_mul(0x9E3779B97F4A7C15);
    for b in s.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    h ^= h >> 32;
    h = h.wrapping_mul(0xd6e8feb86659fd93);
    h ^ h >> 32
}

/// What the filters need to know about a sample. Worked out on the generating threads.
pub struct Traits {
    body: u128,
    /// The question with every number blanked.
    wording: u64,
    /// Overlapping three-word pieces, rarest first.
    pieces: Vec<u64>,
    /// Which part a sample with this question belongs to, from 0 to 1.
    place: f64,
    kind: Option<String>,
}

/// How often each piece turned up in a first look at the program's output.
pub type Common = HashMap<u32, u32>;

pub fn count_pieces(said: &str, common: &mut Common) {
    for p in pieces(said, &HashMap::new()) {
        *common.entry(p as u32).or_insert(0) += 1;
    }
}

/// Hashes with their frequency on top, so that sorting puts what a sample shares with few
/// others first.
fn pieces(s: &str, common: &Common) -> Vec<u64> {
    let mut words: Vec<&str> = vec![];
    let mut start = None;
    for (i, c) in s.char_indices() {
        if c.is_alphanumeric() || c == '_' {
            start.get_or_insert(i);
            continue;
        }
        if let Some(b) = start.take() {
            words.push(&s[b..i]);
        }
        if !c.is_whitespace() {
            words.push(&s[i..i + c.len_utf8()]);
        }
    }
    if let Some(b) = start {
        words.push(&s[b..]);
    }
    let ranked = |w: &[&str]| {
        let h = hash(w) as u32;
        (common.get(&h).copied().unwrap_or(0) as u64) << 32 | h as u64
    };
    let mut out: Vec<u64> = if words.len() < 3 { vec![ranked(&words)] } else { words.windows(3).map(ranked).collect() };
    out.sort_unstable();
    out.dedup();
    out
}

/// Pieces in common, as a share of all pieces of either.
fn overlap(a: &[u64], b: &[u64]) -> f64 {
    let (mut i, mut j, mut both) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            _ => {
                both += 1;
                i += 1;
                j += 1;
            }
        }
    }
    both as f64 / (a.len() + b.len() - both).max(1) as f64
}

/// What the user asked for on the command line.
#[derive(Clone, Default)]
pub struct Rules {
    pub duplicates: bool,
    /// Drop a sample whose question overlaps an earlier one by this much or more.
    pub similar: Option<f64>,
    /// Share of the samples that goes into the test part.
    pub test: f64,
    /// Keep every value of this tag wholly in one part.
    pub test_by: Option<String>,
}

pub fn traits(m: &Module, r: &Rules, seed: u64, body: &str, asked: &str, said: &str, common: &Common, tags: &[(String, String)]) -> Traits {
    let mut blank = String::with_capacity(asked.len());
    for c in asked.chars() {
        if !c.is_ascii_digit() {
            blank.push(c);
        } else if !blank.ends_with('0') {
            blank.push('0');
        }
    }
    let value = |name: &str| tags.iter().find(|t| t.0 == name).map(|t| t.1.clone());
    let place = match &r.test_by {
        _ if r.test == 0.0 => 1.0,
        Some(tag) => steady(&value(tag).unwrap_or_default(), seed) as f64 / u64::MAX as f64,
        None => steady(asked, seed) as f64 / u64::MAX as f64,
    };
    let pieces = if r.similar.is_some() { pieces(said, common) } else { vec![] };
    Traits {
        body: wide(body),
        wording: hash(&blank),
        pieces,
        place,
        kind: m.mix.as_ref().and_then(|x| value(&x.tag)),
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Part {
    Train,
    Test,
}

pub enum Verdict {
    Keep(Part),
    Duplicate,
    TooSimilar,
    /// Its kind, or its part, already has enough.
    Surplus,
    /// Its tag has a value the mix does not list.
    Outside(String),
}

struct Quota {
    part: Part,
    kind: Option<String>,
    share: f64,
    want: u64,
    have: u64,
}

pub struct Filter {
    rules: Rules,
    quotas: Vec<Quota>,
    seen: HashSet<u128>,
    pub wordings: HashMap<u64, u64>,
    // Everything kept so far, for finding near-copies.
    kept: Vec<Vec<u64>>,
    /// By piece: the samples that have it near their front, grouped by where and by length.
    index: HashMap<u64, Vec<((u32, u32), Vec<u32>)>>,
    /// The last look that compared each kept sample.
    checked: Vec<u64>,
    looks: u64,
}

/// Whole numbers in the given shares that add up to `n`.
pub fn portions(n: u64, shares: &[f64]) -> Vec<u64> {
    let total: f64 = shares.iter().sum();
    let exact: Vec<f64> = shares.iter().map(|s| n as f64 * s / total).collect();
    let mut out: Vec<u64> = exact.iter().map(|x| x.floor() as u64).collect();
    let mut order: Vec<usize> = (0..shares.len()).collect();
    order.sort_by(|a, b| (exact[*b] - exact[*b].floor()).total_cmp(&(exact[*a] - exact[*a].floor())).then(a.cmp(b)));
    let left = n - out.iter().sum::<u64>().min(n);
    for i in order.into_iter().cycle().take(left as usize) {
        out[i] += 1;
    }
    out
}

impl Filter {
    pub fn new(m: &Module, rules: &Rules, count: u64) -> Filter {
        let mut quotas = vec![];
        let parts = portions(count, &[1.0 - rules.test, rules.test]);
        for (part, n) in [(Part::Train, parts[0]), (Part::Test, parts[1])] {
            if part == Part::Test && rules.test == 0.0 {
                continue;
            }
            match &m.mix {
                None => quotas.push(Quota { part, kind: None, share: 1.0, want: n, have: 0 }),
                Some(x) => {
                    let shares: Vec<f64> = x.parts.iter().map(|p| p.1).collect();
                    let total: f64 = shares.iter().sum();
                    for ((kind, share), want) in x.parts.iter().zip(portions(n, &shares)) {
                        quotas.push(Quota { part, kind: Some(kind.clone()), share: share / total, want, have: 0 });
                    }
                }
            }
        }
        Filter {
            rules: rules.clone(),
            quotas,
            seen: HashSet::new(),
            wordings: HashMap::new(),
            kept: vec![],
            index: HashMap::new(),
            checked: vec![],
            looks: 0,
        }
    }

    pub fn judge(&mut self, t: Traits) -> Verdict {
        let part = if t.place < self.rules.test { Part::Test } else { Part::Train };
        let Some(q) = self.quotas.iter().position(|q| q.part == part && q.kind == t.kind) else {
            return Verdict::Outside(t.kind.unwrap_or_default());
        };
        // Keep the mix even along the way too, so that any stretch of the file looks like the whole.
        let so_far: u64 = self.quotas.iter().filter(|x| x.part == part).map(|x| x.have).sum();
        let quota = &self.quotas[q];
        if quota.have >= quota.want || quota.have as f64 > quota.share * so_far as f64 * 1.02 + 3.0 {
            return Verdict::Surplus;
        }
        if !self.rules.duplicates && self.seen.contains(&t.body) {
            return Verdict::Duplicate;
        }
        if let Some(limit) = self.rules.similar {
            if self.near_copy(&t, limit) {
                return Verdict::TooSimilar;
            }
            self.remember(t.pieces, limit);
        }
        self.seen.insert(t.body);
        *self.wordings.entry(t.wording).or_insert(0) += 1;
        self.quotas[q].have += 1;
        Verdict::Keep(part)
    }

    /// Two samples that overlap by `limit` must share one of their first few pieces, whatever
    /// the order, so only samples that do need a proper look. Nothing is missed.
    fn front(len: usize, limit: f64) -> usize {
        len - (limit * len as f64 - 1e-9).ceil() as usize + 1
    }

    fn near_copy(&mut self, t: &Traits, limit: f64) -> bool {
        // Counts looks, not kept samples: a dropped one must not leave its ticks to the next.
        self.looks += 1;
        let me = self.looks;
        let len = t.pieces.len();
        for (i, p) in t.pieces[..Self::front(len, limit).min(len)].iter().enumerate() {
            for ((at, other), ids) in self.index.get(p).into_iter().flatten() {
                // If this is the first piece they share, this is the most they can have in common.
                let most = 1 + (len - i - 1).min((other - at - 1) as usize);
                let all = len + *other as usize;
                if (most as f64 / (all - most) as f64) < limit {
                    continue;
                }
                for &k in ids {
                    if std::mem::replace(&mut self.checked[k as usize], me) != me && overlap(&t.pieces, &self.kept[k as usize]) >= limit {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn remember(&mut self, pieces: Vec<u64>, limit: f64) {
        let me = self.kept.len() as u32;
        let len = pieces.len();
        for (i, p) in pieces[..Self::front(len, limit).min(len)].iter().enumerate() {
            let key = (i as u32, len as u32);
            let groups = self.index.entry(*p).or_default();
            match groups.iter_mut().find(|g| g.0 == key) {
                Some(g) => g.1.push(me),
                None => groups.push((key, vec![me])),
            }
        }
        self.kept.push(pieces);
        self.checked.push(0);
    }

    /// The kind furthest from its share, when there is a mix.
    pub fn scarcest(&self) -> Option<String> {
        let behind = |q: &&Quota| q.have < q.want;
        let least = self.quotas.iter().filter(behind).min_by(|a, b| (a.have * b.want).cmp(&(b.have * a.want)))?;
        least.kind.as_ref().map(|k| k.trim_matches('"').to_string())
    }

    /// What is still missing, for when the program has nothing more to give.
    pub fn missing(&self) -> Vec<String> {
        self.quotas
            .iter()
            .filter(|q| q.have < q.want && (q.kind.is_some() || self.rules.test > 0.0))
            .map(|q| {
                let part = match (self.rules.test > 0.0, q.part) {
                    (false, _) => "",
                    (_, Part::Train) => " for training",
                    (_, Part::Test) => " for testing",
                };
                let kind = q.kind.as_ref().map(|k| format!("{} ", k.trim_matches('"'))).unwrap_or_default();
                format!("{}{} of {}{}", kind, q.have, q.want, part)
            })
            .collect()
    }
}
