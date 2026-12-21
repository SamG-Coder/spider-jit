//! From a checked module to data: compile, practise, compile again, then run on every core.

use crate::ir::Module;
use crate::jit::{compile, Code};
use crate::learn::{learn, Report};
use crate::output::{self, Format};
use crate::runtime::{trap, Ctx};
use std::cell::Cell;
use std::collections::{BTreeMap, HashSet};
use std::hash::{Hash, Hasher};
use std::time::Instant;

pub const STACK: usize = 64 << 20;
/// Give up when this many pulses in a row bring nothing new.
const DRY_SPELL: u64 = 200_000;

thread_local!(static LIMIT: Cell<u64> = const { Cell::new(0) });

/// Lowest stack address generated code may use on this thread.
pub fn stack_limit() -> u64 {
    let l = LIMIT.get();
    assert!(l != 0, "generated code must run inside `on_big_stack`");
    l
}

fn note_stack() {
    let here = 0u8;
    // A megabyte stays free for the runtime functions generated code calls.
    LIMIT.set(&here as *const u8 as u64 - STACK as u64 + (1 << 20));
}

/// Runs `f` on a thread with room for deep recursion, which generated code relies on.
pub fn on_big_stack<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    std::thread::scope(|s| {
        let t = std::thread::Builder::new().stack_size(STACK).spawn_scoped(s, || {
            note_stack();
            f()
        });
        match t.expect("could not start a thread").join() {
            Ok(v) => v,
            Err(p) => std::panic::resume_unwind(p),
        }
    })
}

/// The program itself went wrong while running.
#[derive(Clone, Debug)]
pub struct Fault {
    /// 0 when no single line is to blame.
    pub line: u32,
    pub why: String,
    pub pulse: u64,
    pub practice: bool,
}

/// How often each value of each tag came up.
#[derive(Default, Clone, Debug)]
pub struct Tally {
    pub tags: BTreeMap<String, BTreeMap<String, u64>>,
}

/// Tags with more kinds of value than this are not counted one by one.
pub const MAX_KINDS: usize = 40;

impl Tally {
    pub fn add(&mut self, tags: &[(String, String)]) {
        for (name, value) in tags {
            let kinds = self.tags.entry(name.clone()).or_default();
            if kinds.len() <= MAX_KINDS || kinds.contains_key(value) {
                *kinds.entry(value.clone()).or_insert(0) += 1;
            }
        }
    }
}

/// A net ready to make data.
pub struct Engine {
    pub module: Module,
    pub seed: u64,
    pub weights: Vec<f64>,
    pub code: Code,
    pub learned: Option<Report>,
    pub compile_seconds: f64,
}

pub enum Trouble {
    Compile(String),
    Fault(Fault),
}

impl Engine {
    pub fn new(module: Module, seed: u64) -> Result<Engine, Trouble> {
        let mut compile_seconds = 0.0;
        let mut timed = |weights: Option<&[f64]>| {
            let t = Instant::now();
            let c = compile(&module, weights).map_err(Trouble::Compile);
            compile_seconds += t.elapsed().as_secs_f64();
            c
        };
        let mut weights: Vec<f64> = module.weights.iter().map(|w| w.1).collect();
        let mut learned = None;
        if let Some(opts) = module.learn.as_ref().filter(|l| l.pulses > 0) {
            let practice = timed(None)?;
            let (w, report) = learn(&module, &practice, opts, seed).map_err(Trouble::Fault)?;
            weights = w;
            learned = Some(report);
        }
        let code = timed(Some(&weights))?;
        Ok(Engine { module, seed, weights, code, learned, compile_seconds })
    }

    fn ctx(&self, hits: &mut Vec<u64>) -> Ctx {
        hits.resize(self.module.links.len(), 0);
        let mut ctx = Ctx::new(&self.module.tools);
        ctx.stack_limit = stack_limit();
        ctx.hits = hits.as_mut_ptr();
        ctx
    }

    fn pulse(&self, ctx: &mut Ctx, p: u64, format: Format, tools: &str) -> Outcome {
        ctx.reset(self.seed, p);
        unsafe {
            self.code.run(ctx);
            let fault = |line, why| Outcome::Fault(Fault { line, why, pulse: p, practice: false });
            match ctx.trap {
                0 => match (output::body(ctx, &self.module, format, tools), output::tags(ctx)) {
                    (Ok(body), Ok(tags)) => Outcome::Sample(body, tags),
                    (Err(e), _) | (_, Err(e)) => fault(0, e),
                },
                trap::REJECT => Outcome::Rejected(ctx.line as u32),
                _ => fault(ctx.line as u32, ctx.trap_message()),
            }
        }
    }

    /// Makes samples until `want` are accepted, passing each record to `sink` in pulse order.
    /// The same program and seed give the same records whatever the number of threads.
    pub fn generate(&self, o: &Options, sink: &mut dyn FnMut(&str) -> std::io::Result<()>) -> std::io::Result<Summary> {
        let start = Instant::now();
        let tools = output::tools_json(&self.module.tools);
        let mut sum = Summary::default();
        let mut seen = HashSet::new();
        let mut next = 0u64;
        let mut dry = 0;
        'all: while sum.samples < o.count {
            let rate = (sum.samples + 1) as f64 / (sum.pulses + 1) as f64;
            let guess = ((o.count - sum.samples) as f64 / rate * 1.05) as u64 + 16;
            let round = guess.clamp(64, o.threads as u64 * 8192);
            let share = round.div_ceil(o.threads as u64);
            let work = |from: u64| {
                note_stack();
                let mut hits = vec![];
                let mut ctx = self.ctx(&mut hits);
                (from..from + share).map(|p| self.pulse(&mut ctx, p, o.format, &tools)).collect::<Vec<_>>()
            };
            let parts: Vec<Vec<Outcome>> = std::thread::scope(|s| {
                let work = &work;
                let ts: Vec<_> = (0..o.threads as u64)
                    .map(|t| {
                        let b = std::thread::Builder::new().stack_size(STACK);
                        b.spawn_scoped(s, move || work(next + t * share)).expect("could not start a thread")
                    })
                    .collect();
                ts.into_iter().map(|t| t.join().expect("a worker crashed")).collect()
            });
            next += share * o.threads as u64;
            for out in parts.into_iter().flatten() {
                let pulse = sum.pulses;
                sum.pulses += 1;
                dry += 1;
                match out {
                    Outcome::Fault(f) => {
                        sum.stopped = Stopped::Fault(f);
                        break 'all;
                    }
                    Outcome::Rejected(line) => {
                        sum.rejected += 1;
                        *sum.rejected_at.entry(line).or_insert(0) += 1;
                    }
                    Outcome::Sample(body, tags) => {
                        if !o.duplicates && !seen.insert(fingerprint(&body)) {
                            sum.duplicates += 1;
                        } else {
                            let mut line = String::with_capacity(body.len() + 64);
                            line.push('{');
                            if !o.bare {
                                line += &format!("\"id\": \"{}-{}\", ", self.seed, pulse);
                            }
                            line += &body;
                            if !o.bare && !tags.is_empty() {
                                let t: Vec<String> =
                                    tags.iter().map(|(n, v)| format!("{}: {}", output::json_str(n), v)).collect();
                                line += &format!(", \"meta\": {{{}}}", t.join(", "));
                            }
                            line.push('}');
                            sink(&line)?;
                            sum.tags.add(&tags);
                            sum.samples += 1;
                            dry = 0;
                            if sum.samples == o.count {
                                break 'all;
                            }
                        }
                    }
                }
                if dry >= DRY_SPELL {
                    sum.stopped = Stopped::Dry;
                    break 'all;
                }
            }
        }
        sum.seconds = start.elapsed().as_secs_f64();
        Ok(sum)
    }

    /// How often each link is taken over `pulses` pulses, and how many were accepted.
    pub fn traffic(&self, pulses: u64) -> Result<(Vec<u64>, u64), Fault> {
        let mut hits = vec![];
        let mut ctx = self.ctx(&mut hits);
        let mut ok = 0;
        for p in 0..pulses {
            ctx.reset(self.seed, p);
            unsafe { self.code.run(&mut ctx) };
            match ctx.trap {
                0 => ok += 1,
                trap::REJECT => {}
                _ => return Err(Fault { line: ctx.line as u32, why: ctx.trap_message(), pulse: p, practice: false }),
            }
        }
        drop(ctx);
        Ok((hits, ok))
    }
}

fn fingerprint(body: &str) -> u128 {
    let mut a = std::collections::hash_map::DefaultHasher::new();
    body.hash(&mut a);
    let first = a.finish();
    first.hash(&mut a);
    (first as u128) << 64 | a.finish() as u128
}

enum Outcome {
    Sample(String, Vec<(String, String)>),
    Rejected(u32),
    Fault(Fault),
}

pub struct Options {
    pub count: u64,
    pub threads: usize,
    pub format: Format,
    pub duplicates: bool,
    /// Leave out `id` and `meta`.
    pub bare: bool,
}

#[derive(Default, Debug)]
pub enum Stopped {
    #[default]
    Done,
    /// Nothing new for `DRY_SPELL` pulses.
    Dry,
    Fault(Fault),
}

#[derive(Default)]
pub struct Summary {
    pub samples: u64,
    pub pulses: u64,
    pub rejected: u64,
    pub duplicates: u64,
    pub rejected_at: BTreeMap<u32, u64>,
    pub tags: Tally,
    pub stopped: Stopped,
    pub seconds: f64,
}
