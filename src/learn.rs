//! Practice: the net runs its own code over and over and shifts its weights towards
//! choices that end in accepted, rewarded samples. No outside data is involved.
//!
//! This is policy gradient (REINFORCE) with a batch-average baseline and Adam. The entropy
//! term keeps the net from collapsing onto its single best path: the balance it settles on
//! gives each path a probability in proportion to exp(reward / entropy).

use crate::ast::Learn;
use crate::ir::Module;
use crate::jit::Code;
use crate::run::{stack_limit, Fault, Tally};
use crate::runtime::{trap, Ctx};
use std::time::Instant;

const BATCH: u64 = 256;
/// Pulses looked at for the before and after figures. The net does not learn from the first
/// ones, so "before" really is before; they also show how common each `rarity` key is.
const WINDOW: u64 = 2048;
/// Keeps practice randomness apart from the randomness of the data itself.
const PRACTICE: u64 = 0x5052_4143_5449_4345;

pub struct Report {
    pub pulses: u64,
    pub seconds: f64,
    pub before: Window,
    pub after: Window,
}

#[derive(Default)]
pub struct Window {
    pub pulses: u64,
    pub accepted: u64,
    pub reward: f64,
    pub tags: Tally,
}

impl Window {
    pub fn accept_rate(&self) -> f64 {
        self.accepted as f64 / self.pulses.max(1) as f64
    }
    pub fn mean_reward(&self) -> f64 {
        self.reward / self.pulses.max(1) as f64
    }
}

pub fn learn(m: &Module, code: &Code, opts: &Learn, seed: u64) -> Result<(Vec<f64>, Report), Fault> {
    let start = Instant::now();
    let n = m.weights.len();
    let mut w: Vec<f64> = m.weights.iter().map(|w| w.1).collect();
    let mut grad = vec![0.0; n];
    let mut hits = vec![0u64; m.links.len()];
    let (mut m1, mut m2) = (vec![0.0; n], vec![0.0; n]);
    let mut ctx = Ctx::new(&m.tools);
    ctx.stack_limit = stack_limit();
    ctx.hits = hits.as_mut_ptr();
    let mut report = Report { pulses: opts.pulses, seconds: 0.0, before: Window::default(), after: Window::default() };
    let window = WINDOW.min(opts.pulses / 4);
    let mut steps = 0.0;

    let batches = opts.pulses.div_ceil(BATCH);
    for b in 0..batches {
        let (mut sum_g, mut sum_rg, mut sum_r) = (vec![0.0; n], vec![0.0; n], 0.0);
        let mut keys: Vec<String> = vec![];
        let first = b * BATCH;
        let last = (first + BATCH).min(opts.pulses);
        for p in first..last {
            grad.fill(0.0);
            ctx.reset(seed ^ PRACTICE, p);
            ctx.weights = w.as_ptr();
            ctx.grads = grad.as_mut_ptr();
            unsafe { code.run(&mut ctx) };
            let ok = match ctx.trap {
                0 => true,
                trap::REJECT => false,
                _ => return Err(Fault { line: ctx.line as u32, why: ctx.trap_message(), pulse: p, practice: true }),
            };
            let reward = if ok { ctx.reward } else { opts.reject };
            if !reward.is_finite() {
                return Err(Fault { line: 0, why: "a reward is infinite or undefined".into(), pulse: p, practice: true });
            }
            let look = if p < window {
                Some(&mut report.before)
            } else if p >= opts.pulses - window {
                Some(&mut report.after)
            } else {
                None
            };
            if let Some(look) = look {
                look.pulses += 1;
                look.reward += reward;
                if ok {
                    look.accepted += 1;
                    let tags = unsafe { crate::output::tags(&ctx) };
                    look.tags.add(&tags.map_err(|why| Fault { line: 0, why, pulse: p, practice: true })?);
                }
            }
            if ok {
                keys.append(&mut ctx.freq.pulse_keys);
            }
            let r = reward - opts.entropy * ctx.logp;
            sum_r += r;
            for i in 0..n {
                sum_g[i] += grad[i];
                sum_rg[i] += r * grad[i];
            }
        }
        // Recent accepted samples count most towards how common a key is. The memory has to be
        // short: with stale figures the net keeps fleeing a key that is no longer common,
        // overshoots, and can lose a branch for good.
        const KEEP: f64 = 0.7;
        ctx.freq.counts.values_mut().for_each(|c| *c *= KEEP);
        ctx.freq.total *= KEEP;
        for k in keys {
            *ctx.freq.counts.entry(k).or_insert(0.0) += 1.0;
            ctx.freq.total += 1.0;
        }

        if first < window {
            continue;
        }
        steps += 1.0;
        let size = (last - first) as f64;
        let baseline = sum_r / size;
        let mut g: Vec<f64> = (0..n).map(|i| (sum_rg[i] - baseline * sum_g[i]) / size).collect();
        // One wild batch must not throw the net far off course.
        const LONGEST: f64 = 0.3;
        let length = g.iter().map(|x| x * x).sum::<f64>().sqrt();
        if length > LONGEST {
            g.iter_mut().for_each(|x| *x *= LONGEST / length);
        }
        let rate = opts.rate * (1.0 - 0.9 * b as f64 / batches as f64);
        let (k1, k2) = (1.0 - 0.9f64.powf(steps), 1.0 - 0.999f64.powf(steps));
        for i in 0..n {
            m1[i] = 0.9 * m1[i] + 0.1 * g[i];
            m2[i] = 0.999 * m2[i] + 0.001 * g[i] * g[i];
            w[i] += rate * (m1[i] / k1) / ((m2[i] / k2).sqrt() + 1e-8);
        }
    }
    report.seconds = start.elapsed().as_secs_f64();
    Ok((w, report))
}
