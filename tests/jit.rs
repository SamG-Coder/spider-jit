//! Checks the generated machine code against answers worked out another way:
//! random expressions with known values, and gradients against small nudges of each weight.

use spider::clean::Rules;
use spider::ir::Module;
use spider::jit::compile;
use spider::output::Format;
use spider::run::{on_big_stack, stack_limit, Engine, Options, Stopped};
use spider::runtime::{fmt_real, Ctx};

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        spider::runtime::mix(self.0) % n
    }
}

const INTS: [(&str, i64); 5] = [("a", 7), ("b", -3), ("c", 1000003), ("d", 0), ("e", 2)];
const REALS: [(&str, f64); 4] = [("p", 0.5), ("q", -2.25), ("r", 1e6), ("s", 3.0)];

/// Source text and its value; `None` when evaluating it must fail.
fn int_expr(r: &mut Rng, depth: u32, vars: bool) -> (String, Option<i64>) {
    if depth == 0 || r.below(8) == 0 {
        let (n, v) = INTS[r.below(5) as usize];
        return if vars && r.below(3) > 0 {
            (n.into(), Some(v))
        } else {
            let k = r.below(41) as i64 - 20;
            (format!("({})", k), Some(k))
        };
    }
    let (x, xv) = int_expr(r, depth - 1, vars);
    let (y, yv) = int_expr(r, depth - 1, vars);
    let both = xv.zip(yv);
    match r.below(9) {
        0 | 1 => (format!("({} + {})", x, y), both.and_then(|(x, y)| x.checked_add(y))),
        2 | 3 => (format!("({} - {})", x, y), both.and_then(|(x, y)| x.checked_sub(y))),
        4 => (format!("({} * {})", x, y), both.and_then(|(x, y)| x.checked_mul(y))),
        5 => (
            format!("({} // {})", x, y),
            both.and_then(|(x, y)| x.checked_div_euclid(y).map(|_| (x as f64 / y as f64, x, y))).map(|(_, x, y)| {
                let q = x / y;
                if x % y != 0 && (x < 0) != (y < 0) { q - 1 } else { q }
            }),
        ),
        6 => (
            format!("({} % {})", x, y),
            both.filter(|(_, y)| *y != 0).map(|(x, y)| ((x as i128 % y as i128 + y as i128) % y as i128) as i64),
        ),
        7 => (format!("min({}, max({}, 1))", x, y), both.map(|(x, y)| x.min(y.max(1)))),
        _ => {
            let (c, cv) = bool_expr(r, depth - 1, vars);
            // Only the chosen side runs, so only its failure counts.
            let v = cv.and_then(|c| if c { xv } else { yv });
            (format!("(if {} then {} else {})", c, x, y), v)
        }
    }
}

fn bool_expr(r: &mut Rng, depth: u32, vars: bool) -> (String, Option<bool>) {
    let depth = depth.max(1);
    match r.below(5) {
        0 => {
            let ((x, xv), (y, yv)) = (bool_expr(r, depth - 1, vars), bool_expr(r, depth - 1, vars));
            (format!("({} and {})", x, y), xv.and_then(|x| if x { yv } else { Some(false) }))
        }
        1 => {
            let ((x, xv), (y, yv)) = (bool_expr(r, depth - 1, vars), bool_expr(r, depth - 1, vars));
            (format!("({} or not {})", x, y), xv.and_then(|x| if x { Some(true) } else { yv.map(|y| !y) }))
        }
        2 => {
            let ((x, xv), (y, yv)) = (real_expr(r, depth - 1, vars), real_expr(r, depth - 1, vars));
            let both = xv.zip(yv);
            match r.below(4) {
                0 => (format!("({} < {})", x, y), both.map(|(x, y)| x < y)),
                1 => (format!("({} >= {})", x, y), both.map(|(x, y)| x >= y)),
                2 => (format!("({} == {})", x, y), both.map(|(x, y)| x == y)),
                _ => (format!("({} != {})", x, y), both.map(|(x, y)| x != y)),
            }
        }
        _ => {
            let ((x, xv), (y, yv)) = (int_expr(r, depth - 1, vars), int_expr(r, depth - 1, vars));
            let both = xv.zip(yv);
            match r.below(6) {
                0 => (format!("({} < {})", x, y), both.map(|(x, y)| x < y)),
                1 => (format!("({} <= {})", x, y), both.map(|(x, y)| x <= y)),
                2 => (format!("({} > {})", x, y), both.map(|(x, y)| x > y)),
                3 => (format!("({} >= {})", x, y), both.map(|(x, y)| x >= y)),
                4 => (format!("({} == {})", x, y), both.map(|(x, y)| x == y)),
                _ => (format!("({} != {})", x, y), both.map(|(x, y)| x != y)),
            }
        }
    }
}

fn real_expr(r: &mut Rng, depth: u32, vars: bool) -> (String, Option<f64>) {
    if depth == 0 || r.below(8) == 0 {
        let (n, v) = REALS[r.below(4) as usize];
        return if vars && r.below(3) > 0 {
            (n.into(), Some(v))
        } else {
            let k = (r.below(81) as f64 - 40.0) / 8.0;
            (format!("({:?})", k), Some(k))
        };
    }
    if r.below(6) == 0 {
        let (x, v) = int_expr(r, depth - 1, vars);
        return (format!("real({})", x), v.map(|v| v as f64));
    }
    let ((x, xv), (y, yv)) = (real_expr(r, depth - 1, vars), real_expr(r, depth - 1, vars));
    let both = xv.zip(yv);
    match r.below(9) {
        0 => (format!("({} + {})", x, y), both.map(|(x, y)| x + y)),
        1 => (format!("({} - {})", x, y), both.map(|(x, y)| x - y)),
        2 => (format!("({} * {})", x, y), both.map(|(x, y)| x * y)),
        3 => (format!("({} / {})", x, y), both.filter(|(_, y)| *y != 0.0).map(|(x, y)| x / y)),
        4 => (format!("max({}, -{})", x, y), both.map(|(x, y)| if x > -y { x } else { -y })),
        5 => (format!("tanh({})", x), xv.map(|x| x.tanh())),
        6 => (format!("(relu({}) + abs({}))", x, y), both.map(|(x, y)| (if x > 0.0 { x } else { 0.0 }) + y.abs())),
        7 => (format!("sigmoid({})", x), xv.map(|x| 1.0 / (1.0 + (-x).exp()))),
        _ => {
            let (c, cv) = bool_expr(r, depth - 1, vars);
            (format!("(if {} then {} else {})", c, x, y), cv.and_then(|c| if c { xv } else { yv }))
        }
    }
}

/// Runs one expression through the whole pipeline. `None` if it failed while running.
fn run(expr: &str) -> Option<String> {
    // rand(k, k) hides the values from the constant folder.
    let ints: String = INTS.iter().map(|(n, v)| format!("let {} = rand({}, {})\n", n, v, v)).collect();
    let reals: String = REALS.iter().map(|(n, v)| format!("let {} = uniform({:?}, {:?})\n", n, v, v)).collect();
    let src = format!("node start {{\n{}{}let out = {}\nassistant \"{{out}}\" }}", ints, reals, expr);
    let m = spider::compile_source(&src).unwrap_or_else(|d| panic!("{}\n{}", src, d[0].render("t", &src)));
    let e = Engine::new(m, 1).unwrap_or_else(|_| panic!("did not build: {}", src));
    let mut got = None;
    let o = Options { label: String::new(), count: 1, threads: 1, format: Format::Chat, rules: Rules { duplicates: true, ..Rules::default() }, bare: true };
    let s = e
        .generate(&o, &mut |l, _| {
            let at = l.find("\"content\": \"").unwrap() + 12;
            got = Some(l[at..l.rfind("\"}").unwrap()].to_string());
            Ok(())
        })
        .unwrap();
    assert!(got.is_some() || matches!(s.stopped, Stopped::Fault(_)));
    got
}

#[test]
fn random_expressions_match() {
    on_big_stack(|| {
        let mut r = Rng(2024);
        let (mut fine, mut failing) = (0, 0);
        for i in 0..4000 {
            // Without variables everything is worked out by the constant folder instead.
            let vars = i % 4 != 0;
            let depth = 1 + (i % 5) as u32;
            let (src, want) = match i % 3 {
                0 => {
                    let (s, v) = int_expr(&mut r, depth, vars);
                    (s, v.map(|v| v.to_string()))
                }
                1 => {
                    let (s, v) = real_expr(&mut r, depth, vars);
                    (s, v.filter(|v| v.is_finite()).map(fmt_real))
                }
                _ => {
                    let (s, v) = bool_expr(&mut r, depth, vars);
                    (s, v.map(|v| v.to_string()))
                }
            };
            let got = run(&src);
            assert_eq!(got, want, "expression {}: {}", i, src);
            if want.is_some() { fine += 1 } else { failing += 1 }
        }
        assert!(fine > 2000 && failing > 100, "{} fine, {} failing", fine, failing);
    });
}

/// Log probability of the path pulse `p` takes, the links it took, and the gradient.
fn practice(m: &Module, code: &spider::jit::Code, w: &[f64], p: u64) -> (f64, Vec<u64>, Vec<f64>) {
    let mut hits = vec![0; m.links.len()];
    let mut grads = vec![0.0; w.len()];
    let mut ctx = Ctx::new(&m.tools);
    ctx.stack_limit = stack_limit();
    ctx.reset(5, p);
    ctx.hits = hits.as_mut_ptr();
    ctx.weights = w.as_ptr();
    ctx.grads = grads.as_mut_ptr();
    unsafe { code.run(&mut ctx) };
    assert!(ctx.trap <= 1, "{}", ctx.trap_message());
    (ctx.logp, hits, grads)
}

const TANGLE: &str = "
    layer h[5] = tanh(~(x, y / 3, k, x > 0))
    layer g[3] = sigmoid(~(h, x))
    neuron odd = relu(~(g)) * ~0.7 + abs(~(x)) / (2 + exp(~0.1 * y))
    neuron pow = (1.5 + sigmoid(~(x))) ** (~0.8) - min(~0.3 * x, max(~(y), ~-0.2))
    neuron wave = sin(~(x)) * cos(~(h)) + sqrt(1 + (~0.4 * x) ** 2) - log(2 + tanh(~(y)))
    neuron pick1 = if x > y then ~(g) else -~(h)
    node start { let x = uniform(-1, 1) let y = uniform(-2, 2) let k = 0  -> a : ~(h), b : odd, c when x > 0.3 : ~40% }
    node a { k += 1  -> a when k < 4 : ~(g, k), b : pow, c : wave, end : ~0.2 }
    node b { k += 1  y = y / 2  -> a when k < 6 : pick1 * 0.5, c : odd - wave, end : 0.1 }
    node c { assistant \"{k}\"  require y < 1.9  -> end : ~(x), last : pow / 3 }
    node last { assistant \"z\" }";

#[test]
fn gradients_match_small_nudges() {
    on_big_stack(|| {
        let m = spider::compile_source(TANGLE).unwrap_or_else(|d| panic!("{}", d[0].render("t", TANGLE)));
        let code = compile(&m, None).unwrap();
        let mut r = Rng(77);
        let w: Vec<f64> = m.weights.iter().map(|w| w.1 + (r.below(1000) as f64 / 1000.0 - 0.5) * 0.6).collect();
        assert!(w.len() > 60);
        let (mut checked, mut nonzero) = (0, 0);
        for p in 0..60 {
            let (_, path, grads) = practice(&m, &code, &w, p);
            for i in 0..w.len() {
                let eps = 1e-6;
                let nudge = |d: f64| {
                    let mut v = w.clone();
                    v[i] += d;
                    practice(&m, &code, &v, p)
                };
                let (up, down) = (nudge(eps), nudge(-eps));
                if up.1 != path || down.1 != path {
                    continue; // the nudge changed which links were taken
                }
                let slope = (up.0 - down.0) / (2.0 * eps);
                assert!(
                    (slope - grads[i]).abs() < 1e-5 * (1.0 + slope.abs()),
                    "pulse {} weight {} ({}): generated {} but measured {}", p, i, m.weights[i].0, grads[i], slope
                );
                checked += 1;
                nonzero += (slope.abs() > 1e-4) as u32;
            }
        }
        assert!(checked > 3000 && nonzero > 1000, "{} checked, {} nonzero", checked, nonzero);
    });
}

#[test]
fn baked_code_takes_the_same_paths() {
    on_big_stack(|| {
        let m = spider::compile_source(TANGLE).unwrap();
        let mut r = Rng(3);
        let w: Vec<f64> = m.weights.iter().map(|w| w.1 + r.below(100) as f64 / 100.0).collect();
        let (slow, fast) = (compile(&m, None).unwrap(), compile(&m, Some(&w)).unwrap());
        assert!(fast.size() < slow.size());
        for p in 0..5000 {
            let (a, b) = (practice(&m, &slow, &w, p), practice(&m, &fast, &[], p));
            assert_eq!(a.1, b.1, "pulse {}", p);
        }
    });
}

fn engine(src: &str) -> Engine {
    let m = spider::compile_source(src).unwrap_or_else(|d| panic!("{}", d[0].render("t", src)));
    Engine::new(m, 11).unwrap_or_else(|_| panic!("did not build"))
}

#[test]
fn learning_avoids_dead_ends() {
    on_big_stack(|| {
        // Which way works depends on x, so the net has to use its input.
        let e = engine(
            "learn 60000
             layer h[6] = tanh(~(x))
             node start { let x = uniform(-1, 1)  -> left : ~(h), right : ~(h) }
             node left { require x < 0  assistant \"l{x}\" }
             node right { require x >= 0  assistant \"r{x}\" }",
        );
        let l = e.learned.as_ref().unwrap();
        assert!(l.before.accept_rate() < 0.85, "{}", l.before.accept_rate());
        assert!(l.after.accept_rate() > 0.95, "{}", l.after.accept_rate());
    });
}

#[test]
fn learning_reaches_target_shares() {
    on_big_stack(|| {
        let e = engine(
            "learn 80000
             node start { -> a : ~90%, b : ~5%, c : ~5% }
             node a { let k = \"a\" -> out }
             node b { let k = \"b\" require chance(0.7) -> out }
             node c { let k = \"c\" -> out }
             node out { assistant k tag k = k reward 3 * rarity(k, if k == \"a\" then 0.2 else 0.4) }",
        );
        let o = Options { label: String::new(), count: 20000, threads: 4, format: Format::Chat, rules: Rules { duplicates: true, ..Rules::default() }, bare: true };
        let s = e.generate(&o, &mut |_, _| Ok(())).unwrap();
        let share = |k: &str| s.tags.tags["k"][&format!("\"{}\"", k)] as f64 / 20000.0;
        assert!((share("a") - 0.2).abs() < 0.06, "a {}", share("a"));
        assert!((share("b") - 0.4).abs() < 0.08, "b {}", share("b"));
        assert!((share("c") - 0.4).abs() < 0.08, "c {}", share("c"));
    });
}

#[test]
fn learning_never_starves_a_branch() {
    // Stale rarity figures once squeezed one kind of story down to nothing.
    let src = std::fs::read_to_string("examples/shop_math.spdr").unwrap();
    std::thread::scope(|s| {
        for seed in 0..6 {
            let src = &src;
            s.spawn(move || {
                on_big_stack(|| {
                    let e = Engine::new(spider::compile_source(src).unwrap(), seed).unwrap_or_else(|_| panic!());
                    let o = Options { label: String::new(), count: 8000, threads: 1, format: Format::Chat, rules: Rules { duplicates: true, ..Rules::default() }, bare: true };
                    let s = e.generate(&o, &mut |_, _| Ok(())).unwrap();
                    let kinds = &s.tags.tags["kind"];
                    assert_eq!(kinds.len(), 4, "seed {}: {:?}", seed, kinds);
                    assert!(kinds.values().all(|n| *n > 8000 / 4 * 7 / 10), "seed {}: {:?}", seed, kinds);
                    assert!(s.samples * 100 / s.pulses >= 93, "seed {}: {} of {}", seed, s.samples, s.pulses);
                })
            });
        }
    });
}
