//! Broken programs must be refused or fail politely. A crash here would take the whole process down.

use spider::clean::Rules;
use spider::output::Format;
use spider::run::{on_big_stack, Engine, Options, Trouble};

fn sources() -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir("examples")
        .unwrap()
        .map(|f| std::fs::read_to_string(f.unwrap().path()).unwrap().replace("\r\n", "\n"))
        .collect();
    v.sort();
    let guide = std::fs::read_to_string("GUIDE.md").unwrap().replace("\r\n", "\n");
    v.extend(guide.split("```spider\n").skip(1).map(|b| b.split("\n```\n").next().unwrap().to_string()));
    v
}

/// Splits into words, numbers and single symbols, so that edits often still parse.
fn pieces(s: &str) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    let mut word = false;
    for c in s.chars() {
        let w = c.is_alphanumeric() || c == '_';
        if w && word {
            out.last_mut().unwrap().push(c);
        } else {
            out.push(c.to_string());
        }
        word = w;
    }
    out
}

const SPARE: &[&str] = &[
    "0", "-1", "9223372036854775807", "1e308", "~", "~(", ")", "{", "}", "[", "]", "[int]", "->", "end", "start", ":", "%",
    "\"", "//", "**", "while", "true", "not", "if", "then", "else", "let", "x", "pick", "len", "rand", "repeat", "when",
    "require", "for", "in", "..", "..=", "learn", "layer", "neuron", "\u{1F577}", "é", "0.0", "log", "sqrt",
    "mirror", "python", "javascript", "solve", "where", "mix", "use", "print", "name", "code", "slip", "steps", "append", "+=", "1.5",
];

fn survive(seed: u64, count: usize) -> (usize, usize) {
    let sources = sources();
    let mut state = seed;
    let mut below = |n: usize| {
        state = state.wrapping_add(0x9E3779B97F4A7C15);
        (spider::runtime::mix(state) % n as u64) as usize
    };
    let (mut compiled, mut ran) = (0, 0);
    for _ in 0..count {
        let mut p = pieces(&sources[below(sources.len())]);
        for _ in 0..1 + below(3) {
            let i = below(p.len());
            match below(5) {
                0 => drop(p.remove(i)),
                1 => p[i] = SPARE[below(SPARE.len())].into(),
                2 => p.insert(i, format!(" {} ", SPARE[below(SPARE.len())])),
                3 => {
                    let j = below(p.len());
                    p.swap(i, j)
                }
                _ => {
                    let j = below(p.len());
                    p[i] = p[j].clone()
                }
            }
        }
        let src = p.concat();
        match spider::compile_source(&src) {
            Err(ds) => {
                for d in ds {
                    d.render("t", &src);
                    d.json();
                }
            }
            Ok(mut m) => {
                compiled += 1;
                if let Some(l) = &mut m.learn {
                    l.pulses = l.pulses.min(300);
                }
                let format = if m.preference { Format::Preference } else { Format::Chat };
                let e = match Engine::new(m, 1) {
                    Ok(e) => e,
                    Err(Trouble::Fault(_) | Trouble::Compile(_)) => continue,
                };
                // Only programs that accept something: `generate` would search a long time otherwise.
                if e.traffic(4).is_ok_and(|(_, ok)| ok > 0) {
                    let o = Options { label: String::new(), count: 1, threads: 1, format, rules: Rules { duplicates: true, similar: Some(0.7), ..Rules::default() }, bare: false };
                    let s = e.generate(&o, &mut |_, _| Ok(())).unwrap();
                    ran += s.samples as usize;
                }
            }
        }
    }
    (compiled, ran)
}

#[test]
fn damaged_programs_never_crash() {
    // More with SPIDER_DAMAGE=20000, say.
    let each = std::env::var("SPIDER_DAMAGE").ok().and_then(|n| n.parse().ok()).unwrap_or(2000);
    let results: Vec<(usize, usize)> = std::thread::scope(|s| {
        let ts: Vec<_> = (0..6).map(|t| s.spawn(move || on_big_stack(|| survive(t * 7919 + each as u64, each)))).collect();
        ts.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let compiled: usize = results.iter().map(|r| r.0).sum();
    let ran: usize = results.iter().map(|r| r.1).sum();
    println!("{} of {} damaged programs still compiled, {} made a sample", compiled, 6 * each, ran);
    assert!(compiled > 1000 && ran > 500, "{} compiled, {} ran", compiled, ran);
}

#[test]
fn deep_and_wide_programs() {
    on_big_stack(|| {
        let nested = format!("node start {{ let x = {}1{} assistant \"x\" }}", "(".repeat(5000), ")".repeat(5000));
        assert!(spider::compile_source(&nested).err().unwrap()[0].msg.contains("nested too deeply"));
        let blocks = format!("node start {{ {} {} }}", "if true { ".repeat(5000), "}".repeat(5000));
        assert!(spider::compile_source(&blocks).err().unwrap()[0].msg.contains("nested too deeply"));
        // A long sum, a wide layer, and a frame larger than one stack page.
        let sum = vec!["x"; 3000].join(" + ");
        let lets: String = (0..2000).map(|i| format!("let v{} = x + {}\n", i, i)).collect();
        let src = format!(
            "learn 512 layer h[300] = tanh(~(x, x / 2))
             node start {{ let x = rand(1, 3)\n{}let s = {}\nassistant \"{{s}} {{v1999}}\" -> end : ~(h), end : ~(h) }}",
            lets, sum
        );
        let m = spider::compile_source(&src).unwrap_or_else(|d| panic!("{}", d[0].msg));
        let e = Engine::new(m, 1).unwrap_or_else(|_| panic!("did not build"));
        let mut got = String::new();
        let o = Options { label: String::new(), count: 1, threads: 1, format: Format::Chat, rules: Rules { duplicates: true, similar: Some(0.7), ..Rules::default() }, bare: true };
        e.generate(&o, &mut |l, _| {
            got = l.to_string();
            Ok(())
        })
        .unwrap();
        let ok = (1..=3).any(|x| got.contains(&format!("\"{} {}\"", 3000 * x, x + 1999)));
        assert!(ok, "{}", got);
    });
}
