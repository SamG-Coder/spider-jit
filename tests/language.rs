//! What programs mean, what the checker catches, and how failures are reported.

use spider::clean::Rules;
use spider::output::Format;
use spider::run::{on_big_stack, Engine, Options, Stopped, Summary, Trouble};

struct Ran {
    records: Vec<String>,
    summary: Summary,
}

fn try_run(src: &str, count: u64, threads: usize) -> Result<Ran, String> {
    on_big_stack(|| {
        let m = spider::compile_source(src).map_err(|d| d.iter().map(|d| d.render("t", src)).collect::<String>())?;
        let format = if m.preference { Format::Preference } else { Format::Chat };
        let seed = m.seed.unwrap_or(0);
        let e = Engine::new(m, seed).map_err(|t| match t {
            Trouble::Compile(e) => e,
            Trouble::Fault(f) => format!("practice fault line {}: {}", f.line, f.why),
        })?;
        let mut records = vec![];
        let o = Options { label: String::new(), count, threads, format, rules: Rules { duplicates: true, ..Rules::default() }, bare: true };
        let summary = e
            .generate(&o, &mut |l, _| {
                records.push(l.to_string());
                Ok(())
            })
            .unwrap();
        Ok(Ran { records, summary })
    })
}

/// The text of the one assistant message a tiny program writes.
fn says(body: &str) -> String {
    says_with("", body)
}
fn says_with(top: &str, body: &str) -> String {
    let src = format!("{}\nnode start {{\n{}\n}}", top, body);
    let r = try_run(&src, 1, 1).unwrap_or_else(|e| panic!("{}\n{}", src, e));
    if let Stopped::Fault(f) = &r.summary.stopped {
        panic!("{}\nfault: {}", src, f.why);
    }
    let rec = &r.records[0];
    let at = rec.rfind("\"content\": \"").unwrap() + 12;
    rec[at..rec.rfind("\"}").unwrap()].to_string()
}
fn shows(expr: &str) -> String {
    says(&format!("assistant \"{{{}}}\"", expr))
}
fn fault(src: &str) -> (u32, String) {
    match try_run(src, 1, 1) {
        Ok(Ran { summary: Summary { stopped: Stopped::Fault(f), .. }, .. }) => (f.line, f.why),
        Ok(r) => panic!("expected a fault, got {:?}", r.records),
        Err(e) => panic!("expected a fault, got {}", e),
    }
}
fn mistake(src: &str) -> String {
    match try_run(src, 1, 1) {
        Err(e) => e,
        Ok(r) => panic!("expected a mistake, got {:?}\n{}", r.records, src),
    }
}

#[test]
fn arithmetic() {
    for (e, want) in [
        ("1 + 2 * 3", "7"),
        ("(1 + 2) * 3", "9"),
        ("7 // 2", "3"),
        ("-7 // 2", "-4"),
        ("-7 % 3", "2"),
        ("7 % -3", "-2"),
        ("7 / 2", "3.5"),
        ("6 / 2", "3"),
        ("2 ** 10", "1024"),
        ("-2 ** 2", "-4"),
        ("2.0 ** 0.5", "1.41421356237"),
        ("0.1 + 0.2", "0.3"),
        ("1_000_000 * 3", "3000000"),
        ("7.5 // 2", "3"),
        ("min(3, 1, 2) + max(4, 9)", "10"),
        ("min(3, 1.5)", "1.5"),
        ("abs(-4) + abs(-0.5)", "4.5"),
        ("gcd(12, 18) + lcm(4, 6)", "18"),
        ("round(2.5)", "3"),
        ("round(3.14159, 2)", "3.14"),
        ("floor(-1.5) + ceil(1.2)", "0"),
        ("int(\"1,234\") + int(3.9)", "1237"),
        ("sqrt(16) + log(exp(2))", "6"),
        ("1 < 2 and not (3 == 4 or false)", "true"),
        ("if 2 > 1 then \"a\" else \"b\"", "a"),
        ("if 2 > 1 { 5 } else { 6 }", "5"),
        ("3 in [1, 2, 3]", "true"),
        ("9 not in [1, 2, 3]", "true"),
        ("\"b\" < \"abc\"", "false"),
        ("[1, 2] == [1, 2] and [1] != [2]", "true"),
        ("int(true) + 1", "2"),
    ] {
        assert_eq!(shows(e), want, "{}", e);
    }
}

#[test]
fn text_and_lists() {
    for (e, want) in [
        ("1234567.891:,.2", "1,234,567.89"),
        ("-1234:,", "-1,234"),
        ("5:02", "05"),
        ("-0.001:.2", "0.00"),
        ("3:.2", "3.00"),
        ("words(1234)", "one thousand two hundred thirty-four"),
        ("words(-40)", "minus forty"),
        ("words(0)", "zero"),
        ("ordinal(11) + ordinal(22) + ordinal(103)", "11th22nd103rd"),
        ("plural(2, \"box\") + plural(3, \"berry\") + plural(2, \"day\") + plural(2, \"child\", \"children\")", "boxesberriesdayschildren"),
        ("an(\"apple\") + an(\"hour\") + an(\"unicorn\") + an(\"pear\")", "an applean houra unicorna pear"),
        ("join(sort([3, 1, 2]), \"-\")", "1-2-3"),
        ("join(reverse(split(\"a b c\", \" \")), \",\")", "c,b,a"),
        ("append([1, 2], 3)", "[1, 2, 3]"),
        ("[1, 2] + [3]", "[1, 2, 3]"),
        ("[\"x\", \"y\"]", "[\\\"x\\\", \\\"y\\\"]"),
        ("sum([1, 2, 3]) + len(range(0, 5))", "11"),
        ("sum([0.5, 1])", "1.5"),
        ("max([4, 9, 2]) - min([4, 9, 2])", "7"),
        ("slice([1, 2, 3, 4], 1, -1)", "[2, 3]"),
        ("slice(\"héllo\", 1, 3)", "él"),
        ("\"héllo\"[1]", "é"),
        ("len(\"héllo\")", "5"),
        ("[10, 20, 30][1]", "20"),
        ("index_of([\"a\", \"b\"], \"b\")", "1"),
        ("count([1, 1, 2], 1)", "2"),
        ("unique([1, 2, 1])", "[1, 2]"),
        ("replace(\"a-b-c\", \"-\", \"+\")", "a+b+c"),
        ("upper(\"ab\") + title(\"the cat\") + capitalize(\"dog\")", "ABThe CatDog"),
        ("repeat(\"ab\", 3)", "ababab"),
        ("find(\"hello\", \"l\")", "2"),
        ("json(\"say \\\"hi\\\"\")", "\\\"say \\\\\\\"hi\\\\\\\"\\\""),
        ("[int]", "[]"),
        ("append([text], \"z\")", "[\\\"z\\\"]"),
    ] {
        assert_eq!(shows(e), want, "{}", e);
    }
}

#[test]
fn text_blocks_lose_their_indentation() {
    let got = says("let x = 3\nassistant \"\"\"\n    one {x}\n      two\n\n    {x} three {{x}}\n    \"\"\"");
    assert_eq!(got, "one 3\\n  two\\n\\n3 three {x}");
    assert_eq!(says("let x = 3\nassistant \"\"\"\n  a\n  {x}\n  \"\"\""), "a\\n3");
    assert_eq!(says(r#"assistant r"\d{2}""#), r"\\d{2}");
    assert_eq!(says("let s = \"a\"\nassistant \"{join([s, \"b\"], \", \")}!\""), "a, b!");
}

#[test]
fn control_flow() {
    assert_eq!(says("let s = 0\nfor i in 0..5 { s += i }\nassistant \"{s}\""), "10");
    assert_eq!(says("let s = 0\nfor i in 1..=5 { if i == 3 { continue } s += i }\nassistant \"{s}\""), "12");
    assert_eq!(says("let s = 0\nfor i in 0..100 { if i == 4 { break } s = i }\nassistant \"{s}\""), "3");
    assert_eq!(says("let s = \"\"\nfor w in [\"a\", \"b\"] { s += w + \".\" }\nassistant s"), "a.b.");
    assert_eq!(says("let n = 27\nlet k = 0\nwhile n != 1 { n = if n % 2 == 0 then n // 2 else 3 * n + 1  k += 1 }\nassistant \"{k}\""), "111");
    assert_eq!(says("let x = 5\nif x < 3 { x = 1 } elif x < 6 { x = 2 } else { x = 3 }\nassistant \"{x}\""), "2");
    // Changing the loop variable in the body does not disturb the loop.
    assert_eq!(says("let s = 0\nfor i in 0..3 { i = i * 10  s += i }\nassistant \"{s}\""), "30");
}

#[test]
fn functions() {
    let top = "fn fib(n: int) -> int { if n < 2 { return n } return fib(n - 1) + fib(n - 2) }
        fn mean(xs: [real]) -> real { let s = 0.0 for x in xs { s += x } return s / len(xs) }
        fn many(a: int, b: real, c: text, d: bool, e: [int]) -> text { return \"{a} {b} {c} {d} {e}\" }";
    assert_eq!(says_with(top, "let v = [1, 2]\nassistant \"{fib(20)} {mean([1, 2, 6])} {mean(v)}\""), "6765 3 1.5");
    assert_eq!(says_with(top, "assistant many(1, 2, \"x\", true, [4, 5])"), "1 2 x true [4, 5]");
}

#[test]
fn banks() {
    let top = "const BIG = 2 * 50
        bank one = [\"only\"]
        bank stock(name, price, hot) = [(\"tea\", 3, true), (\"jam\", 4.5, false)]";
    assert_eq!(says_with(top, "assistant \"{pick(one)} {one[0]} {len(stock)} {BIG}\""), "only only 2 100");
    assert_eq!(
        says_with(top, "let s = \"\" for r in stock { s += \"{r.name}={r.price}={r.hot};\" } assistant s"),
        "tea=3=true;jam=4.5=false;"
    );
    assert_eq!(says_with(top, "let two = sample(stock, 2) require two[0].name == \"jam\" assistant two[1].name"), "tea");
}

#[test]
fn jumps_can_go_anywhere() {
    // Out of the middle of loops, backwards, forwards, and into nodes declared earlier or later.
    let src = "
        last -> end
        node hop { k += 1  -> back when k < 4, last when k >= 4 }
        node start {
          let k = 0
          let trail = \"\"
          for i in 0..10 { for j in 0..10 { if i * j == 6 { trail += \"{i}{j}\"  -> hop } } }
          assistant \"never\"
        }
        node back { trail += \"b\"  if k == 2 { -> hop } trail += \"c\"  -> hop }
        node last { assistant \"{trail}{k}\" }";
    let r = try_run(src, 1, 1).unwrap();
    assert!(r.records[0].contains("\"16bcbbc4\""), "{}", r.records[0]);
}

#[test]
fn link_shares_and_guards() {
    let src = "
        node start { let x = rand(1, 2)  -> a : 60%, b : 30%, c when x == 1 : 10% }
        node a { assistant \"a\" tag k = \"a\" }
        node b { assistant \"b\" tag k = \"b\" }
        node c { assistant \"c{x}\" tag k = \"c\" }";
    let r = try_run(src, 40_000, 4).unwrap();
    let k = &r.summary.tags.tags["k"];
    let share = |s: &str| k[&format!("\"{}\"", s)] as f64 / 40_000.0;
    // Half the time c is closed and a:b is 2:1.
    assert!((share("a") - (0.5 * 0.6 + 0.5 * 2.0 / 3.0)).abs() < 0.01, "{}", share("a"));
    assert!((share("c") - 0.05).abs() < 0.005, "{}", share("c"));
    assert!(!r.records.iter().any(|x| x.contains("c2")));
}

#[test]
fn randomness_is_fair_and_repeatable() {
    let src = "seed 9 node start { let d = rand(1, 6) let g = normal(10, 2) assistant \"{d}\" tag d = d tag g = g > 12
        tag w = pick_weighted([\"x\", \"y\"], [3, 1]) tag c = chance(0.25) tag u = uniform(0, 1) < 0.5
        tag s = join(shuffle([1, 2, 3]), \"\") }";
    let r = try_run(src, 60_000, 3).unwrap();
    let t = &r.summary.tags.tags;
    let share = |n: &str, v: &str| t[n][v] as f64 / 60_000.0;
    for d in 1..=6 {
        assert!((share("d", &d.to_string()) - 1.0 / 6.0).abs() < 0.01);
    }
    assert!((share("g", "true") - 0.1587).abs() < 0.01);
    assert!((share("w", "\"x\"") - 0.75).abs() < 0.01);
    assert!((share("c", "true") - 0.25).abs() < 0.01);
    assert!((share("u", "true") - 0.5).abs() < 0.01);
    assert_eq!(t["s"].len(), 6);
    assert!(t["s"].values().all(|n| (*n as f64 / 60_000.0 - 1.0 / 6.0).abs() < 0.01));
    assert_eq!(r.records, try_run(src, 60_000, 16).unwrap().records);
}

#[test]
fn tool_calls_line_up() {
    let src = "tool a(x: int, ys: [text]) \"About a\" tool b()
        node start { user \"q\" call a(ys: [\"p\\\"q\"], x: 3) call b() result \"r0\" result \"r1\" assistant \"done\" }";
    let r = &try_run(src, 1, 1).unwrap().records[0];
    assert!(r.contains(r#""content": null, "tool_calls": [{"id": "call_0""#), "{}", r);
    assert!(r.contains(r#""arguments": "{\"x\": 3, \"ys\": [\"p\\\"q\"]}""#), "{}", r);
    assert!(r.contains(r#"{"role": "tool", "tool_call_id": "call_1", "content": "r1"}"#), "{}", r);
    assert!(r.contains(r#""ys": {"type": "array", "items": {"type": "string"}}"#), "{}", r);
}

#[test]
fn failures_name_the_line_and_never_crash() {
    let at = |body: &str| fault(&format!("node start {{ user \"u\"\nlet z = rand(0, 0)\nlet xs = [1, 2]\n{}\nassistant \"x\" }}", body));
    assert_eq!(at("let q = 1 // z"), (4, "division by zero".into()));
    assert_eq!(at("let q = 1 / z"), (4, "division by zero".into()));
    assert_eq!(at("let q = 1 % z"), (4, "division by zero".into()));
    assert_eq!(at("let q = xs[z + 2]"), (4, "index 2 is outside a list of length 2".into()));
    assert_eq!(at("let q = xs[z - 1]"), (4, "index -1 is outside a list of length 2".into()));
    assert!(at("let q = 9223372036854775807 + z + 1").1.contains("overflow"));
    assert!(at("let q = (z + 4611686018427387904) * 2").1.contains("overflow"));
    assert!(at("let q = 10 ** (z + 19)").1.contains("overflow"));
    assert!(at("while z == 0 { z = 0 }").1.contains("never ends"));
    assert!(at("let q = pick(slice(xs, 0, 0))").1.contains("empty list"));
    assert!(at("let q = log(z)").1.contains("log(0)"));
    assert!(at("let q = \"{exp(1000)}\"").1.contains("infinite"));
    assert!(at("let s = \"ab\" for i in 0..60 { s = s + s }").1.contains("64 MB"));
    assert!(at("-> end when z == 1").1.contains("no link is open"));
    assert!(at("result \"r\"").1.contains("no `call` before it"));
    let deep = "fn f(n: int) -> int { return f(n + 1) + 1 }\nnode start { assistant \"{f(0)}\" }";
    assert!(fault(deep).1.contains("too deeply"));
    let loops = "node start { -> b } node b { -> start } node c { assistant \"x\" }";
    assert!(mistake(loops).contains("never writes a message"));
}

#[test]
fn a_net_that_rejects_everything_stops() {
    let r = try_run("node start { let x = rand(1, 9) require x > 10 assistant \"x\" }", 5, 4).unwrap();
    assert!(matches!(r.summary.stopped, Stopped::Dry));
    assert_eq!(r.records.len(), 0);
}

#[test]
fn mistakes_are_explained() {
    let n = |body: &str| mistake(&format!("node start {{\n{}\nassistant \"x\" }}", body));
    for (got, wants) in [
        (n("let x = y"), vec!["t:2:9", "nothing named `y`"]),
        (n("let count = 1 let z = cuont"), vec!["did you mean `count`"]),
        (n("let x = 1 x = 2.5"), vec!["`x` holds int but this is real", "`let x = 0.0`"]),
        (n("x = 2"), vec!["has not been set before", "let x"]),
        (n("let x = \"a\" + 1"), vec!["braces"]),
        (n("let x = 1 < 2 < 3"), vec!["cannot be chained"]),
        (n("let x = choice([1])"), vec!["did you mean `pick`"]),
        (n("let x = rand(1)"), vec!["use rand(int, int)"]),
        (n("let x = []"), vec!["[int]"]),
        (n("let x = [1, \"a\"]"), vec!["mixes int and text"]),
        (n("-> nowhere"), vec!["no node named `nowhere`"]),
        (n("let x = ~0.5"), vec!["learnable"]),
        (n("return 1"), vec!["-> end"]),
        (n("call foo(x: 1)"), vec!["no tool named `foo`"]),
        (n("usr \"hi\""), vec!["did you mean `user`"]),
        (n("let x = 'a'"), vec!["double quotes"]),
        (n("let s = \"abc"), vec!["never closed"]),
        (n("let x = rarity(\"a\")"), vec!["reward"]),
        (n("let x = \"{1:q}\""), vec!["unknown number format"]),
        (mistake("node begin { }"), vec!["no node named `start`"]),
        (mistake("bank b from \"x.txt\" node start { assistant \"x\" }"), vec!["cannot load files", "from code only"]),
        (mistake("neuron a = sigmoid(b) neuron b = tanh(a) node start { -> end : a }"), vec!["feeding itself"]),
        (mistake("fn f() -> int { if true { return 1 } } node start { assistant \"{f()}\" }"), vec!["without a `return`"]),
        (mistake("node start { -> a, b } node a { let q = 1 -> b } node b { assistant \"{q}\" }"), vec!["`q` may not be set yet when `b` runs"]),
    ] {
        for w in wants {
            assert!(got.contains(w), "wanted `{}` in:\n{}", w, got);
        }
    }
}

#[test]
fn several_mistakes_come_out_at_once() {
    let got = mistake("node start {\nlet a = nope\nlet b = a + 1\nlet c = alsonope\nassistant \"{a} {b} {c}\"\n}");
    assert_eq!(got.matches("error:").count(), 2, "{}", got);
}

#[test]
fn preference_pairs() {
    let r = try_run("node start { user \"q\" assistant \"good\" rejected \"bad\" }", 1, 1).unwrap();
    assert_eq!(
        r.records[0],
        r#"{"prompt": [{"role": "user", "content": "q"}], "chosen": [{"role": "assistant", "content": "good"}], "rejected": [{"role": "assistant", "content": "bad"}]}"#
    );
}

#[test]
fn examples_run() {
    for f in std::fs::read_dir("examples").unwrap() {
        let p = f.unwrap().path();
        let src = std::fs::read_to_string(&p).unwrap();
        let r = try_run(&src, 500, 4).unwrap_or_else(|e| panic!("{}: {}", p.display(), e));
        assert_eq!(r.records.len(), 500, "{}", p.display());
    }
}

#[test]
fn every_program_in_the_guide_runs() {
    let guide = std::fs::read_to_string("GUIDE.md").unwrap().replace("\r\n", "\n");
    let programs: Vec<&str> = guide.split("```spider\n").skip(1).map(|b| b.split("\n```\n").next().unwrap()).collect();
    assert!(programs.len() >= 6);
    for p in programs {
        let r = try_run(p, 50, 2).unwrap_or_else(|e| panic!("{}\n{}", p, e));
        assert_eq!(r.records.len(), 50, "{}\n{:?}", p, r.summary.stopped);
    }
}
