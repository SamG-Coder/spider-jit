//! Features about the data itself: mirrored code, puzzles, exact mixes, near-copies and test parts.

use spider::clean::{Part, Rules};
use spider::output::Format;
use spider::run::{on_big_stack, Engine, Options, Stopped, Summary, Trouble};
use std::collections::{BTreeMap, HashSet};
use std::process::Command;

struct Ran {
    records: Vec<(String, Part)>,
    summary: Summary,
}

fn try_run(src: &str, count: u64, threads: usize, rules: Rules) -> Result<Ran, String> {
    on_big_stack(|| {
        let m = spider::compile_source(src).map_err(|d| d.iter().map(|d| d.render("t", src)).collect::<String>())?;
        let format = if m.preference { Format::Preference } else { Format::Chat };
        let seed = m.seed.unwrap_or(0);
        let e = Engine::new(m, seed).map_err(|t| match t {
            Trouble::Compile(e) => e,
            Trouble::Fault(f) => f.why,
        })?;
        let mut records = vec![];
        let o = Options { label: String::new(), count, threads, format, rules, bare: false };
        let summary = e
            .generate(&o, &mut |l, part| {
                records.push((l.to_string(), part));
                Ok(())
            })
            .unwrap();
        Ok(Ran { records, summary })
    })
}
fn run(src: &str, count: u64, rules: Rules) -> Ran {
    try_run(src, count, 3, rules).unwrap_or_else(|e| panic!("{}\n{}", src, e))
}
fn any() -> Rules {
    Rules { duplicates: true, ..Rules::default() }
}
fn mistake(src: &str) -> String {
    match try_run(src, 1, 1, any()) {
        Err(e) => e,
        Ok(r) => panic!("expected a mistake, got {:?}\n{}", r.records, src),
    }
}
fn fault(src: &str) -> String {
    match run(src, 1, any()).summary.stopped {
        Stopped::Fault(f) => f.why,
        s => panic!("expected a fault, got {:?}\n{}", s, src),
    }
}

/// Every JSON string stored under `key`, decoded.
fn strings(record: &str, key: &str) -> Vec<String> {
    let mark = format!("\"{}\": \"", key);
    let mut out = vec![];
    let mut rest = record;
    while let Some(i) = rest.find(&mark) {
        rest = &rest[i + mark.len()..];
        let mut s = String::new();
        let mut it = rest.char_indices();
        while let Some((at, c)) = it.next() {
            match c {
                '"' => {
                    rest = &rest[at..];
                    break;
                }
                '\\' => match it.next().unwrap().1 {
                    'n' => s.push('\n'),
                    't' => s.push('\t'),
                    'r' => s.push('\r'),
                    c => s.push(c),
                },
                c => s.push(c),
            }
        }
        out.push(s);
    }
    out
}

/// Code, output, slip and steps of a program that is one mirror.
fn mirror(lang: &str, top: &str, before: &str, body: &str) -> [String; 4] {
    let src = mirror_source(lang, top, before, body);
    let r = run(&src, 1, any());
    if let Stopped::Fault(f) = &r.summary.stopped {
        panic!("{}\n{}", src, f.why);
    }
    let rec = &r.records[0].0;
    let one = |k: &str| strings(rec, k).remove(0);
    [one("code"), one("out"), one("slip"), one("steps")]
}
fn mirror_source(lang: &str, top: &str, before: &str, body: &str) -> String {
    format!(
        "{}\nnode start {{\n{}\nlet c = \"\"\nlet o = \"\"\nlet w = \"\"\nlet t = \"\"\nmirror {} (code: c, out: o, slip: w, steps: t) {{\n{}\n}}\nuser \"x\"\nassistant \"y\"\ntag code = c\ntag out = o\ntag slip = w\ntag steps = t\n}}",
        top, before, lang, body
    )
}

const GCD: &str = "fn hcf(a: int, b: int) -> int { if b == 0 { return a } return hcf(b, a % b) }";

#[test]
fn a_mirror_runs_and_writes_itself_down() {
    let body = "use hcf\nlet total = 0\nfor i in 1..=n {\n if hcf(i, 6) == 1 or i in xs { total += i * 2 } elif i > 4 { continue }\n}\nlet kept = append(xs, total // 4)\nprint(\"{total / 8:.2}\", total % 5, not (total > 3 and n < 2))";
    let [code, out, _, steps] = mirror("python", GCD, "let n = 5\nlet xs = [2, -3]", body);
    assert_eq!(
        code,
        "def hcf(a, b):\n    if b == 0:\n        return a\n    return hcf(b, a % b)\n\ntotal = 0\nfor i in range(1, 6):\n    if hcf(i, 6) == 1 or i in [2, -3]:\n        total += i * 2\n    elif i > 4:\n        continue\nkept = [2, -3] + [total // 4]\nprint(f\"{total / 8:.2f}\", total % 5, not (total > 3 and 5 < 2))\n"
    );
    assert_eq!(out, "2.00 1 True\n");
    assert!(steps.starts_with("line 6: total = 0\nline 7: i = 1\nline 8: hcf(i, 6) == 1 or i in [2, -3] is True\nline 9: total = 2\n"), "{}", steps);
    assert!(steps.ends_with("line 12: kept = [2, -3, 4]\nline 13: prints 2.00 1 True\n"), "{}", steps);

    let body = "let total = 0\nlet xs = [int]\nfor i in 0..n { xs = append(xs, i * i) total -= i }\nlet s = \"{total}/{len(xs)}\"\nprint(s, total // 4, total % 4, sum(xs) / 4)";
    let [code, out, ..] = mirror("javascript", "", "let n = 4", body);
    assert_eq!(
        code,
        "var total = 0;\nvar xs = [];\nfor (var i = 0; i < 4; i++) {\n  xs.push(i * i);\n  total -= i;\n}\nvar s = `${total}/${xs.length}`;\nconsole.log(s, Math.floor(total / 4), total % 4, xs.reduce((a, b) => a + b, 0) / 4);\n"
    );
    // Rounded down by Math.floor, but `%` keeps the sign, unlike Python's.
    assert_eq!(out, "-6/4 -2 -2 3.5\n");
}

#[test]
fn values_look_the_way_each_language_shows_them() {
    let show = |lang: &str, e: &str| mirror(lang, "", "", &format!("let v = {}\nprint(v)", e))[1].trim_end().to_string();
    for (e, py, js) in [
        ("1.0", "1.0", "1"),
        ("0.1 + 0.2", "0.30000000000000004", "0.30000000000000004"),
        ("1e21", "1e+21", "1e+21"),
        ("1e16", "1e+16", "10000000000000000"),
        ("1e-5", "1e-05", "0.00001"),
        ("1e-7", "1e-07", "1e-7"),
        // Halfway between two spellings: the even digit wins.
        ("147.302520751953125", "147.30252075195312", "147.30252075195312"),
        ("0.0 - 0.0", "0.0", "0"),
        ("-(1.0 - 1.0)", "-0.0", "-0"),
        ("1 < 2", "True", "true"),
        ("7 / 2", "3.5", "3.5"),
    ] {
        assert_eq!((show("python", e).as_str(), show("javascript", e).as_str()), (py, js), "{}", e);
    }
    assert_eq!(show("python", "[\"it's\", \"a\\\"b\", \"c\"]"), "[\"it's\", 'a\"b', 'c']");
    assert_eq!(show("python", "round(2.5)"), "2");
    assert_eq!(show("javascript", "round(2.5)"), "3");
}

#[test]
fn slips_are_wrong_and_small() {
    let src = mirror_source("python", "", "let xs = [rand(1, 50), rand(1, 50), rand(1, 50)]", "let s = 0\nfor x in xs { s += x }\nprint(s)")
        .replace("user \"x\"", "require w != o\nuser \"x\"");
    let r = run(&src, 300, any());
    for (rec, _) in &r.records {
        let n = |k: &str| strings(rec, k)[0].trim().parse::<i64>().unwrap();
        assert!([1, 10].contains(&(n("out") - n("slip")).abs()), "{}", rec);
    }
    // A slip that makes a loop endless is thrown away quickly.
    let r = run(&mirror_source("python", "", "", "let i = 5\nwhile i > 0 { i -= 1 }\nprint(i)"), 200, any());
    assert_eq!(r.records.len(), 200);
}

#[test]
fn names_can_vary() {
    let body = "let a = 1\nlet b = a + 1\nprint(b)";
    let src = mirror_source("python", "", "name a = \"first\"\nname b = pick([\"second\", \"next\"])", body);
    let codes: HashSet<String> = run(&src, 50, any()).records.iter().map(|r| strings(&r.0, "code")[0].clone()).collect();
    assert_eq!(codes, ["first = 1\nsecond = first + 1\nprint(second)\n".into(), "first = 1\nnext = first + 1\nprint(next)\n".into()].into());
    let named = |n: &str| fault(&mirror_source("python", "", n, body));
    assert!(named("name a = \"for\"").contains("cannot be a variable name"));
    assert!(named("name a = \"b\"").contains("would both be called b"));
}

#[test]
fn mirrors_refuse_what_they_cannot_keep_true() {
    let bad = |lang: &str, before: &str, body: &str| mistake(&mirror_source(lang, "", before, body));
    assert!(bad("python", "", "if true { let a = 1 }\nprint(a)").contains("may not be set yet in the code"));
    assert!(bad("python", "let a = 1", "print(a)\na = 2").contains("only a mirror can change it"));
    assert!(bad("python", "", "let x = 1.5\nx = 2").contains("Python would print them differently"));
    assert!(bad("python", "", "print(words(3))").contains("cannot be mirrored into Python"));
    assert!(bad("python", "", "user \"hi\"").contains("cannot go inside a mirror"));
    assert!(bad("javascript", "", "print([1, 2])").contains("cannot be printed here"));
    assert!(bad("javascript", "", "let i = 9\nfor i in 0..3 { print(i) }\nprint(i)").contains("one past the end"));
    assert!(bad("javascript", "", "let n = 3\nfor i in 0..n { n -= 1 }").contains("changes its own counter or end"));
    assert!(mistake("node start { print(1) user \"a\" assistant \"b\" }").contains("only works inside a mirror"));
    assert!(fault(&mirror_source("javascript", "", "let t9 = pick([\"5%d\"])", "print(t9, 2)")).contains("console.log treats %"));
    // Two languages are fine on separate paths, never in one piece of code.
    let two = "node start { let c = \"\" mirror python (code: c) { let a = 1 } mirror javascript (code: c) { let b = 1 } user c assistant \"x\" }";
    assert!(fault(two).contains("another language"));
}

/// The real thing: whatever the example claims its code prints, Python and Node must print.
#[test]
fn real_python_and_node_agree() {
    let src = std::fs::read_to_string("examples/predict_output.spdr").unwrap();
    let r = run(&src, 300, Rules::default());
    let mut by_lang: BTreeMap<String, Vec<(String, String, String)>> = BTreeMap::new();
    for (rec, _) in &r.records {
        let texts = strings(rec, "content");
        let fenced = |t: &str| t.rsplit_once("\n```").unwrap().0.rsplit_once("```").map(|x| x.1.split_once('\n').unwrap().1.to_string() + "\n");
        let code = texts[0].split_once("```").unwrap().1.split_once('\n').unwrap().1.trim_end_matches('`').to_string();
        by_lang.entry(strings(rec, "lang").remove(0)).or_default().push((code, fenced(&texts[1]).unwrap(), fenced(&texts[2]).unwrap()));
    }
    let dir = std::env::temp_dir().join(format!("spider-mirrors-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (lang, programs, end) in [("python", ["python3", "python"], "print(\"<end>\")\n"), ("javascript", ["node", "nodejs"], "console.log(\"<end>\");\n")] {
        let all = &by_lang[lang];
        assert!(all.len() > 50);
        let file = dir.join(lang);
        std::fs::write(&file, all.iter().map(|x| x.0.clone() + end).collect::<String>()).unwrap();
        let ran = programs.iter().find_map(|p| Command::new(p).arg(&file).output().ok().filter(|o| o.status.success()));
        let Some(ran) = ran else {
            println!("skipped: no {} here", lang);
            continue;
        };
        let text = String::from_utf8(ran.stdout).unwrap().replace("\r\n", "\n");
        let real: Vec<&str> = text.split("<end>\n").collect();
        for ((code, claimed, wrong), real) in all.iter().zip(real) {
            assert_eq!(claimed, real, "{}", code);
            assert_ne!(wrong, real, "{}", code);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn solve_counts_answers() {
    let solve = |s: &str, show: &str| {
        let r = run(&format!("node start {{ let k = 12 let xs = [3, 4, 6]\n{}\nuser \"q\" assistant \"{}\" }}", s, show), 1, any());
        strings(&r.records[0].0, "content")[1].clone()
    };
    assert_eq!(solve("solve n: a in 1..=9, b in 1..=9 where a * b == k, a < b", "{n} {a} {b}"), "2 2 6");
    assert_eq!(solve("solve n: a in 1..=9, b in a..=9 where a * b == k, a + b == 7", "{n} {a} {b}"), "1 3 4");
    assert_eq!(solve("solve n: a in xs where a > 6", "{n} {a}"), "0 0");
    assert_eq!(solve("solve n: a in xs, w in [\"x\", \"yy\"] where len(w) * 2 == a, a in xs", "{n} {a}{w}"), "1 4yy");
    let bad = |s: &str| mistake(&format!("node start {{ let k = 1 {} user \"q\" assistant \"a\" }}", s));
    assert!(bad("solve n: a in 1..5 where k == 1").contains("does not mention any unknown"));
    assert!(bad("solve n: a in 1..5, a in 1..5 where a > 1").contains("appears twice"));
    let all = |n: usize, f: &dyn Fn(usize) -> String| (0..n).map(f).collect::<Vec<_>>().join(", ");
    let many = |n: usize| format!("solve n: {} where {}", all(n, &|i| format!("u{} in 0..2", i)), all(n, &|i| format!("u{} == {}", i, i % 2)));
    assert_eq!(solve(&many(40), "{n} {u38}{u39}"), "1 01");
    assert!(bad(&many(41)).contains("at most 40"));

    // Puzzles in the example: search again here, the slow way.
    let src = std::fs::read_to_string("examples/logic_puzzles.spdr").unwrap();
    for (rec, _) in run(&src, 300, Rules::default()).records.iter().filter(|r| r.0.contains("\"kind\": \"coins\"")) {
        let t = strings(rec, "content");
        let num = |s: &str| -> Vec<i64> { s.split(|c: char| !c.is_ascii_digit()).filter_map(|x| x.parse().ok()).collect() };
        let (count, cents) = (num(&t[0])[0], num(&t[0])[1]);
        let mut found = vec![];
        for a in 1..count {
            for b in 1..count - a {
                let c = count - a - b;
                if a * 5 + b * 10 + c * 25 == cents {
                    found.push([a, b, c]);
                }
            }
        }
        assert_eq!(found, [[num(&t[1])[0], num(&t[1])[1], num(&t[1])[2]]], "{}", rec);
    }
}

const SHOP: &str = "seed 4
mix kind { easy: 50%, hard: 30%, rare: 20% }
bank names = [\"Ava\", \"Tom\", \"Raj\", \"Mia\", \"Leo\", \"Zoe\"]
node start {
  let a = rand(2, 60) let b = rand(2, 60) let who = pick(names)
  -> easy : 80%, hard : 18%, rare : 2%, odd : 5%
}
node easy { let kind = \"easy\" user \"{who} has {a} pens and buys {b} more pens at the shop on the way home. How many pens does {who} have now?\" assistant \"{a + b}\" -> out }
node hard { let kind = \"hard\" user \"{who} packs {a} boxes with {b} pens in each box before lunch. How many pens is that altogether?\" assistant \"{a * b}\" -> out }
node rare { let kind = \"rare\" user \"Share {a} pens and {b} pencils between 3 friends of {who}. How many are left over?\" assistant \"{a % 3} and {b % 3}\" -> out }
node odd { let kind = \"odd\" user \"Hello {a}\" assistant \"Hi\" -> out }
node out { tag kind = kind tag who = who }";

fn kinds(r: &Ran, part: Part) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    for (rec, _) in r.records.iter().filter(|x| x.1 == part) {
        *out.entry(strings(rec, "kind").remove(0)).or_insert(0) += 1;
    }
    out
}

#[test]
fn a_mix_is_exact() {
    let r = run(SHOP, 1003, Rules::default());
    let want = |e, h, x| BTreeMap::from([("easy".to_string(), e), ("hard".to_string(), h), ("rare".to_string(), x)]);
    assert_eq!(kinds(&r, Part::Train), want(501, 301, 201));
    assert!(r.summary.outside["\"odd\""] > 0);
    // And along the way, not just at the end.
    let start = Ran { records: r.records.into_iter().take(200).collect(), summary: Summary::default() };
    assert!(kinds(&start, Part::Train)["rare"] >= 30);

    // Not enough different samples of one kind: say which.
    let r = run(&SHOP.replace("rand(2, 60)", "rand(2, 4)"), 2000, Rules::default());
    assert!(matches!(r.summary.stopped, Stopped::Dry));
    assert!(r.summary.scarcest.is_some() && r.summary.missing.len() == 3, "{:?}", r.summary.missing);
    assert!(mistake("mix kind { a, b }\nnode start { user \"x\" assistant \"y\" }").contains("nothing sets the tag"));
    assert!(mistake("mix kind { a, a }\nnode start { user \"x\" assistant \"y\" tag kind = \"a\" }").contains("twice"));
}

#[test]
fn test_parts_share_no_question() {
    let questions = |r: &Ran, part| -> HashSet<String> { r.records.iter().filter(|x| x.1 == part).map(|x| strings(&x.0, "content")[0].clone()).collect() };
    // Few questions and several wordings of each answer, so repeats are common.
    let src = SHOP.replace("rand(2, 60)", "rand(2, 9)").replace("assistant \"", "assistant \"{pick([\"\", \"It is \", \"Answer: \"])}");
    let r = run(&src, 1000, Rules { test: 0.1, ..Rules::default() });
    assert_eq!(kinds(&r, Part::Test).values().sum::<u64>(), 100);
    assert_eq!(kinds(&r, Part::Test)["hard"], 30);
    let (train, test) = (questions(&r, Part::Train), questions(&r, Part::Test));
    assert!(train.len() < 900 && train.is_disjoint(&test));

    let r = run(SHOP, 1000, Rules { test: 0.3, test_by: Some("who".into()), ..Rules::default() });
    let who = |part| -> HashSet<String> { r.records.iter().filter(|x| x.1 == part).map(|x| strings(&x.0, "who")[0].clone()).collect() };
    assert!(who(Part::Train).is_disjoint(&who(Part::Test)) && who(Part::Train).len() + who(Part::Test).len() == 6);
}

#[test]
fn near_copies_are_found_exactly() {
    fn pieces(q: &str) -> HashSet<Vec<String>> {
        let mut words: Vec<String> = vec![];
        let mut open = false;
        for c in q.chars() {
            let part = c.is_alphanumeric() || c == '_';
            match words.last_mut() {
                Some(w) if part && open => w.push(c),
                _ if !c.is_whitespace() => words.push(c.into()),
                _ => {}
            }
            open = part;
        }
        words.windows(3).map(|w| w.to_vec()).collect()
    }
    let src = SHOP.replace("mix kind { easy: 50%, hard: 30%, rare: 20% }", "");
    let all = run(&src, 1500, Rules::default());
    for limit in [0.6, 0.7, 0.8] {
        // The filter must make the same choices as comparing every pair.
        let mut kept: Vec<HashSet<Vec<String>>> = vec![];
        let mut want = vec![];
        for (rec, _) in &all.records {
            let p = pieces(&strings(rec, "content")[0]);
            if kept.iter().all(|k| (k.intersection(&p).count() as f64 / k.union(&p).count().max(1) as f64) < limit) {
                kept.push(p);
                want.push(rec.clone());
            }
        }
        assert!(want.len() < 1500 || limit == 0.8);
        let got: Vec<String> = run(&src, want.len() as u64, Rules { similar: Some(limit), ..Rules::default() }).records.into_iter().map(|r| r.0).collect();
        assert!(got == want, "limit {}", limit);
    }
}

#[test]
fn filters_do_not_depend_on_threads() {
    let rules = || Rules { similar: Some(0.8), test: 0.2, ..Rules::default() };
    let one = |threads| try_run(SHOP, 800, threads, rules()).ok().unwrap().records;
    assert!(one(1) == one(7));
}

/// Runs the real program and gives back its exit code and what it said.
fn spider(args: &[&str]) -> (i32, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_spider")).current_dir(env!("CARGO_MANIFEST_DIR")).args(args).output().unwrap();
    (o.status.code().unwrap(), String::from_utf8_lossy(&o.stderr).into_owned())
}

#[test]
fn programs_blend_by_share() {
    let dir = std::env::temp_dir().join(format!("spider-blend-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let body = |net: &str, share: &str| format!("net {net}\nseed 4\n{share}\nnode start {{ user \"{net} {{rand(1, 100000)}}\" assistant \"ok\" }}\n");
    write("one.spdr", &body("one", ""));
    write("three.spdr", &body("three", "share 3"));
    let blend = |out: &str, threads: &str| {
        let file = format!("{out}.jsonl");
        let (code, said) = spider(&["run", &path(""), "-n", "400", "--test", "10%", "--threads", threads, "-o", &path(&file)]);
        assert_eq!(code, 0, "{}", said);
        let read = |p: String| std::fs::read_to_string(p).unwrap();
        (read(path(&file)), read(path(&format!("{out}.test.jsonl"))))
    };
    let (train, test) = blend("a", "1");
    let count = |t: &str, id: &str| t.lines().filter(|l| l.contains(&format!("\"id\": \"{id}-"))).count();
    assert_eq!((count(&train, "one"), count(&train, "three")), (90, 270));
    assert_eq!((count(&test, "one"), count(&test, "three")), (10, 30));
    // Shuffled together, not one program after the other.
    let first: String = train.lines().take(60).collect();
    assert!(first.contains("\"one-") && first.contains("\"three-"));
    assert_eq!((train, test), blend("b", "7"), "the number of threads changed the data");

    write("again.spdr", &body("one", ""));
    assert_eq!(spider(&["run", &path(""), "-n", "10", "-o", &path("c.jsonl")]).0, 2, "two nets with one name");
    write("again.spdr", "net pair\nnode start { user \"{rand(1, 99)}\" assistant \"a\" rejected \"b\" }\n");
    assert_eq!(spider(&["run", &path(""), "-n", "10", "-o", &path("c.jsonl")]).0, 2, "chats and pairs");
    write("again.spdr", "net few\nnode start { user \"{rand(1, 2)}\" assistant \"a\" }\n");
    assert_eq!(spider(&["run", &path(""), "-n", "300", "-o", &path("c.jsonl")]).0, 3, "not enough different samples");
    assert!(!dir.join("c.jsonl").exists(), "a failed blend must not leave a file");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn chatbot_programs_run() {
    for (folder, count) in [("chatbot", "700"), ("chatbot/pairs", "400")] {
        let out = std::env::temp_dir().join(format!("spider-chatbot-{}-{}.jsonl", std::process::id(), count));
        let (code, said) = spider(&["run", folder, "-n", count, "-o", out.to_str().unwrap()]);
        assert_eq!(code, 0, "{}", said);
        assert_eq!(std::fs::read_to_string(&out).unwrap().lines().count().to_string(), count);
        std::fs::remove_file(&out).unwrap();
    }
}
