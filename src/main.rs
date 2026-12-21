//! Command line.

use spider::clean::{portions, steady, Part, Rules};
use spider::diag::{Diag, Pos};
use spider::output::{json_str, Format};
use spider::run::{on_big_stack, Engine, Fault, Options, Stopped, Summary, Tally, Trouble, MAX_KINDS};
use std::io::{BufWriter, Write};
use std::process::ExitCode;

const GUIDE: &str = include_str!("../GUIDE.md");

const USAGE: &str = "\
spider: a native, JIT-compiled neural-net language whose programs generate LLM data

  spider run FILE [-n COUNT] [-o OUT.jsonl] [options]   make samples (one JSON record per line)
  spider check FILE [--json]                            find mistakes without running
  spider show FILE [--seed N] [--code OUT.bin]          show how often each link is taken
  spider run A B DIR -n COUNT -o OUT.jsonl              blend several programs (or a folder of them)
  spider guide                                          print the language guide (give this to an AI)

options for run:
  -n, --count N        samples to make (default 10)
  -o, --out FILE       write here instead of to standard output
  --seed N             overrides the program's own `seed`
  --format F           chat, completion or preference (default: chat, or preference if the
                       program writes `rejected` answers)
  --bare               leave out each record's id and meta
  --allow-duplicates   keep samples that are exact repeats
  --similar 80%        also drop a sample whose question overlaps an earlier one this much
  --test 10%           put this share in OUT.test.jsonl; no question is ever in both files
  --test-by TAG        instead keep each value of this tag wholly in one file
  --threads N          default: all cores; does not change the output
  --json               print the summary as JSON

exit codes: 0 fine, 1 mistakes in the program, 2 wrong command, 3 the program failed while running";

#[derive(Clone)]
struct Args {
    file: String,
    more: Vec<String>,
    count: u64,
    out: Option<String>,
    seed: Option<u64>,
    format: Option<Format>,
    bare: bool,
    rules: Rules,
    threads: usize,
    json: bool,
    code: Option<String>,
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut a = Args {
        file: String::new(),
        more: vec![],
        count: 10,
        out: None,
        seed: None,
        format: None,
        bare: false,
        rules: Rules::default(),
        threads: cores,
        json: false,
        code: None,
    };
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut value = || it.next().cloned().ok_or(format!("{} needs a value", arg));
        let number = |s: String| s.parse::<u64>().map_err(|_| format!("{} needs a whole number, not `{}`", arg, s));
        let share = |s: String| {
            let n = s.strip_suffix('%').map(|p| p.parse::<f64>().map(|x| x / 100.0)).unwrap_or_else(|| s.parse::<f64>());
            n.ok().filter(|x| *x > 0.0 && *x < 1.0).ok_or(format!("{} needs a share such as 10%, not `{}`", arg, s))
        };
        match arg.as_str() {
            "-n" | "--count" => a.count = number(value()?)?,
            "-o" | "--out" => a.out = Some(value()?),
            "--seed" => a.seed = Some(number(value()?)?),
            "--threads" => a.threads = number(value()?)?.clamp(1, 256) as usize,
            "--format" => {
                a.format = Some(match value()?.as_str() {
                    "chat" => Format::Chat,
                    "completion" => Format::Completion,
                    "preference" => Format::Preference,
                    f => return Err(format!("unknown format `{}`; use chat, completion or preference", f)),
                })
            }
            "--code" => a.code = Some(value()?),
            "--bare" => a.bare = true,
            "--allow-duplicates" => a.rules.duplicates = true,
            "--similar" => a.rules.similar = Some(share(value()?)?),
            "--test" => a.rules.test = share(value()?)?,
            "--test-by" => a.rules.test_by = Some(value()?),
            "--json" => a.json = true,
            s if s.starts_with('-') => return Err(format!("unknown option `{}`", s)),
            s if a.file.is_empty() => a.file = s.into(),
            s => a.more.push(s.into()),
        }
    }
    if a.file.is_empty() {
        return Err("which program? give a .spdr file".into());
    }
    if a.rules.test > 0.0 && a.out.is_none() {
        return Err("--test makes two files, so it needs -o".into());
    }
    if a.rules.test_by.is_some() && a.rules.test == 0.0 {
        return Err("--test-by goes with --test, for example --test 10%".into());
    }
    Ok(a)
}

fn main() -> ExitCode {
    ExitCode::from(on_big_stack(real_main))
}

fn real_main() -> u8 {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        println!("{}", USAGE);
        return 2;
    };
    match cmd.as_str() {
        "guide" => {
            print!("{}", GUIDE);
            return 0;
        }
        "help" | "--help" | "-h" => {
            println!("{}", USAGE);
            return 0;
        }
        "--version" | "-V" => {
            println!("spider {}", env!("CARGO_PKG_VERSION"));
            return 0;
        }
        "run" | "check" | "show" => {}
        _ => {
            eprintln!("spider: unknown command `{}`\n\n{}", cmd, USAGE);
            return 2;
        }
    }
    let a = match parse_args(&args[1..]) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("spider: {}", e);
            return 2;
        }
    };
    let files = match programs(&a) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("spider: {}", e);
            return 2;
        }
    };
    if let [file] = files.as_slice() {
        let a = Args { file: file.clone(), ..a };
        return match (load(&a), cmd.as_str()) {
            (Err(code), _) => code,
            (Ok((src, module)), "check") => {
                report(&a, &src, &module.warnings, true);
                0
            }
            (Ok((src, module)), cmd) => match prepare(&a, &src, module) {
                Err(code) => code,
                Ok(engine) if cmd == "show" => show(&a, &src, &engine),
                Ok(engine) => run(&a, &src, &engine),
            },
        };
    }
    match cmd.as_str() {
        "check" => files.into_iter().fold(0, |worst, file| {
            let a = Args { file, ..a.clone() };
            worst.max(match load(&a) {
                Err(code) => code,
                Ok((src, module)) => {
                    report(&a, &src, &module.warnings, true);
                    0
                }
            })
        }),
        "show" => {
            eprintln!("spider: show takes one program");
            2
        }
        _ => blend(&a, files),
    }
}

/// The programs named on the command line, with folders opened up.
fn programs(a: &Args) -> Result<Vec<String>, String> {
    let mut out = vec![];
    for f in std::iter::once(&a.file).chain(&a.more) {
        if !std::path::Path::new(f).is_dir() {
            out.push(f.clone());
            continue;
        }
        let list = std::fs::read_dir(f).map_err(|e| format!("cannot read {}: {}", f, e))?;
        let mut inside: Vec<String> = list
            .filter_map(|x| x.ok().map(|x| x.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "spdr"))
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        if inside.is_empty() {
            return Err(format!("there are no .spdr files in {}", f));
        }
        inside.sort();
        out.extend(inside);
    }
    Ok(out)
}

fn load(a: &Args) -> Result<(String, spider::ir::Module), u8> {
    let src = match std::fs::read_to_string(&a.file) {
        Ok(s) => s.replace("\r\n", "\n"),
        Err(e) => {
            eprintln!("spider: cannot read {}: {}", a.file, e);
            return Err(2);
        }
    };
    match spider::compile_source(&src) {
        Ok(m) => Ok((src, m)),
        Err(ds) => {
            report(a, &src, &ds, false);
            Err(1)
        }
    }
}

fn prepare(a: &Args, src: &str, module: spider::ir::Module) -> Result<Engine, u8> {
    if !a.json {
        for w in &module.warnings {
            eprint!("{}", w.render(&a.file, src));
        }
    }
    let seed = a.seed.or(module.seed).unwrap_or(0);
    Engine::new(module, seed).map_err(|t| {
        match t {
            Trouble::Compile(e) => eprintln!("spider: {}", e),
            Trouble::Fault(f) => fault(a, src, &f),
        }
        3
    })
}

/// Runs several programs and shuffles what they make into one dataset. The order depends only
/// on the programs and their seeds.
fn blend(a: &Args, files: Vec<String>) -> u8 {
    let Some(out) = &a.out else {
        eprintln!("spider: blending programs needs -o");
        return 2;
    };
    let mut all = vec![];
    for file in files {
        let a = Args { file, ..a.clone() };
        match load(&a) {
            Ok((src, module)) => all.push((a, src, module)),
            Err(code) => return code,
        }
    }
    let names: Vec<String> = all.iter().map(|x| x.2.name.clone()).collect();
    if let Some(n) = names.iter().enumerate().find(|(i, n)| names[..*i].contains(n)) {
        eprintln!("spider: two of these programs are both called `net {}`", n.1);
        return 2;
    }
    if a.format.is_none() && all.iter().any(|x| x.2.preference != all[0].2.preference) {
        eprintln!("spider: some of these programs make preference pairs and some make chats; run them separately");
        return 2;
    }
    let shares: Vec<f64> = all.iter().map(|x| x.2.share).collect();
    let mut lines: Vec<(u64, Part, String)> = vec![];
    let mut said = vec![];
    for ((a, src, module), count) in all.into_iter().zip(portions(a.count, &shares)) {
        let default = if module.preference { Format::Preference } else { Format::Chat };
        let e = match prepare(&a, &src, module) {
            Ok(e) => e,
            Err(code) => return code,
        };
        let label = format!("{}-", e.module.name);
        let o = Options { count, threads: a.threads, format: a.format.unwrap_or(default), rules: a.rules.clone(), label, bare: a.bare };
        let first = lines.len();
        let s = e
            .generate(&o, &mut |line, part| {
                let key = steady(line, (lines.len() - first) as u64);
                lines.push((key, part, line.to_string()));
                Ok(())
            })
            .expect("keeping lines in memory cannot fail");
        if a.json {
            said.push(format!("{}: {}", json_str(&e.module.name), summary_json(&e, &s)));
        } else if matches!(s.stopped, Stopped::Done) {
            if first == 0 {
                eprintln!("{:<18} {:>9} {:>9} {:>11} {:>11}", "program", "samples", "wordings", "commonest", "duplicates");
            }
            eprintln!("{:<18} {:>9} {:>9} {:>11} {:>11}", e.module.name, s.samples, s.wordings, percent(s.top_wording, s.samples), s.duplicates);
        } else {
            summary_text(&a, &e, &s);
        }
        if !matches!(s.stopped, Stopped::Done) {
            if let (Stopped::Fault(f), false) = (&s.stopped, a.json) {
                fault(&a, &src, f);
            } else if a.json {
                println!("{{\"ok\": false, \"programs\": {{{}}}}}", said.join(", "));
            }
            eprintln!("spider: nothing was written, because {} did not finish", a.file);
            return 3;
        }
    }
    lines.sort_by(|x, y| x.0.cmp(&y.0).then_with(|| x.2.cmp(&y.2)));
    let write = |path: &str, part: Part| -> std::io::Result<usize> {
        let mut w = BufWriter::with_capacity(1 << 20, create(path)?);
        let mut n = 0;
        for l in lines.iter().filter(|l| l.1 == part) {
            writeln!(w, "{}", l.2)?;
            n += 1;
        }
        w.flush()?;
        Ok(n)
    };
    let mut parts = vec![(out.clone(), Part::Train)];
    if a.rules.test > 0.0 {
        parts.push((test_path(out), Part::Test));
    }
    for (path, part) in parts {
        match write(&path, part) {
            Ok(n) if !a.json => eprintln!("{} samples -> {}", n, path),
            Ok(_) => {}
            Err(err) => {
                eprintln!("spider: cannot write {}: {}", path, err);
                return 3;
            }
        }
    }
    if a.json {
        println!("{{\"ok\": true, \"programs\": {{{}}}}}", said.join(", "));
    }
    0
}

const MOST_SHOWN: usize = 12;

fn report(a: &Args, src: &str, ds: &[Diag], ok: bool) {
    if a.json {
        let all: Vec<String> = ds.iter().map(|d| d.json()).collect();
        println!("{{\"ok\": {}, \"problems\": [{}]}}", ok, all.join(", "));
    } else {
        // One mistake can cause dozens more; the first ones are the ones to fix.
        for d in ds.iter().take(MOST_SHOWN) {
            eprint!("{}", d.render(&a.file, src));
        }
        if ds.len() > MOST_SHOWN {
            eprintln!("... and {} more, which may go away once these are fixed", ds.len() - MOST_SHOWN);
        }
        if ok {
            println!("{}: no mistakes found", a.file);
        }
    }
}

fn fault_diag(f: &Fault) -> Diag {
    let when = if f.practice { "practice pulse" } else { "pulse" };
    let d = Diag::error(Pos { line: f.line, col: 1 }, format!("{} ({} {})", f.why, when, f.pulse));
    if f.why == "division by zero" {
        return d.hint("rule it out first, for example with `require b != 0`");
    }
    d
}

fn fault(a: &Args, src: &str, f: &Fault) {
    let d = fault_diag(f);
    if a.json {
        println!("{{\"ok\": false, \"problems\": [{}]}}", d.json());
    } else if f.line == 0 {
        eprintln!("{}: error: {}", a.file, d.msg);
    } else {
        // The column is not known here, so point at the start of the code on that line.
        let col = src.lines().nth(f.line as usize - 1).map_or(1, |l| l.len() - l.trim_start().len() + 1);
        eprint!("{}", Diag { pos: Pos { line: f.line, col: col as u32 }, ..d }.render(&a.file, src));
    }
}

fn percent(part: u64, whole: u64) -> String {
    format!("{:.1}%", 100.0 * part as f64 / whole.max(1) as f64)
}

fn time(s: f64) -> String {
    if s < 1.0 {
        format!("{:.1} ms", s * 1e3)
    } else {
        format!("{:.2} s", s)
    }
}

fn tally_lines(t: &Tally) -> Vec<(String, String)> {
    t.tags
        .iter()
        .map(|(name, kinds)| {
            let total: u64 = kinds.values().sum();
            let line = if kinds.len() > MAX_KINDS {
                format!("more than {} different values", MAX_KINDS)
            } else {
                let mut k: Vec<_> = kinds.iter().collect();
                let numeric = k.iter().all(|x| x.0.parse::<f64>().is_ok());
                if numeric {
                    k.sort_by(|x, y| x.0.parse::<f64>().unwrap().total_cmp(&y.0.parse::<f64>().unwrap()));
                } else {
                    k.sort_by(|x, y| y.1.cmp(x.1).then(x.0.cmp(y.0)));
                }
                k.iter().map(|(v, n)| format!("{} {}", v.trim_matches('"'), percent(**n, total))).collect::<Vec<_>>().join(", ")
            };
            (name.clone(), line)
        })
        .collect()
}

fn net_line(e: &Engine) -> String {
    let m = &e.module;
    format!(
        "{} nodes, {} links, {} neurons, {} weights -> {:.1} KB of machine code in {}",
        m.nodes.len(),
        m.links.len(),
        m.neurons.len(),
        m.weights.len(),
        e.code.size() as f64 / 1024.0,
        time(e.compile_seconds)
    )
}

fn learn_line(e: &Engine) -> Option<String> {
    let l = e.learned.as_ref()?;
    Some(format!(
        "{} practice pulses in {}: accepted {:.1}% -> {:.1}%, reward {:.3} -> {:.3}",
        l.pulses,
        time(l.seconds),
        100.0 * l.before.accept_rate(),
        100.0 * l.after.accept_rate(),
        l.before.mean_reward(),
        l.after.mean_reward()
    ))
}

fn run(a: &Args, src: &str, e: &Engine) -> u8 {
    let default = if e.module.preference { Format::Preference } else { Format::Chat };
    let o = Options {
        count: a.count,
        threads: a.threads,
        format: a.format.unwrap_or(default),
        rules: a.rules.clone(),
        label: String::new(),
        bare: a.bare,
    };
    if a.json && a.out.is_none() {
        eprintln!("spider: --json prints the summary to standard output, so send the samples to a file with -o");
        return 2;
    }
    let sink: Box<dyn Write> = match &a.out {
        None => Box::new(std::io::stdout().lock()),
        Some(path) => match create(path) {
            Ok(f) => Box::new(f),
            Err(err) => {
                eprintln!("spider: cannot write {}: {}", path, err);
                return 2;
            }
        },
    };
    let mut w = BufWriter::with_capacity(1 << 20, sink);
    let mut test = match a.out.as_ref().filter(|_| a.rules.test > 0.0).map(|p| test_path(p)) {
        None => None,
        Some(path) => match create(&path) {
            Ok(f) => Some(BufWriter::with_capacity(1 << 20, f)),
            Err(err) => {
                eprintln!("spider: cannot write {}: {}", path, err);
                return 2;
            }
        },
    };
    let made = e.generate(&o, &mut |line, part| match (&mut test, part) {
        (Some(t), Part::Test) => writeln!(t, "{}", line),
        _ => writeln!(w, "{}", line),
    });
    let done = made.and_then(|s| {
        w.flush()?;
        test.as_mut().map_or(Ok(()), |t| t.flush())?;
        Ok(s)
    });
    let s = match done {
        Ok(s) => s,
        // The reader went away, as with `| head`.
        Err(err) if err.kind() == std::io::ErrorKind::BrokenPipe => return 0,
        Err(err) => {
            eprintln!("spider: writing failed: {}", err);
            return 3;
        }
    };
    if a.json {
        println!("{}", summary_json(e, &s));
    } else {
        summary_text(a, e, &s);
    }
    match &s.stopped {
        Stopped::Done => 0,
        Stopped::Dry => 3,
        Stopped::Fault(f) => {
            if !a.json {
                fault(a, src, f);
            }
            3
        }
    }
}

/// data.jsonl -> data.test.jsonl
fn test_path(path: &str) -> String {
    let p = std::path::Path::new(path);
    let ext = p.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
    p.with_extension("").to_string_lossy().into_owned() + ".test" + &ext
}

/// Opens a file for writing, making its folder if need be.
fn create(path: &str) -> std::io::Result<std::fs::File> {
    if let Some(dir) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::File::create(path)
}

fn dry_reason(s: &Summary) -> String {
    let start = "nothing new in the last 200000 pulses; ";
    let short = if s.missing.is_empty() { String::new() } else { format!(" (so far: {})", s.missing.join(", ")) };
    let worst = s.rejected_at.iter().max_by_key(|x| x.1);
    let odd = s.outside.iter().max_by_key(|x| x.1);
    let (outside, rejected) = (s.outside.values().sum::<u64>(), worst.map_or(0, |w| *w.1));
    let most = outside.max(rejected).max(s.duplicates).max(s.similar).max(s.surplus);
    let why = if most == s.surplus && most > 0 {
        match &s.scarcest {
            Some(k) => format!("no more different `{}` samples turn up, and the mix needs them", k),
            None => "one part is full and nothing new turns up for the other".into(),
        }
    } else if most == outside && most > 0 {
        let kind = odd.unwrap().0;
        let kind = if kind.is_empty() { "samples without its tag".into() } else { format!("`{}`, which it does not list", kind.trim_matches('"')) };
        format!("the mix turned away {}", kind)
    } else if most == rejected && most > 0 {
        format!("line {} rejects {} of them", worst.unwrap().0, percent(rejected, s.pulses))
    } else if most == s.similar && most > 0 {
        "whatever it makes is too similar to an earlier sample, so add variety or raise --similar".into()
    } else {
        "the program seems to have no more different samples to give".into()
    };
    format!("{}{}{}", start, why, short)
}

fn summary_text(a: &Args, e: &Engine, s: &Summary) {
    eprintln!("{} (seed {})", e.module.name, e.seed);
    eprintln!("  compiled  {}", net_line(e));
    if let Some(l) = learn_line(e) {
        eprintln!("  learned   {}", l);
        let before = tally_lines(&e.learned.as_ref().unwrap().before.tags);
        for (name, line) in before {
            eprintln!("            {} before: {}", name, line);
        }
    }
    eprintln!(
        "  made      {} samples in {} ({:.0}/s), {} rejected, {} duplicates{}{}{}",
        s.samples,
        time(s.seconds),
        s.samples as f64 / s.seconds.max(1e-9),
        s.rejected,
        s.duplicates,
        if s.similar > 0 { format!(", {} near-copies", s.similar) } else { String::new() },
        if s.surplus > 0 { format!(", {} over their share", s.surplus) } else { String::new() },
        a.out.as_ref().filter(|_| a.more.is_empty() && a.file.ends_with(".spdr")).map(|p| format!(" -> {}", p)).unwrap_or_default()
    );
    for (line, n) in &s.rejected_at {
        eprintln!("            line {} rejected {} of pulses", line, percent(*n, s.pulses));
    }
    if let (Some(path), true) = (&a.out, a.rules.test > 0.0) {
        eprintln!("  test      {} of them -> {}", s.test, test_path(path));
    }
    if s.samples >= 100 {
        eprintln!("  wording   {} different questions once numbers are blanked; the commonest is {}", s.wordings, percent(s.top_wording, s.samples));
    }
    for (name, line) in tally_lines(&s.tags) {
        eprintln!("  tag       {}: {}", name, line);
    }
    if let Stopped::Dry = s.stopped {
        eprintln!("  stopped   {}", dry_reason(s));
    }
}

fn tally_json(t: &Tally) -> String {
    let tags: Vec<String> = t
        .tags
        .iter()
        .map(|(n, kinds)| {
            if kinds.len() > MAX_KINDS {
                return format!("{}: null", json_str(n));
            }
            let k: Vec<String> = kinds.iter().map(|(v, c)| format!("{}: {}", json_str(v.trim_matches('"')), c)).collect();
            format!("{}: {{{}}}", json_str(n), k.join(", "))
        })
        .collect();
    format!("{{{}}}", tags.join(", "))
}

fn summary_json(e: &Engine, s: &Summary) -> String {
    let rejected: Vec<String> = s.rejected_at.iter().map(|(l, n)| format!("\"{}\": {}", l, n)).collect();
    let learned = match &e.learned {
        None => "null".into(),
        Some(l) => format!(
            "{{\"pulses\": {}, \"accepted_before\": {:.4}, \"accepted_after\": {:.4}, \"reward_before\": {:.4}, \"reward_after\": {:.4}, \"tags_before\": {}}}",
            l.pulses,
            l.before.accept_rate(),
            l.after.accept_rate(),
            l.before.mean_reward(),
            l.after.mean_reward(),
            tally_json(&l.before.tags)
        ),
    };
    let problem = match &s.stopped {
        Stopped::Done => "[]".into(),
        Stopped::Dry => format!("[{}]", Diag::error(Pos::default(), dry_reason(s)).json()),
        Stopped::Fault(f) => format!("[{}]", fault_diag(f).json()),
    };
    format!(
        "{{\"ok\": {}, \"problems\": {}, \"samples\": {}, \"pulses\": {}, \"rejected\": {}, \"rejected_by_line\": {{{}}}, \"duplicates\": {}, \"near_copies\": {}, \"over_share\": {}, \"outside_mix\": {}, \"test\": {}, \"wordings\": {}, \"commonest_wording\": {:.4}, \"missing\": [{}], \"seconds\": {:.4}, \"learned\": {}, \"tags\": {}}}",
        matches!(s.stopped, Stopped::Done),
        problem,
        s.samples,
        s.pulses,
        s.rejected,
        rejected.join(", "),
        s.duplicates,
        s.similar,
        s.surplus,
        s.outside.values().sum::<u64>(),
        s.test,
        s.wordings,
        s.top_wording as f64 / s.samples.max(1) as f64,
        s.missing.iter().map(|m| json_str(m)).collect::<Vec<_>>().join(", "),
        s.seconds,
        learned,
        tally_json(&s.tags)
    )
}

fn show(a: &Args, src: &str, e: &Engine) -> u8 {
    const PULSES: u64 = 20_000;
    let (hits, ok) = match e.traffic(PULSES) {
        Ok(t) => t,
        Err(f) => {
            fault(a, src, &f);
            return 3;
        }
    };
    if let Some(path) = &a.code {
        if let Err(err) = std::fs::write(path, e.code.bytes()) {
            eprintln!("spider: cannot write {}: {}", path, err);
            return 2;
        }
    }
    let m = &e.module;
    println!("{}: {}", m.name, net_line(e));
    if let Some(l) = learn_line(e) {
        println!("learned: {}", l);
    }
    println!("accepted: {} of {} pulses\n", percent(ok, PULSES), PULSES);
    for (i, n) in m.nodes.iter().enumerate().filter(|n| n.1.reached) {
        println!("{}", n.name);
        let out: Vec<usize> = (0..m.links.len()).filter(|l| m.links[*l].0 == i).collect();
        let total: u64 = out.iter().map(|l| hits[*l]).sum();
        for l in out {
            let to = m.links[l].1.map_or("end", |t| m.nodes[t].name.as_str());
            println!("  -> {:<20} {:>6}  {}", to, percent(hits[l], total), "#".repeat((hits[l] * 40 / total.max(1)) as usize));
        }
    }
    0
}
