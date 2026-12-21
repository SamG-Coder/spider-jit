# Spider

A programming language whose programs generate training data for language models (chats, tool-use
traces, preference pairs). It is meant to be written by an AI.

A program is a tangle of nodes that jump to one another in any order. Spider compiles that tangle,
and the small neural net that steers it, straight to x86-64 machine code. There is no interpreter,
and no dependency beyond Rust itself.

Data comes from code only. Programs have no way to read files, reach a network or call a model,
so every answer in the data is one the program worked out.

## Try it

```powershell
cargo build --release
```

```powershell
.\target\release\spider.exe run examples\shop_math.spdr -n 1000 -o out\shop.jsonl
```

| Command | |
|---|---|
| `spider run FILE -n N -o OUT.jsonl` | make N different samples |
| `spider run FOLDER -n N -o OUT.jsonl` | blend all programs of a folder into one shuffled dataset |
| `spider check FILE [--json]` | find mistakes without running |
| `spider show FILE` | see how often each link is taken |
| `spider guide` | print the language guide |

To have an AI write programs, give it the output of `spider guide` ([GUIDE.md](GUIDE.md)) and let it
run `spider check --json` and `spider run --json`.

## What it can do

- **Code questions that are always right.** A `mirror` block runs and writes itself down as Python or
  JavaScript, with its true output, every step, and a believable wrong answer from one small slip.
- **Puzzles with exactly one answer.** `solve` searches every possibility, so ambiguous puzzles never
  get out.
- **Exact mixes.** `mix kind { easy: 50%, hard: 50% }` is met to the sample.
- **Clean test sets.** `--test 10%` never puts one question in both files, and `--similar 80%` drops
  near-copies.
- **A net that learns** which paths lead to good samples, compiled into the program.

## Examples

| | |
|---|---|
| [shop_math.spdr](examples/shop_math.spdr) | word problems with worked answers; a neural layer learns which stories can work |
| [tool_calls.spdr](examples/tool_calls.spdr) | multi-turn tool use with failures and retries |
| [predict_output.spdr](examples/predict_output.spdr) | "what does this print?" in Python and JavaScript, using mirrors |
| [logic_puzzles.spdr](examples/logic_puzzles.spdr) | digit, age and coin puzzles with one answer each, using `solve` |
| [code_trace.spdr](examples/code_trace.spdr) | the same kind of question with the code written out by hand |

## A chatbot dataset

[chatbot](chatbot) holds 14 programs, one per skill of a chat assistant, and [chatbot/pairs](chatbot/pairs)
five more that write better-and-worse answer pairs:

```
spider run chatbot -n 50000 --test 5% -o out/chatbot/chat.jsonl
spider run chatbot/pairs -n 10000 --test 5% -o out/chatbot/pairs.jsonl
```

| Skill | Programs |
|---|---|
| using what was said earlier in the chat | memory |
| maths, dates and logic, with the working | reasoning, dates, puzzles |
| saying "I can't know that" and correcting false claims | honesty, facts |
| calling tools and following a policy | home_tools, support |
| finding bugs, writing and tracing code | code_help |
| tables, lists, letters and exact formats | data_reading, text_tasks |
| obeying the system message, teaching without giving the answer away | system_rules, tutor |
| small talk | small_talk |
| pairs: standing firm, being direct, right working, asked-for form, honest limits | stand_firm, to_the_point, working_right, as_asked, honest_limits |

The answers are worked out by the programs, so they are right by construction. The wording comes from
templates: good for teaching behaviour, not a replacement for data in people's own words.

## How a run works

1. **Check.** Types and names are resolved. Since code can jump anywhere, the checker follows
   every path to make sure no variable is read before it is set.
2. **First compile.** Nodes become blocks of machine code and links become jumps. Every fork also
   gets generated code for the gradient of its choice.
3. **Practice** (`learn N`). The net runs its own code N times and shifts its weights towards
   choices that end in accepted, rewarded samples (REINFORCE with Adam and an entropy term).
4. **Second compile.** Learned weights are written into the code as constants, and everything only
   practice needed is gone.
5. **Generate.** All cores run pulses. The output depends only on the program and the seed, not on
   the number of threads.

## Source

| | |
|---|---|
| `src/lexer.rs`, `src/parser.rs`, `src/ast.rs` | text to syntax tree |
| `src/check.rs`, `src/ir.rs`, `src/fold.rs` | types, path checks, constant folding |
| `src/mirror.rs` | Spider code to Python and JavaScript source |
| `src/x64.rs`, `src/jit.rs` | machine code encoder and compiler, including gradients |
| `src/runtime.rs` | text, lists and randomness that generated code calls |
| `src/learn.rs`, `src/run.rs`, `src/output.rs` | practice, parallel generation, JSON |
| `src/clean.rs` | mixes, near-copies, test parts |

```powershell
cargo test --release
```

The tests compare generated code with separately computed answers for thousands of random
expressions, compare generated gradients with measured ones, and feed thousands of damaged
programs through the whole pipeline. If Python and Node are installed, mirrored code is run for real
and must print what Spider said it would.

## Limits

- x86-64 only. Tested on Windows and Linux; the macOS memory code is written but untested.
- One pulse may use 64 MB and 20 million steps. Lists cannot hold lists.

## Licence

[MIT](LICENSE)
