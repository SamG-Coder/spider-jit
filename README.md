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
| `spider check FILE [--json]` | find mistakes without running |
| `spider show FILE` | see how often each link is taken |
| `spider guide` | print the language guide |

To have an AI write programs, give it the output of `spider guide` ([GUIDE.md](GUIDE.md)) and let it
run `spider check --json` and `spider run --json`.

## Examples

| | |
|---|---|
| [shop_math.spdr](examples/shop_math.spdr) | word problems with worked answers; a neural layer learns which stories can work |
| [tool_calls.spdr](examples/tool_calls.spdr) | multi-turn tool use with failures and retries |
| [code_trace.spdr](examples/code_trace.spdr) | "what does this print?" with a right and a believable wrong answer |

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
| `src/x64.rs`, `src/jit.rs` | machine code encoder and compiler, including gradients |
| `src/runtime.rs` | text, lists and randomness that generated code calls |
| `src/learn.rs`, `src/run.rs`, `src/output.rs` | practice, parallel generation, JSON |

```powershell
cargo test --release
```

The tests compare generated code with separately computed answers for thousands of random
expressions, compare generated gradients with measured ones, and feed thousands of damaged
programs through the whole pipeline.

## Limits

- x86-64 only. Built and tested on Windows; the Linux and macOS memory code is written but untested.
- One pulse may use 64 MB and 20 million steps. Lists cannot hold lists.

## Licence

[MIT](LICENSE)
