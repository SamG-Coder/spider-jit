# Spider language guide

Spider programs make training data for language models: chats, tool-use traces and
preference pairs. You write a tangle of nodes that jump to one another. Spider compiles it to
machine code, lets the net practise on itself, compiles it again with what it learned built in,
and runs it to produce samples.

Everything in a sample comes from code. There is no file access, no network and no model call.
So **compute answers, never write them from memory**: draw random values, work out the truth
from them, then write the text around it.

## A whole program

```spider
net sums
seed 1

node start {
  let a = rand(10, 99)
  let b = rand(10, 99)
  -> plus : 60%, minus : 40%
}
node plus {
  user "What is {a} + {b}?"
  assistant "{a + b}"
  tag kind = "plus"
}
node minus {
  require a > b
  user "What is {a} - {b}?"
  assistant "{a - b}"
  tag kind = "minus"
}
```

    spider check sums.spdr                     find mistakes (add --json for machine-readable)
    spider run sums.spdr -n 1000 -o out.jsonl  make 1000 different samples
    spider show sums.spdr                      see how often each link is taken

One run through the net is a *pulse*. It begins at `node start` and ends when a node finishes
without jumping, or at `-> end`. Each accepted pulse is one record:

    {"id": "1-0", "messages": [{"role": "user", ...}, {"role": "assistant", ...}], "meta": {"kind": "plus"}}

A record that repeats an earlier one word for word is dropped, so `-n 1000` means 1000 different
ones (tags and ids do not count as a difference).

## Outside nodes

Order never matters: anything may refer to anything declared later. `#` starts a comment.

| Declaration | Meaning |
|---|---|
| `net name` | names the program |
| `seed 42` | same seed, same data |
| `learn 50000` | practise for this many pulses first (see Learning) |
| `mix kind { easy: 60%, hard: 40% }` | exact shares of the finished data (see Exact shares) |
| `share 3` | this program's weight when several are blended (see Many programs); 1 if left out |
| `const MAX = 10` | a fixed value |
| `bank names = ["Ava", "Tom"]` | a fixed list |
| `bank goods(name, price) = [("mug", 5), ("lamp", 20)]` | a table; `let g = pick(goods)` then `g.name`, `g.price` |
| `fn double(x: int) -> int { return x * 2 }` | a function; may loop and call itself |
| `tool find(city: text, days: int) "What it does"` | a tool the assistant can call |
| `neuron n = sigmoid(~(a, b))`, `layer h[8] = tanh(~(a, b))` | see Learning |
| `node name { ... }` | a block of code to jump to |
| `a -> b : 70%, c : 30%` | links taken when node `a` reaches its end |

## Inside nodes

| Statement | Meaning |
|---|---|
| `let x = 5` | set a variable; every node reached afterwards can read it |
| `x = 6`, `x += 1`, `-=`, `*=` | change a variable that is already set |
| `if c { } elif d { } else { }`, `while c { }` | |
| `for i in 0..5 { }`, `for i in 1..=5 { }`, `for x in list { }` | `..` leaves out the end, `..=` includes it; `break`, `continue` |
| `-> a : 60%, b : 40%` | jump now, from anywhere, even out of a loop |
| `require c` | throw this pulse away unless `c` is true |
| `system "..."`, `user "..."`, `assistant "..."` | write a message |
| `call find(city: c, days: 3)` then `result "..."` | the assistant calls a declared tool, then the tool answers |
| `rejected "..."` | a worse final answer; the program then makes preference pairs |
| `tag kind = "easy"` | goes in the record's `meta` and in the run summary |
| `mirror python (code: c, out: o) { }` | code that runs and writes itself down (see Code questions) |
| `solve n: a in 1..=9 where a * 2 == 6` | search every possibility (see Puzzles) |
| `reward x` | what practice should seek (see Learning) |

A variable keeps one type. It must be set on every path that leads to where it is read; the
checker tells you when some path misses it. Variables live for the whole pulse, and going round
a loop of nodes keeps their values.

## Links

    -> done when left == 0, more when left > 0 : 60%, extra when left > 0 : 40%

`when` closes a link. Among the open ones, `: 60%` gives relative shares (they need not add up
to 100). With no share, links are equally likely. `: value` instead gives log-odds. If no link
is open the program stops with an error. Links may point backwards: retries and "add one more
step" loops are the normal way to build long samples.

## Types and expressions

`int` (64-bit, overflow is an error), `real`, `bool`, `text`, and lists `[int]`, `[real]`,
`[bool]`, `[text]`. No lists of lists. An empty list is written `[int]`, `[text]` and so on.

- `+ - * / // % **`: `/` always gives a real, `//` and `%` round down like Python's.
- `== != < <= > >=`, `and or not`, `x in list`, `part in text`. No chained comparisons.
- `if c then a else b` as a value; also `if c then a elif d then b else e`.
- `xs[0]`, `text[0]`; `a + b` joins two texts or two lists.
- Text: `"{expr}"` puts in any value. `{x:.2}` two decimals, `{n:,}` commas, `{x:,.2}` both,
  `{m:02}` zero-padded. Write `{{` and `}}` for braces. `r"..."` turns off `{}` and escapes.
  `"""` blocks span lines and drop their shared indentation. Only double quotes.
- Reals print with up to 12 digits and no trailing zeros. For money, count in cents or use `:.2`.

## Built-in functions

- Random: `rand(lo, hi)` both ends included, `uniform(lo, hi)`, `normal(mean, sd)`, `chance(p)`,
  `pick(list)`, `pick_weighted(list, weights)`, `sample(list, n)` without repeats, `shuffle(list)`.
- Numbers: `abs min max gcd lcm floor ceil round(x) round(x, digits) sqrt exp log sin cos tanh
  sigmoid relu int(x) real(x)`. `round(2.5)` is 3.
- Text: `len upper lower capitalize title trim replace(t, from, to) contains starts_with ends_with
  find(t, part) split(t, sep) join(list, sep) repeat(t, n) reverse slice(t, from, to) text(x)`.
  `split(t, "")` gives letters.
- Wording: `words(21)` twenty-one, `ordinal(3)` 3rd, `plural(n, "box")` box or boxes,
  `plural(n, "child", "children")`, `an("apple")` an apple.
- JSON: `json(x)` turns a value or list into JSON, quoting text. For an object:
  `"{{\"city\": {json(c)}, \"temp\": {t}}}"`.
- Lists: `len append(list, x) sort reverse unique sum min max count(list, x) contains(list, x)
  index_of(list, x) slice(list, from, to) range(lo, hi)`. Lists never change in place:
  write `xs = append(xs, 4)`.

## Learning

`~` marks a number the net learns for itself. It works on links and in neurons.

- `~60%` or `~0.5`: a learnable share or log-odds with that starting point.
- `~(a, b)`: each input times its own learnable weight, plus a learnable bias. Inputs are numbers,
  true/false tests, neurons or whole layers.
- `neuron` and `layer` are worked out from the variables' values at the moment they are read.

With `learn N`, the net first runs N practice pulses. It moves towards choices that lead to
accepted samples (a `require` that fails scores -1) and high `reward`, while keeping variety.
`reward rarity(kind)` rewards whichever values of `kind` have been scarce, which pulls towards an
even spread; `rarity(kind, 0.3)` pulls towards a 30% share. It is a pull, not a promise: kinds that
often get rejected still end up short. Pull harder with `reward 10 * rarity(kind)`, and use `mix`
when the shares have to be exact.

```spider
net fractions
seed 5
learn 40000

layer h[6] = tanh(~(a % 2 == 0, a % 3 == 0, b % 2 == 0, b % 3 == 0, a > b))

node start {
  let a = rand(2, 40)
  let b = rand(2, 40)
  -> simplify : ~(h), whole : ~(h)
}
node simplify {
  let kind = "simplify"
  let g = gcd(a, b)
  require g > 1 and a % b != 0
  user "Write {a}/{b} in its simplest form."
  assistant "Both divide by {g}: {a}/{b} = {a // g}/{b // g}."
  -> done
}
node whole {
  let kind = "whole"
  require a > b and a % b != 0
  user "Write {a}/{b} as a mixed number."
  let left = a % b
  assistant "{a} = {a // b} * {b} + {left}, so {a}/{b} = {a // b} {left}/{b}."
  -> done
}
node done { tag kind = kind  reward rarity(kind) }
```

Give the net inputs that say whether a choice can work. It cannot learn what it cannot see. It only
chooses links: random values are still drawn as you wrote them, so give a rare case a node that builds
it. Neurons cannot call your own functions; put the result in a variable first and use that.
Settings: `learn 50000 { rate: 0.03, entropy: 0.2, reject: -1 }`. Higher entropy keeps more
variety; lower follows the reward harder. Learn only when it helps: if a plain share or a jump
back to try again does the job, use that.

## Tool use

```spider
net lookups
tool stock(item: text) "How many of an item are left."
bank items = ["bolts", "hinges", "brackets", "washers"]

node start {
  let item = pick(items)
  let left = rand(0, 500)
  let tries = 0
  user "Do we have any {item}?"
  -> look
}
node look {
  tries += 1
  call stock(item: item)
  -> busy when tries < 3 : 15%, answer : 85%
}
node busy { result r"""{"error": "busy"}"""  -> look }
node answer {
  result "{{\"left\": {left}}}"
  assistant if left == 0 then "No, we're out of {item}." else "Yes, {left} {item}."
}
```

Neighbouring `call`s become one assistant turn; `result`s answer them in order. Records follow the
usual chat layout, with the declared tools as JSON schemas:

    {"messages": [{"role": "user", "content": "..."},
                  {"role": "assistant", "content": null, "tool_calls": [{"id": "call_0", "type": "function",
                   "function": {"name": "stock", "arguments": "{\"item\": \"bolts\"}"}}]},
                  {"role": "tool", "tool_call_id": "call_0", "content": "..."},
                  {"role": "assistant", "content": "..."}], "tools": [...]}

## Preference pairs

```spider
net percent_pairs
node start {
  let base = rand(2, 40) * 10
  let pct = rand(1, 9) * 10
  let right = base * pct // 100
  # A believable slip, not a random number.
  let wrong = pick([base - right, right * 10, base * pct // 10 + 1])
  require wrong != right
  user "What is {pct}% of {base}?"
  assistant "{pct}% of {base} is {right}."
  rejected "{pct}% of {base} is {wrong}."
}
```

Each record is `{"prompt": [messages], "chosen": [message], "rejected": [message]}`. Every path has to
end with one `assistant` and one `rejected`, and they must differ.

## Code questions

A `mirror` block is code that runs and also writes itself down as Python or JavaScript. What it
prints and does is worked out by the rules of that language, so the answer is always true.

```spider
net trace_loops
bank words = ["banana", "coffee", "kettle", "summer", "cotton"]
node start {
  let code = ""
  let output = ""
  let wrong = ""
  let steps = ""
  let word = pick(words)
  let k = rand(2, 9)
  name total = pick(["total", "score", "result"])
  mirror python (code: code, out: output, slip: wrong, steps: steps) {
    let total = 0
    for i in 0..len(word) - 1 {
      if word[i] == word[i + 1] { total += i * k } else { total += 1 }
    }
    print(total)
  }
  require wrong != output
  user "What does this print?\n\n```python\n{code}```"
  assistant "{steps}\nSo it prints {trim(output)}."
  rejected "It prints {trim(wrong)}."
}
```

Only `code` is required. All four are text variables that already exist, and the block adds to them:

- `code`: the source. Values from outside, like `word` and `k` here, are written in as they are.
- `out`: what the code prints.
- `slip`: what it would print with one small mistake in it: a sum out by one or ten, a loop one
  round short, `<` for `<=`. Sometimes the mistake changes nothing, hence the `require`.
- `steps`: one line per step, such as `line 3: total = 14` or `line 4: x > 10 is True`.

Inside a mirror:

- Assignments, `if`, `while`, `for`, `break`, `continue`, `print(a, b)`, and `use f`, which writes down
  your own function `f` (and those it calls) so the code can call it.
- Variables set in a mirror belong to that code. Later nodes may read them, but only mirrors may
  change them. Several mirrors can build one piece of code; `code = ""` starts a new one.
- `name x = "score"`, before the first mirror, changes what `x` is called in the source.
- What the languages do differently is kept: `/`, `%`, `round`, `True` or `true`, `4.0` or `4`.
  Python tells `5` and `5.0` apart, so where a real is needed write `5.0`.
- Whatever has no exact match is refused with an error. Random choices are too: make them before the
  mirror. JavaScript cannot print lists here; use `join(xs, ", ")`. The few pulses where JavaScript
  would show `-0` are thrown away.

## Puzzles

`solve n: a in 1..=9, b in xs where rule, rule` tries every combination. `n` becomes 0, 1 or 2, where
2 means more than one answer, and the unknowns hold the first answer found. Draw a hidden answer,
make clues from it, then keep the puzzle only if the clues allow nothing else:

```spider
net two_numbers
node start {
  let x = rand(2, 40)
  let y = rand(2, 40)
  let sum = x + y
  let gap = abs(x - y)
  solve n: a in 1..=80, b in 1..=a where a + b == sum, a - b == gap
  require n == 1
  user "Two whole numbers add up to {sum} and differ by {gap}. What are they?"
  assistant "{a} and {b}: {a} + {b} = {sum} and {a} - {b} = {gap}."
}
```

Each rule is tested as soon as its unknowns are known, so put the unknowns that rules narrow down
most first. A range may use earlier unknowns, as `b` does here.

## Exact shares

`mix kind { easy: 50%, hard: 30%, rare: 20% }` gives exactly those shares of the tag `kind`, and close
to them all the way through the file. `mix kind { easy, hard }` means equal shares. Samples over their
share are made and thrown away, so when the summary shows a big `over_share`, raise the shares of
the scarce kinds' links as well. Values that are not listed never appear.

## Many programs, one dataset

`spider run chatbot -n 50000 --test 5% -o out/chat.jsonl` runs every `.spdr` file in the folder `chatbot`
(not in folders inside it) and shuffles their samples into one file. Files can be named one by one too:
`spider run a.spdr b.spdr -n 1000 -o out.jsonl`.

- Write one program per skill. Each `-n` is divided by the programs' `share`: 3 gets three times as
  much as 1. A `mix` inside a program still holds.
- The programs need different `net` names; the name goes in front of each record's `id`.
- Every record of a program carries that program's tools, so different sets of tools belong in
  different programs.
- Chats and preference pairs don't go in one file. Keep them in separate folders.
- If one program can't make enough different samples, nothing is written and the summary says why.

## Clean data and test sets

- `--similar 80%` also drops a sample when its user messages share 80% or more of their three-word
  pieces with those of an earlier one. Numbers count as words.
- `--test 10%` puts a tenth of the samples in `out.test.jsonl`. No question (system and user messages
  together) is ever in both files, whatever its answer, and a `mix` holds in each.
- `--test-by template` keeps each value of the tag `template` wholly in one file, to test on kinds of
  question the model has never seen. It needs a tag with enough different values.
- The summary's `wordings` says how many different questions are left once numbers are blanked. If
  that is small next to the number of samples, add phrasings.

## Working method

1. Write the program, then `spider check FILE --json` until `"ok": true`. Problems carry a line,
   a column and usually a hint.
2. `spider run FILE -n 5` and read the samples as a person would. Look for clumsy grammar,
   giveaways and wrong answers.
3. `spider run FILE -n 2000 -o out.jsonl --json` and read the summary. High `rejected_by_line`
   means wasted work; many `duplicates` means too few different values or phrasings; for uneven
   `tags` add a `mix`.
4. Vary the wording: `pick([...])` over several phrasings, more nodes, more entries in banks.

If the program itself fails (division by zero, a position outside a list), the run stops and names
the line. Rule the case out with `require` or `when`.
