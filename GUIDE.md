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

## Outside nodes

Order never matters: anything may refer to anything declared later. `#` starts a comment.

| Declaration | Meaning |
|---|---|
| `net name` | names the program |
| `seed 42` | same seed, same data |
| `learn 50000` | practise for this many pulses first (see Learning) |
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
- `if c then a else b` as a value.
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
`reward rarity(kind)` keeps the values of `kind` evenly mixed; `rarity(kind, 0.3)` aims for a 30%
share instead.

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

Give the net inputs that say whether a choice can work. It cannot learn what it cannot see.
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

Neighbouring `call`s become one assistant turn; `result`s answer them in order.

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

## Working method

1. Write the program, then `spider check FILE --json` until `"ok": true`. Problems carry a line,
   a column and usually a hint.
2. `spider run FILE -n 5` and read the samples as a person would. Look for clumsy grammar,
   giveaways and wrong answers.
3. `spider run FILE -n 2000 -o out.jsonl --json` and read the summary. High `rejected_by_line`
   means wasted work; many `duplicates` means too few different values or phrasings; uneven
   `tags` means the shares need changing.
4. Vary the wording: `pick([...])` over several phrasings, more nodes, more entries in banks.

If the program itself fails (division by zero, a position outside a list), the run stops and names
the line. Rule the case out with `require` or `when`.
