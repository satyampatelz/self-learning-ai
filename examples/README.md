# Examples — try it in two minutes

Run these from the repository root. `fix` writes a `<name>.fixed.py`
file only if every assert passes, and learns from the fix. Only run
`fix` on code you trust — candidates are executed in a subprocess
with a timeout.

## 1. One bug: discount added instead of subtracted

```bash
python3 -m selflearn.cli fix examples/buggy_discount.py --tests examples/test_discount.py
```

`final_price` returns `price + discount`; the asserts pin it down to
`price - discount`.

## 2. Two bugs at once: boolean + boundary

```bash
python3 -m selflearn.cli fix examples/buggy_allowed.py --tests examples/test_allowed.py
```

`allowed(age, score)` should require age at least 18 **and** score
above 80. It has two bugs together — `age > 18` instead of
`age >= 18`, and `or` instead of `and` — so no single fix passes;
the beam search has to combine both fixes.

## Insertion fix: the missing +1 (round 9)

```bash
python3 -m selflearn.cli fix examples/buggy_range.py --tests examples/test_range.py
```

`sum_upto(n)` loops `range(1, n)`, so it misses `n` itself. The fix
needs *inserting* a `+ 1` that was never in the file — impossible
until round 9 added insertion fixes. Verified: fixed to
`range(1, n + 1)`.

## 3. Operand order: subtraction the wrong way round

```bash
python3 -m selflearn.cli fix examples/buggy_remaining.py --tests examples/test_remaining.py
```

`remaining(budget, spent)` returns `spent - budget`. This is the
expert-family bug kind (operand swap) added in round 7.

## 4. Data cleaning: learn a rule from examples

```bash
python3 -m selflearn.cli clean \
  --example "  aSHISH   kumar  => Ashish Kumar" \
  --example "  priya   SHARMA => Priya Sharma" \
  --example "rohan  verma   => Rohan Verma" \
  --apply "  meera   GUPTA "
# Learned rule: collapse_spaces + title
# '  meera   GUPTA ' -> 'Meera Gupta'
```

See `cleaning_examples.txt` for the same demo as a text file.

## Weak asserts? It abstains instead of guessing

If your asserts do not pin down one fix (several different fixes pass
them), `fix` refuses to write a file and lists the alternatives.
Add more asserts, or override with `--allow-ambiguous`.

## 5. Three bugs at once (round 11 depth-3 search)

```bash
python3 -m selflearn.cli fix examples/buggy_netfee.py --tests examples/test_netfee.py --budget 150
```

`net_fee` has three bugs together: subtraction the wrong way round
(`saving - gross`), the comparison pointing the wrong way
(`after > 40`), and a missing `+ 1` on the return. No one or two
fixes pass the asserts; the depth-3 beam search (budget 90+) finds
all three.
