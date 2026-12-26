# Self-Learning AI

An agent that **learns from its own failed fixes** and rewrites its own
policy — then only keeps the new policy if it beats the old one on tasks
it did not learn from.

## Honest scope

This is **not** AGI and it does not train a foundation model (that needs
compute no small team has). It is the level below that, done for real:

1. The agent tries to repair broken Python code.
2. It remembers which *kind* of fix worked for which *features* of a
   program (has a loop, nested `if`s, many variables, a `not` condition,
   ...) and for which *location* of fix (a constant inside `range(...)`,
   a `-=` accumulator, a negated condition, ...). The policy is a weight
   per (feature, fix kind); a candidate fix scores the sum over the
   features present. Fix kinds include flipping a comparison, swapping
   an operator, using a different variable, and negating a condition.
   Weights are capped, so an old generation cannot drown out a newly
   learned kind of fix.
3. Programs with **two bugs** need two fixes combined: a beam search
   keeps the most promising half-fixes (judged by how many checks they
   already pass) and expands each with a second fix.
4. It rewrites its own policy (`policy.json`) from that experience.
5. Training uses **active learning**: it generates 3x practice tasks and
   trains mostly on the ones it is most uncertain about (small margin
   between its top two fix kinds), plus a diverse remainder. A practice
   task it fails is retried once with a much larger exploration budget,
   so the winning fix can be found and learned from -- a failure alone
   teaches nothing. (Benchmark budgets stay small; only training
   exploration is bigger.)
6. A new policy generation is kept only if it scores at least as well on
   validation tasks; otherwise it is rolled back. Every kept generation
   is archived in `archive/`.

This is the same loop behind Darwin Gödel Machine / AlphaEvolve-style
research — try, judge, keep only what is provably better — at a scale a
small team can actually run and measure.

## Second skill: data cleaning (round 4)

The same learn-and-validate loop now runs a second, different skill.
Show it a few raw -> cleaned pairs (`"  aSHISH   kumar " -> "Ashish
Kumar"`, `"+91 98765-43210" -> "9876543210"`, `"27/12/2026" ->
"2026-12-27"`); it searches pipelines of small string operations
(strip, lower, title, digits_only, date conversion, ... -- 21 in the
library, pipelines up to 3 operations) for one that reproduces every
example, then applies it to new values. Which pipelines it tries first
is governed by the same feature-weight policy as repair: features
describe the examples (input has a currency symbol, output is all
digits, ...), weights are per operation, and a training generation is
kept only if validation does not get worse. A pipeline that fits the
examples but fails on unseen values is a *false rule*: it counts as a
failure, never a success, and its operations are penalised in training.

Two lessons from building it, measured not guessed: scoring a pipeline
by the *sum* of its operations' weights biased search toward longer
pipelines and pushed the one-operation initials rule out of budget
(scoring is now the mean); and online updates let early families drown
later ones inside a round, so training attempts every task with the
round's starting policy first and learns from all of them at once
(batch update).

Honest limit: the operation library is hand-built. The agent learns
which combination of known operations a job needs; it does not invent
new operations, and a job needing one outside the library cannot be
solved.

## Measured result (2026-12-27, generation 7)

Held-out tasks neither agent has seen (different names and parameter
ranges from training; the agent is never told the bug type).

Single-bug tasks, budget 6 repair tries each:

| Agent | Solved | Avg tries |
|---|---|---|
| Fresh (no learning) | 101/120 | 3.19 |
| After learning (generation 7) | **120/120** | **1.98** |

Hard tasks — wrong variable, negated condition in nested `if`s, and
two-bug programs — budget 40 tries each (beam search needs room):

| Agent | Solved | Avg tries |
|---|---|---|
| Fresh (no learning) | 66/90 | 17.08 |
| After learning (generation 7) | **85/90** | **11.18** |

Raw numbers: `results/benchmark.json`. How it got here, honestly:
generation 4 used one coarse context per program, and two later rounds
rolled back (validation 107 -> 97 of 120) because hard-task learning
disturbed easy-task ordering. Generation 7 replaced that with the
feature policy + active learning above: validation rose 107 -> 112 of
120 across three kept rounds, and held-out hard tasks went 78 -> 85 of
90. The key failure it fixed: loop programs with two bugs were failing
training exploration before the winning `-=` -> `+=` fix was ever
reached, so that fix kind never earned any weight; the active retry
found it and the feature weights learned it. Limit, stated plainly:
bug families are still simple and synthetic. Generalisation beyond
these families is not yet proven — that is the next research step, not
a claim made here.

Cleaning, held-out tasks (128 tasks, 16 rule families, values from a
pool training never saw; 3 examples shown, 3 unseen values judged;
budget 30 pipelines per task):

| Agent | Solved | Avg tries |
|---|---|---|
| Fresh (no learning) | 64/128 | 23.06 |
| After learning (cleaning generation 3) | **128/128** | **3.44** |

Raw numbers: `results/cleaning_benchmark.json`. Validation rose
48 -> 94 -> 96 of 96 across the three kept generations; generation 1
still produced 2 false rules on validation, generation 2 fixed them.
Training exploration tries up to 900 pipelines per task so the winning
rule can be found and learned from; the benchmark budget stays 30.

## Test it yourself today

```bash
python3 -m selflearn.cli test     # fresh vs trained, held-out tasks
python3 -m selflearn.cli train --rounds 3
python3 -m selflearn.cli test-clean   # cleaning: fresh vs trained
python3 -m selflearn.cli train-clean --rounds 3
python3 -m selflearn.cli status   # what it has learned
python3 -m unittest discover -s tests -v
```

## Fix your own file

Give it a buggy file (one bug, or two — beam search combines fixes)
and a file of `assert` statements that define correct behaviour. It writes `<name>.fixed.py` only if every assert
passes, and learns from the fix so the next file is easier.

```bash
python3 -m selflearn.cli fix examples/buggy_discount.py --tests examples/test_discount.py
```

Only run `fix` on code you trust — candidates are executed in a
subprocess with a timeout.

## Clean your own data

Give it examples and a new value; it finds the rule, applies it, and
learns from the job (`examples/cleaning_examples.txt`):

```bash
python3 -m selflearn.cli clean \
  --example "  aSHISH   kumar  => Ashish Kumar" \
  --example "  priya   SHARMA => Priya Sharma" \
  --apply "  meera   GUPTA "
# Learned rule (2 tries): collapse_spaces + title
# '  meera   GUPTA ' -> 'Meera Gupta'
```

## Layout

- `selflearn/agent.py` — repair operators, beam search, policy, learning rule
- `selflearn/learner.py` — training loop with validation gate + rollback
- `selflearn/tasks.py` — train/validation/held-out tasks, easy + hard families
- `selflearn/cleaning.py` — second skill: rule induction from examples,
  same Policy + validation gate, batch update, false-rule penalty
- `selflearn/cli.py` — command line
- `policy.json` — repair brain (generation 7, feature weights)
- `cleaning_policy.json` — cleaning brain (generation 3)
- `archive/` — every kept policy generation, both skills
- `results/benchmark.json`, `results/cleaning_benchmark.json` — measured
  before/after, both skills

## Next steps

- Robustness: cross-seed benchmark, failure analysis, abstain when unsure
