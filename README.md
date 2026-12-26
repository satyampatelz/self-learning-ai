# Self-Learning AI

An agent that **learns from its own failed fixes** and rewrites its own
policy — then only keeps the new policy if it beats the old one on tasks
it did not learn from.

## Honest scope

This is **not** AGI and it does not train a foundation model (that needs
compute no small team has). It is the level below that, done for real:

1. The agent tries to repair broken Python code.
2. It remembers which *kind* of fix worked in which *kind* of situation
   (loop / comparison / boolean / arithmetic code). Fix kinds include
   flipping a comparison, swapping an operator, using a different
   variable, and negating a condition. Scores are capped, so an old
   generation cannot drown out a newly learned kind of fix.
3. Programs with **two bugs** need two fixes combined: a beam search
   keeps the most promising half-fixes (judged by how many checks they
   already pass) and expands each with a second fix.
4. It rewrites its own policy (`policy.json`) from that experience.
5. A new policy generation is kept only if it scores better on validation
   tasks; otherwise it is rolled back. Every kept generation is archived
   in `archive/`.

This is the same loop behind Darwin Gödel Machine / AlphaEvolve-style
research — try, judge, keep only what is provably better — at a scale a
small team can actually run and measure.

## Measured result (2026-12-27, generation 4)

Held-out tasks neither agent has seen (different names and parameter
ranges from training; the agent is never told the bug type).

Single-bug tasks, budget 6 repair tries each:

| Agent | Solved | Avg tries |
|---|---|---|
| Fresh (no learning) | 101/120 | 3.19 |
| After learning (generation 4) | **120/120** | **2.36** |

Hard tasks — wrong variable, negated condition in nested `if`s, and
two-bug programs — budget 40 tries each (beam search needs room):

| Agent | Solved | Avg tries |
|---|---|---|
| Fresh (no learning) | 66/90 | 17.08 |
| After learning (generation 4) | **78/90** | **13.83** |

Raw numbers: `results/benchmark.json`. The validation gate also did
real work this round: two later training rounds scored *worse* on
validation (107 -> 97 of 120) because hard-task learning in coarse
contexts disturbed easy-task ordering, so both generations were rolled
back and generation 4 was kept. Limit, stated plainly: bug families
are still simple and synthetic. Generalisation beyond these families
is not yet proven — that is the next research step, not a claim made
here.

## Test it yourself today

```bash
python3 -m selflearn.cli test     # fresh vs trained, held-out tasks
python3 -m selflearn.cli train --rounds 3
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

## Layout

- `selflearn/agent.py` — repair operators, beam search, policy, learning rule
- `selflearn/learner.py` — training loop with validation gate + rollback
- `selflearn/tasks.py` — train/validation/held-out tasks, easy + hard families
- `selflearn/cli.py` — command line
- `policy.json` — the agent's learned brain (generation 4)
- `archive/` — every kept policy generation
- `results/benchmark.json` — measured before/after

## Next steps

- Learn per-feature weights instead of one coarse context (the coarse
  context is exactly what made two generations roll back above)
- Active learning: generate practice where the agent is uncertain
- A second skill beyond repair, sharing the same learn-and-validate loop
