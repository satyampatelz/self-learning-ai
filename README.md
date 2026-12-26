# Self-Learning AI

An agent that **learns from its own failed fixes** and rewrites its own
policy — then only keeps the new policy if it beats the old one on tasks
it did not learn from.

## Honest scope

This is **not** AGI and it does not train a foundation model (that needs
compute no small team has). It is the level below that, done for real:

1. The agent tries to repair broken Python code.
2. It remembers which *kind* of fix worked in which *kind* of situation
   (loop / comparison / boolean / arithmetic code).
3. It rewrites its own policy (`policy.json`) from that experience.
4. A new policy generation is kept only if it scores better on validation
   tasks; otherwise it is rolled back. Every kept generation is archived
   in `archive/`.

This is the same loop behind Darwin Gödel Machine / AlphaEvolve-style
research — try, judge, keep only what is provably better — at a scale a
small team can actually run and measure.

## Measured result (2026-12-27)

Held-out tasks: 120 unseen broken programs (different names and parameter
ranges from training; the agent is never told the bug type). Budget:
6 repair tries per task.

| Agent | Solved | Avg tries |
|---|---|---|
| Fresh (no learning) | 100/120 | 3.18 |
| After learning (generation 3) | **120/120** | **1.86** |

Raw numbers: `results/benchmark.json`. Limit, stated plainly: the
benchmark bug families are simple (boundary, boolean, loop off-by-one,
arithmetic). Generalisation beyond these families is not yet proven —
that is the next research step, not a claim made here.

## Test it yourself today

```bash
python3 -m selflearn.cli test     # fresh vs trained, held-out tasks
python3 -m selflearn.cli train --rounds 3
python3 -m selflearn.cli status   # what it has learned
python3 -m unittest discover -s tests -v
```

## Fix your own file

Give it a buggy file and a file of `assert` statements that define
correct behaviour. It writes `<name>.fixed.py` only if every assert
passes, and learns from the fix so the next file is easier.

```bash
python3 -m selflearn.cli fix examples/buggy_discount.py --tests examples/test_discount.py
```

Only run `fix` on code you trust — candidates are executed in a
subprocess with a timeout.

## Layout

- `selflearn/agent.py` — repair operators, policy, learning rule
- `selflearn/learner.py` — training loop with validation gate + rollback
- `selflearn/tasks.py` — train/validation/held-out task generation
- `selflearn/cli.py` — command line
- `policy.json` — the agent's learned brain (generation 3)
- `archive/` — every kept policy generation
- `results/benchmark.json` — measured before/after

## Next steps

- Harder bug families (two-bug repairs, wrong variable, missing branch)
- Learn per-feature weights instead of one coarse context
- A second skill beyond repair, sharing the same learn-and-validate loop
