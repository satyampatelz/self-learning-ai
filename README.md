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
   an operator, using a different variable, negating a condition, and
   (round 7) swapping operand order (`discount - subtotal`), reversing
   a comparison's direction (`>` where `<` was meant), and swapping
   `min`/`max`.
   Weights are capped, so an old generation cannot drown out a newly
   learned kind of fix.
3. Programs with **two bugs** need two fixes combined: a beam search
   keeps the most promising half-fixes (judged by how many checks they
   already pass) and expands each with a second fix.
4. It rewrites its own policy (`policy.json`) from that experience.
5. Training uses **active learning**: it generates 3x practice tasks and
   trains mostly on the ones it is most uncertain about (small margin
   between its top two fix kinds), plus a diverse remainder, stratified
   by program-feature signature so one family cannot fill the whole
   active slice (round 7: without this, equal-uncertainty ties broke
   by code text and a fresh agent learned only 1 of 3 new families).
   A practice
   task it fails is retried once with a much larger exploration budget,
   so the winning fix can be found and learned from -- a failure alone
   teaches nothing. (Benchmark budgets stay small; only training
   exploration is bigger.)
6. A new policy generation is kept only if it scores at least as well on
   validation tasks -- with a per-set floor (round 7), so gains on a
   new family cannot mask losses on an old one; otherwise it is rolled
   back. Every kept generation is archived in `archive/`.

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

## Measured result (2026-12-27, generation 10)

Held-out tasks neither agent has seen (different names and parameter
ranges from training; the agent is never told the bug type).

Single-bug tasks, budget 6 repair tries each:

| Agent | Solved | Avg tries |
|---|---|---|
| Fresh (no learning) | 101/120 | 3.69 |
| After learning (generation 10) | **120/120** | **1.57** |

Hard tasks — wrong variable, negated condition in nested `if`s, and
two-bug programs — budget 40 tries each (beam search needs room):

| Agent | Solved | Avg tries |
|---|---|---|
| Fresh (no learning) | 76/90 | 18.56 |
| After learning (generation 10) | **90/90** | **6.49** |

Expert tasks -- operand order, comparison direction, and min/max
confusion in multi-step programs (82-151 candidate fixes each) --
budget 20 tries each:

| Agent | Solved | Avg tries |
|---|---|---|
| Fresh (no learning) | 90/90 | 8.21 |
| Generation 8 policy (before these families existed) | 0/90 | 20.00 |
| After learning (generation 10) | **90/90** | **2.31** |

Raw numbers: `results/benchmark.json`. How it got here, honestly:
generation 4 used one coarse context per program, and two later rounds
rolled back (validation 107 -> 97 of 120) because hard-task learning
disturbed easy-task ordering. Generation 7 replaced that with the
feature policy + active learning above: validation rose 107 -> 112 of
120 across three kept rounds, and held-out hard tasks went 78 -> 85 of
90. The key failure it fixed: loop programs with two bugs were failing
training exploration before the winning `-=` -> `+=` fix was ever
reached, so that fix kind never earned any weight; the active retry
found it and the feature weights learned it. Generation 8 (round 6)
added name-use features for variable swaps (replacement never read,
same name twice in one expression, ...) and a second beam built after
all single fixes are evaluated -- see Robustness below; validation
reached 120/120 and hard-task tries nearly halved. Round 7 added the expert families and found real negative transfer:
the generation-8 policy scored **0/90** on them -- its saturated
weights for old fix kinds pushed every new kind below the budget, and
legacy `ctx:` weights (capped at 10, vs 3 for every other feature)
outweighed three learned features each. Three measured fixes: one cap
(3) for all features, checks strong enough that a coincidental
wrong-variable fix cannot pass them (it could, and training rewarded
the wrong kind), and stratified active learning (above). Interleaving
families round-robin was also measured and rejected: old tasks
penalised the new kinds on shared features as fast as expert tasks
rewarded them (expert validation stayed 0/45); training the newest
family last, with the gate's per-set floor protecting the old
families, reached expert validation 45/45 in one round. Generations 9
and 10 were kept, the next rolled back. Note the fresh agent got
*worse* on hard tasks (84 -> 76 of 90) when the new fix kinds enlarged
its search space; the trained agent still solves 90/90. Limit, stated plainly:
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
python3 -m selflearn.cli robustness  # cross-seed + failures + abstention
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
- `selflearn/tasks.py` — train/validation/held-out tasks, easy + hard +
  expert families
- `selflearn/cleaning.py` — second skill: rule induction from examples,
  same Policy + validation gate, batch update, false-rule penalty
- `selflearn/robustness.py` — cross-seed benchmark, failure analysis,
  confidence/abstention when checks do not pin down one fix
- `selflearn/cli.py` — command line
- `policy.json` — repair brain (generation 13, feature weights)
- `cleaning_policy.json` — cleaning brain (generation 3)
- `archive/` — every kept policy generation, both skills
- `results/benchmark.json`, `results/cleaning_benchmark.json` — measured
  before/after, both skills
- `results/cross_seed.json`, `results/failure_analysis.json`,
  `results/abstention.json` — round 5 robustness measurements

## Robustness (rounds 5-7)

**Cross-seed.** The headline numbers above are one held-out seed. Across
5 held-out seeds (`results/cross_seed.json`): easy trained **600/600**
(fresh 496/600), hard trained **450/450** (fresh 372/450 -- the fresh
agent lost ground when round 7 enlarged its search space; 90 of 90
trained on every seed), expert trained **450/450** (fresh 450/450 but
7.99 avg tries vs 2.19 trained), cleaning 640/640
(fresh 320/640; cleaning is seed-invariant because example features per
family do not change with the seed -- stated in the results file).

**Failure analysis found real bugs, twice.** Round 5: every remaining
wrong-variable failure had its winning single fix at rank 23 of 30
candidates, never reached: beam pair expansions were eating the budget
before the single fixes were finished. Finishing all singles before the
last pair tranche (and widening the beam 5 -> 8) lifted hard tasks
cross-seed from 414/450 to 429/450 trained. What still failed was only
wrong-variable + boundary two-bug programs (14/35). Round 6 found why:
the correct half-fix ranked 11-19, just below the first beam's
10-single slice, so it never entered the beam at all. The fix is a
second beam built after all singles are evaluated, restricted to
half-fixes already passing all but one check (an unrestricted second
beam starved the loop two-bug family, 35/35 -> 25/35, measured and
rejected), plus name-use features for variable swaps: replacement
never read anywhere, same name on both sides of one expression
(`subtotal - subtotal`), replaced name read in several places.
Retraining kept generation 8 (validation 120/120, hard tries
12.5 -> 6.65); two further generations were rolled back by a new
gate tie-break -- when validation saturates, a generation must also
not need more tries, after drift without it cost 450 -> 445 of 450
held-out. Now every family is at 100% across the 5 seeds
(`results/failure_analysis.json` has no failures). That is saturation
on these synthetic families, not proof of generalisation.

**Confidence / abstention.** A fix is only as trustworthy as the checks
that judged it. Confidence = 1 / (number of single fixes passing the
given checks) -- ambiguity measured directly, not a probability, and
deliberately not derived from policy scores (measured: policy margins
stay confident even when the chosen fix is wrong). Below 0.25 (more
than 4 passing fixes; threshold chosen on validation, reported on
held-out) the agent abstains and lists the alternatives instead of
guessing. With only 1 check shown, the top fix is wrong on the full
check set 27.5% of the time; abstaining below 0.25 cuts that to 5.7%
at 48% coverage. With all 5 checks shown, coverage is 100% and no fix
is wrong (`results/abstention.json`). `fix` mode does this with your
asserts too: it refuses to write a fix your asserts do not pin down
(`--allow-ambiguous` overrides, `--min-confidence` tunes it).

## Next steps

- Two-bug combinations of the expert families (operand + direction,
  min/max + boundary), and harder families still -- every current
  family is saturated cross-seed
- Generalisation beyond these synthetic families is still unproven

## Final summary — 5-hour build, 27 Dec 2026 (~02:07–07:07 IST)

Built in 8 rounds, each pushed to GitHub only after its tests passed
(full round-by-round record: `PROGRESS.md`). Final state, re-measured
in the last round: **32/32 tests pass**; held-out easy **120/120**
(fresh 101/120), hard **90/90** (fresh 76/90), expert **90/90**
(fresh 90/90 but 8.21 -> 2.31 avg tries), cleaning **128/128**
(fresh 64/128). Cross-seed (5 seeds): easy 600/600, hard 450/450,
expert 450/450, cleaning 640/640 — saturation on these synthetic
families, not proof of generalisation. Try it: `examples/README.md`
(one-bug, two-bug, operand-order, and cleaning demos, each verified
in the final round).

## Round 9 — insertion fixes (28 Dec 2026)

The round-8 limit is fixed: `insert_plus1` / `insert_minus1` wrap an
existing expression in `expr + 1` / `expr - 1`, so `range(1, n)` can
become `range(1, n + 1)`. Four new families (range bound, return +1,
last index `len(items) - 1`, comparison +1), same learn/validate loop.
The generation-10 policy scored 20/80 on them (negative transfer
again); after training, generation 12: insertion held-out **80/80**
(fresh 40/80, avg tries 16.0 -> 1.5), cross-seed **400/400**, and the
old sets did not regress (easy 120/120, hard 90/90, expert 90/90,
cleaning 128/128; tests **34/34**). Two measured trade-offs, stated
plainly: wrapping every arithmetic operand cost a hard task (89/90),
so insertion sites are deliberately narrow; and the fresh agent's
hard score fell (76 -> 74/90) because the search space grew.

## Round 10 — two-bug combos (29 Dec 2026)

Four combo families, two bugs at once from the expert/insertion sets:
operand order + comparison direction, min/max + boundary, range
insertion + accumulator direction, operand order + return insertion.
Generation-12 policy scored 40/80 on them (fresh 18/80); after
training, generation 13: combo held-out **80/80** (avg tries
51.2 -> 23.3), cross-seed **400/400**, tests **35/35**. Honest cost,
stated plainly: hard slipped 90/90 -> **89/90** held-out (446/450
cross-seed) and insertion avg tries rose 1.5 -> 4.25 — combo training
pulls shared weights; the per-set gate floor kept validation from
regressing, but held-out hard paid one task.

Honest limits, in one place:

- Not AGI, no foundation-model training. It learns a feature-weight
  policy over a hand-built library of fix kinds / cleaning operations;
  it does not invent new ones.
- Bug families are simple and synthetic (single functions, 1–2 bugs).
  Real-world code — many files, missing logic, wrong design — is
  beyond it today.
- Insertion fixes are narrow: `expr + 1` / `expr - 1` wrapping a name
  at a range/len argument, comparison, or return site (round 9).
  Inserting whole missing logic (a branch, a line) is still beyond it.
- It needs checks (asserts / examples) that pin down correct
  behaviour; with weak checks it abstains rather than guess, which is
  the right behaviour but still a limit.
- New families can hurt before they help: the generation-8 policy
  scored 0/90 on the expert families until the weight cap, check
  strength, and active-learning stratification were fixed (round 7).

## Round 11 — three bugs at once, depth-3 search (30 Dec 2026)

Depth-2 beam search could never fix three bugs at once, at any budget.
Round 11 adds a proper depth-3 beam (budget 90+): each level keeps the
12 best partial results with per-kind diversity, then expands. Four
triple families: operand+direction+return-insertion,
range+accumulator+boundary, min/max+boundary+bool,
operand+min/max+return-insertion.

| Set (held-out, unseen) | Fresh agent | Trained (gen 13) |
|---|---|---|
| Easy (120) | 101 | **120** |
| Hard two-bug (90) | 74 | **89** |
| Expert (90) | 90 | **90** (2.3 tries) |
| Insertion (80) | 40 | **80** |
| Combo two-bug (80) | 18 | **80** |
| Triple three-bug (80) | 20 | **80** (85.8 tries, budget 150) |
| Cleaning (128) | 64 | **128** |

Cross-seed (5 seeds): easy 600/600, hard 446/450, expert 450/450,
insertion 400/400, combo 400/400, **triple 400/400** (fresh 100/400),
cleaning 640/640. The generation-13 policy already generalised to
triple bugs once depth-3 search existed; training kept generation 13
(gate rollback — no validation gain left).

Honest costs, measured: hard stays **89/90** (not recovered this
round). And a real regression found by the test suite: training from a
**fresh** policy now fails — seven family blocks in sequence crush the
expert family (validation 45 → 15), so the per-set gate floor rolls
back every generation. The shipped policy (trained incrementally over
rounds) is unaffected, but fresh training is broken until the
interference is fixed. That is the next round's target.

## Round 12 — fresh training fixed (31 Dec 2026)

Round 11's regression is fixed. Root cause, measured: after easy+hard
training, one saturated fix kind (`var_swap`, score ~33 from summed
feature weights) filled the first 100+ candidate positions, so expert
fixes ranked ~146th and could never be learned — expert validation
fell 45 → 0 and the gate rolled back every generation.

Fix: an anti-flooding cap in candidate ordering — at most 3
candidates of one kind in the first 24 positions.

| Set (held-out) | Fresh | Trained (gen 13) |
|---|---|---|
| Easy (120) | 101 | **120** |
| Hard (90) | 76 | **89** |
| Expert (90) | 82 | **82** |
| Insertion (80) | 60 | **80** |
| Combo (80) | 38 | **80** |
| Triple (80) | 40 | **80** |

Fresh training now works end to end: generation 3, **525/540**
held-out. Honest cost: the shipped generation-13 policy, trained
under the old ordering, drops expert 90 → 82 under the cap
(539 → 531 total) and retraining it is gate-blocked (hard validation
regresses). The cap is still the right trade: a system that cannot
train from scratch is broken in a way 8 expert tasks are not.

## Round 13 — edge-case hardening (1 Jan 2027)

A pass over the inputs a real user can actually hit, each pinned by a
test (suite: 36 -> 68 tests):

- A file that does not parse no longer crashes the agent:
  `context_of`/`features_of` report it as unparseable, it has no
  repair candidates (every repair is an AST mutation), and `attempt`
  reports failure cleanly.
- Cleaning with no examples no longer claims a learned rule (the
  first pipeline used to "fit" zero examples vacuously), and an
  unknown cleaning operation raises a `ValueError` naming it.
- `Policy.save` replaces `policy.json` atomically and creates its
  parent directory, so a crash mid-write cannot corrupt the learned
  brain. Legacy policy migration and weight clamping are now tested.
- `fix` with a missing file or tests path prints which path is
  missing and exits 2 instead of a traceback.
- The round-12 anti-flooding cap had starved the round-6 second
  beam: a flooded kind's correct half-fix could sit at rank 29 of 30
  and never be evaluated within budget. When the whole singles list
  plus a small second-beam tranche fits the two-bug budget, first-beam
  pairs are capped so every single is evaluated first. Measured
  held-out: hard fresh 76 -> 79/90, trained 89 -> 90/90;
  easy/expert/insertion/combo/triple unchanged. This also fixed the
  one failing test in the suite at the previous HEAD.
