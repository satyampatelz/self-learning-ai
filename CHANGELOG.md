# Changelog

## Round 12 — 31 Dec 2026
- Anti-flooding cap in candidate ordering fixes fresh-policy
  training (generation 3, 525/540 held-out). Cost: shipped policy
  expert 90 -> 82 under the cap.
- Fixed an indentation error in `Policy.learn_from` that broke imports
  after the round 11 push.
- `status` command now reports combo and triple held-out sets too.
- New example: three bugs at once (`examples/buggy_netfee.py`),
  fixable with `--budget 150`.

## Round 11 — 30 Dec 2026
- Depth-3 beam search (budget 90+) and four triple-bug families.
  Triple held-out 80/80, cross-seed 400/400. Hard stays 89/90.
- Known regression: training from a fresh policy fails (expert family
  crushed by earlier blocks; gate rolls back every generation).

## Round 10 — 29 Dec 2026
- Two-bug expert/insertion combos: 80/80 held-out, 400/400 cross-seed.
  Hard slipped 90/90 -> 89/90.

## Round 9 — 28 Dec 2026
- Insertion fixes (`expr + 1` / `expr - 1`): 80/80 held-out.

## Rounds 1–8 — 27 Dec 2026
- Repair agent with learned fix policy, validation gate with rollback,
  two-bug beam search, feature-based policy, active learning, second
  skill (data-cleaning rule induction), cross-seed robustness,
  confidence/abstention, expert families, verified examples.
