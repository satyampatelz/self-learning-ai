# 5-hour build progress (27 Dec 2026, ~02:07–07:07 IST)

Satyam's order: keep working 5 hours, make it as perfect as possible,
keep pushing to GitHub, do not stop. Genuine improvements only, tests
must pass before any push, no padding commits.

## Done
- [x] v1: repair agent learns fix-kind per context, rewrites policy.json,
      validation gate + rollback, archive of generations.
      Held-out 120: fresh 100/120 -> trained 120/120. Tests 5/5.
      GitHub push DONE 2026-12-27 ~02:10 IST: public repo
      satyampatelz/self-learning-ai, 15 files, 6 commits, HEAD 4aa122f,
      README + folders verified live.

## Rounds (pick the first unfinished, one per run, then push)
- [x] Round 2 (2026-12-27 ~02:11-02:35 IST): two-bug beam search
      (interleaved single/beam stages, partial-score beam, round-robin
      expansion), wrong-variable (var_swap) and nested-condition
      (negate_condition) families, capped policy scores (old 90-point
      scores were drowning new fix kinds), candidate/partial-score
      caching + mutate-restore candidates (tests 82s -> ~11s).
      Tests 9/9. Held-out: easy 120/120 (fresh 101/120, budget 6),
      hard 78/90 (fresh 66/90, budget 40). Validation gate rolled back
      2 worse generations (107 -> 97/120), kept generation 4.
      Pushed via browser as satyampatelz, 5 commits, HEAD 1c926e7,
      README hard table verified live.
- [x] Round 3 (2026-12-27 ~02:56-03:17 IST): feature-based policy
      (weight per program feature + fix location, e.g. const in range(),
      `-=` accumulator, negated condition; legacy coarse-context policy
      migrates to ctx: feature weights) + active learning (3x practice
      pool, train on most-uncertain 70% + diverse remainder; failed
      practice retried once at exploration budget 300 so the winning fix
      can be learned from -- that is what finally taught aug_assign_swap,
      which training exploration never reached before). Tests 13/13.
      Validation 107 -> 112/120 over 3 kept rounds (gen 5, 6, 7).
      Held-out: easy 120/120 (fresh 101/120, 1.98 avg tries), hard
      85/90 (fresh 66/90, 11.18 avg tries; was 78/90 at gen 4).
      Pushed via browser as satyampatelz, 5 commits, HEAD 6bbaa69,
      README generation-7 table verified live.
- [x] Round 4 (2026-12-27 ~03:41-04:02 IST): second skill sharing the
      loop — data-cleaning rule induction from examples (21-op library,
      pipelines up to 3 ops, same feature Policy + validation gate,
      batch update, false-rule penalty; mean-not-sum pipeline scoring
      after sum pushed the 1-op initials rule out of budget).
      Tests 19/19. Held-out cleaning 128 tasks/16 families, budget 30:
      fresh 64/128 (23.06 avg tries) -> generation 3 **128/128**
      (3.44 avg tries); validation 48 -> 94 -> 96/96 (gen 1 had 2 false
      rules, gen 2 fixed them). CLI: train-clean/test-clean/clean.
      Pushed via browser as satyampatelz, 7 commits, HEAD 97cc9d1,
      README cleaning table verified live.
- [x] Round 5 (2026-12-27 ~04:26-05:01 IST): robustness —
      cross-seed benchmark (5 seeds: easy trained 600/600, hard
      429/450, cleaning 640/640), failure analysis (found the real
      bug: beam pairs starved single fixes, var_swap winner rank
      23/30 never reached; finishing singles first + beam 5->8 took
      hard 414->429/450 trained, 312->395/450 fresh; remaining
      failures only var_swap+compare_flip 14/35), confidence/abstain
      (confidence = 1/#single fixes passing the checks; below 0.25
      abstain — 1-check wrong-fix rate 27.9% -> 6.7% at 48% coverage,
      full checks 100% coverage; CLI fix abstains on weak asserts).
      Tests 26/26. Pushed via browser as satyampatelz, 4 commits,
      HEAD b50d044, README 87/90 + robustness section verified live.
- [x] Round 6 (2026-12-27 ~05:11-05:28 IST): second beam + name-use
      features. Diagnosis: every remaining var_swap+compare_flip
      failure had its correct half-fix at rank 11-19, below the first
      beam's 10-single slice, so it never entered the beam. Fix: after
      all singles, a second beam restricted to half-fixes passing all
      but one check (unrestricted second beam starved loop two-bug
      35/35 -> 25/35; reserving budget for it starved fresh singles
      395 -> 380; both measured and rejected), plus var_swap name-use
      features (replacement unused / same-expr duplicate / original
      duplicated / replacement local) and has_unused_var program
      feature. Gate tie-break added: validation saturated 120/120, a
      solved-only gate kept drifting generations (held-out hard
      450 -> 445); now a tied generation must not need more validation
      tries. Retrained from gen 7: gen 8 kept (validation hard tries
      12.5 -> 6.65), next two rolled back. Tests 28/28. Cross-seed:
      easy trained 600/600 (1.81 tries), hard trained **450/450**
      (6.28 tries; was 429/450, 11.88), hard fresh 425/450 (was
      395/450), cleaning 640/640. Failure analysis: no failures.
      Pushed via browser as satyampatelz, 6 commits, HEAD f926366,
      README generation 8 / hard 90/90 verified live.
      NOTE: this round was listed as "final packaging", but it ran at
      05:11 IST, ~2h before the 07:07 IST end of Satyam's 5-hour
      order, so the genuine remaining improvement was done instead
      and final packaging moved to Round 7 -- stopping early would
      break the order.
- [x] Round 7 (2026-12-27 ~05:56-06:58 IST): expert families --
      operand order, comparison direction, min/max (3 new fix kinds).
      Found negative transfer: gen-8 policy scored 0/90 on them
      (saturated old-kind weights + legacy ctx cap 10 vs 3). Fixes,
      all measured: one weight cap (3) for all features, checks strong
      enough that coincidental var_swap fixes cannot pass (unique
      winner verified per task), stratified active learning by
      feature signature (fresh agent had learned only 1/3 families),
      per-set gate floor, newest family trained last (interleaving
      measured and rejected: expert validation stayed 0/45). Gen 9+10
      kept, next rolled back. Tests 32/32. Held-out: easy 120/120
      (1.57 tries), hard 90/90 (6.49), expert 90/90 (2.31; fresh
      8.21, gen-8 0/90). Cross-seed trained: easy 600/600, hard
      450/450, expert 450/450, cleaning 640/640. Fresh hard fell
      84 -> 76/90 (bigger search space, stated in README). Pushed via
      browser as satyampatelz, 6 commits, HEAD b3085e4, README
      generation-10 expert table verified live.
- [x] Round 8 (final, 2026-12-27 ~06:58-07:10 IST): packaging —
      verified examples (discount 3 tries, two-bug allowed 19 tries,
      operand-order remaining 2 tries, cleaning 2 tries; a
      range(1, n) -> range(1, n + 1) demo failed honestly — fixes
      mutate existing tokens, no insertions yet — and that limit is
      now stated in examples/README.md and README), README final
      summary + honest limits, full test run 32/32, benchmark
      re-measured (easy 120/120, hard 90/90, expert 90/90, cleaning
      128/128, generation 10). Pushed via browser as satyampatelz,
      2 commits, HEAD 357bd4d (examples 8d88255), README final
      summary + examples folder verified live. Cron job
      `self-learning-ai-5h-rounds` removed and tracked item closed
      at the end of this round. 5-hour build complete; Satyam's
      real test/verdict pending.

## Rules for every round
1. Read this file first; do not redo a finished round.
2. Honest claims only: not AGI, no foundation-model training.
3. Run `python3 -m unittest discover -s tests -v` and the benchmark;
   record real numbers in results/ and README.
4. Push changed files to public repo satyampatelz/self-learning-ai via the
   signed-in browser (verify username first), genuine commit message,
   verify the commit live, report commit + result in this chat (Hinglish).
5. Tick the round here with date/time and commit hash before finishing.

## Round 9 (28 Dec 2026, Satyam: "Aage kaam kro bhai")
- [x] Round 9: insertion fixes — insert_plus1/insert_minus1 wrap an
      expression in expr+1/expr-1 at range/len-arg, comparison, or
      return sites (round 8's stated limit: range(1,n) -> range(1,n+1)
      was impossible). Four families (range bound, return+1, last
      index, comparison+1) in generate_insertion, trained newest-last
      with per-set gate floor. Gen-10 policy scored 20/80 on them;
      generation 12 held-out insertion 80/80 (fresh 40/80, tries
      16.0 -> 1.5), cross-seed 400/400, old sets intact (easy 120/120,
      hard 90/90, expert 90/90, cleaning 128/128), tests 34/34.
      Measured trade-offs: wrapping every operand cost hard 89/90
      (sites narrowed); fresh hard 76 -> 74/90 (bigger search space);
      second-beam budget reserve made evidence-conditional so neither
      round-5 nor round-6 regression returned.

## Round 10 (29 Dec 2026, Satyam: "Bhai kaam kro, GitHub pe dalo, 1 hours")
- [x] Round 10: two-bug combo families (operand+direction,
      minmax+boundary, range-insertion+accumulator,
      operand+return-insertion), budget 60, trained newest-last.
      Gen-12 policy 40/80, fresh 18/80; generation 13 combo held-out
      80/80 (tries 51.2 -> 23.3), cross-seed 400/400, tests 35/35.
      Honest cost: hard 90/90 -> 89/90 held-out (446/450 cross-seed),
      insertion tries 1.5 -> 4.25.

- [x] Round 11 (30 Dec 2026, 1.5h order): depth-3 beam search
  (budget 90+, beam 12/level, per-kind diversity) + 4 triple families.
  Triple held-out fresh 20/80 -> gen13 80/80 (85.8 tries, budget 150),
  cross-seed 400/400 (fresh 100/400). Easy 120, hard 89/90 (NOT
  recovered), expert 90, insertion 80, combo 80, cleaning 128.
  Training kept gen 13 (gate rollback). REGRESSION found: fresh-policy
  training broken — 7 blocks crush expert validation 45->15, gate
  rolls back all; penalty/reward/order experiments did not fix it,
  reverted. Test now asserts gate protection, documented. Next round:
  fix fresh-training interference.

- [x] Round 12 (31 Dec 2026, 10-15 contributions order): fixed
  indentation error pushed in round 11; status reports combo+triple;
  three-bug example; CHANGELOG; CONTRIBUTING; anti-flooding cap in
  order_candidates (max 3/kind in first 24) fixes fresh training
  (gen 3, 525/540; expert validation no longer 45->0). Cost: gen13
  expert 90->82 under cap, retrain gate-blocked. Learning test
  restored to assert improvement, passes.
