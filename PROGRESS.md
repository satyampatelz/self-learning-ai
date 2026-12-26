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
- [ ] Round 4: second skill sharing the loop — learn a data-cleaning /
      transformation rule from examples, validate before keeping.
- [ ] Round 5: robustness — cross-seed benchmark, failure analysis report,
      confidence/abstain when unsure instead of guessing.
- [ ] Round 6 (final, by ~07:07 IST): packaging — examples, README with
      final measured numbers and honest limits, full test run, final push,
      summary to Satyam in this chat, then remove the cron job
      `self-learning-ai-5h-rounds` and close the tracked item.

## Rules for every round
1. Read this file first; do not redo a finished round.
2. Honest claims only: not AGI, no foundation-model training.
3. Run `python3 -m unittest discover -s tests -v` and the benchmark;
   record real numbers in results/ and README.
4. Push changed files to public repo satyampatelz/self-learning-ai via the
   signed-in browser (verify username first), genuine commit message,
   verify the commit live, report commit + result in this chat (Hinglish).
5. Tick the round here with date/time and commit hash before finishing.
