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
      NOTE: this round was listed as "final packaging", but it ran at
      05:11 IST, ~2h before the 07:07 IST end of Satyam's 5-hour
      order, so the genuine remaining improvement was done instead
      and final packaging moved to Round 7 -- stopping early would
      break the order.
- [ ] Round 7 (final, by ~07:07 IST): packaging — examples, README with
      final measured numbers and honest limits, full test run, final push,
      summary to Satyam in this chat, then remove the cron job
      `self-learning-ai-5h-rounds` and close the tracked item. If time
      remains before 07:07, one more genuine improvement first (new
      harder bug family -- current families are saturated 450/450),
      then packaging.

## Rules for every round
1. Read this file first; do not redo a finished round.
2. Honest claims only: not AGI, no foundation-model training.
3. Run `python3 -m unittest discover -s tests -v` and the benchmark;
   record real numbers in results/ and README.
4. Push changed files to public repo satyampatelz/self-learning-ai via the
   signed-in browser (verify username first), genuine commit message,
   verify the commit live, report commit + result in this chat (Hinglish).
5. Tick the round here with date/time and commit hash before finishing.
