"""Command line: repair skill (train / test / fix) and cleaning skill
(train-clean / test-clean / clean), plus status."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import (Attempt, Policy, attempt_with_assert_file, features_of,
                    passing_single_fixes_assert)
from .cleaning import (apply_pipeline, attempt_clean, benchmark_cleaning,
                       evaluate_clean, features_of_examples,
                       generate_clean, train_cleaning)
from .learner import (COMBO_BUDGET, EXPERT_BUDGET, HARD_BUDGET,
                      INSERTION_BUDGET, TRIPLE_BUDGET, benchmark,
                      evaluate, train)
from .robustness import (DEFAULT_MIN_CONFIDENCE, abstention_experiment,
                         cross_seed_benchmark, failure_analysis)
from .tasks import (generate, generate_combo, generate_expert,
                    generate_hard, generate_insertion, generate_triple)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="selflearn",
                                     description="Self-learning repair agent")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_train = sub.add_parser("train", help="learn from training tasks")
    p_train.add_argument("--rounds", type=int, default=3)
    sub.add_parser("test", help="fresh vs trained on held-out unseen tasks")
    p_fix = sub.add_parser("fix", help="fix your own buggy file using your asserts")
    p_fix.add_argument("file")
    p_fix.add_argument("--tests", required=True, help="file with assert statements")
    p_fix.add_argument("--budget", type=int, default=40)
    p_fix.add_argument("--min-confidence", type=float,
                       default=DEFAULT_MIN_CONFIDENCE,
                       help="abstain if 1/(#fixes passing your asserts) "
                            "is below this (default %(default)s)")
    p_fix.add_argument("--allow-ambiguous", action="store_true",
                       help="write the fix even if other fixes also pass "
                            "your asserts")
    p_tc = sub.add_parser("train-clean",
                          help="learn cleaning rules from training tasks")
    p_tc.add_argument("--rounds", type=int, default=3)
    sub.add_parser("test-clean",
                   help="fresh vs trained on held-out cleaning tasks")
    p_clean = sub.add_parser(
        "clean", help="learn a cleaning rule from your examples and apply it")
    p_clean.add_argument("--example", action="append", required=True,
                         help="'raw => cleaned', repeat for more examples")
    p_clean.add_argument("--apply", required=True,
                         help="new raw value to clean with the learned rule")
    p_clean.add_argument("--budget", type=int, default=900)
    sub.add_parser("status", help="show what the agent has learned")
    sub.add_parser("robustness",
                   help="cross-seed benchmark, failure analysis, and "
                        "abstention experiment (writes results/*.json)")
    args = parser.parse_args(argv)

    if args.cmd == "train":
        policy = Policy("policy.json")
        for entry in train(policy, rounds=args.rounds):
            print(json.dumps(entry, indent=2))
        print(f"Policy generation {policy.generation} saved to policy.json")
    elif args.cmd == "test":
        result = benchmark()
        Path("results").mkdir(exist_ok=True)
        Path("results/benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
    elif args.cmd == "fix":
        for label, name in (("file", args.file), ("tests", args.tests)):
            if not Path(name).is_file():
                print(f"No such {label}: {name}")
                return 2
        code = Path(args.file).read_text()
        asserts = Path(args.tests).read_text()
        policy = Policy("policy.json")
        att = attempt_with_assert_file(code, asserts, policy.scores, args.budget)
        if not att.success:
            print(f"Could not fix it in {args.budget} tries. Tried: {att.tried}")
            return 1
        # Abstention (round 5): if other single fixes also pass these
        # asserts, the asserts do not determine the fix. Confidence is
        # 1/(#passing fixes); below the threshold, ask for a sharper
        # assert instead of guessing -- and do not learn from a guess.
        alternatives = (passing_single_fixes_assert(
            code, asserts, policy.scores, exclude_code=att.code)
            if att.tried else [])
        confidence = 1.0 / (1 + len(alternatives))
        if alternatives:
            print(f"Confidence {confidence:.2f}: {len(alternatives)} other "
                  f"fix(es) also pass your asserts: "
                  + ", ".join(f"{c.kind} ({c.detail})"
                              for c in alternatives))
        if confidence < args.min_confidence and not args.allow_ambiguous:
            print("Abstaining: your asserts do not pin down one fix. "
                  "Add an assert that separates these alternatives, or "
                  "re-run with --allow-ambiguous to take the first fix.")
            return 3
        out = Path(args.file).with_suffix(".fixed.py")
        out.write_text(att.code + "\n")
        # Learn from this real fix too, so the next file is easier.
        policy.learn_from(features_of(code), att)
        policy.save()
        print(f"Fixed in {len(att.tried)} tries (winning fix: {att.winning_kind}).")
        print(f"Written to {out}. Agent learned from this and updated policy.json.")
    elif args.cmd == "train-clean":
        policy = Policy("cleaning_policy.json")
        for entry in train_cleaning(policy, rounds=args.rounds):
            print(json.dumps(entry, indent=2))
        print(f"Cleaning policy generation {policy.generation} "
              "saved to cleaning_policy.json")
    elif args.cmd == "test-clean":
        result = benchmark_cleaning()
        Path("results").mkdir(exist_ok=True)
        Path("results/cleaning_benchmark.json").write_text(
            json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
    elif args.cmd == "clean":
        examples = []
        for item in args.example:
            if "=>" not in item:
                print(f"Example must look like 'raw => cleaned': {item!r}")
                return 2
            raw, cleaned = item.split("=>", 1)
            examples.append((raw, cleaned.strip()))
        policy = Policy("cleaning_policy.json")
        att = attempt_clean(examples, [], policy.scores, budget=args.budget)
        if not att.success or not att.pipeline:
            print(f"No rule in the operation library fits those examples "
                  f"within {args.budget} tries.")
            return 1
        rule = " + ".join(att.pipeline)
        print(f"Learned rule ({len(att.tried)} tries): {rule}")
        print(f"{args.apply!r} -> {apply_pipeline(att.pipeline, args.apply)!r}")
        # Learn from this real job too, so the next one is easier.
        policy.learn_from(features_of_examples(examples), Attempt(
            success=True, code=rule, winning_kinds=list(att.pipeline)))
        policy.save()
        print("Agent learned from this and updated cleaning_policy.json.")
    elif args.cmd == "robustness":
        Path("results").mkdir(exist_ok=True)
        cross = cross_seed_benchmark()
        Path("results/cross_seed.json").write_text(
            json.dumps(cross, indent=2) + "\n")
        failures = failure_analysis()
        Path("results/failure_analysis.json").write_text(
            json.dumps(failures, indent=2) + "\n")
        abstention = abstention_experiment()
        Path("results/abstention.json").write_text(
            json.dumps(abstention, indent=2) + "\n")
        print("Cross-seed summary (fresh -> trained):")
        print(json.dumps(cross["summary"], indent=2))
        print("Failure reasons:", json.dumps(failures["failure_reasons"]))
        print("Per bug kind:", json.dumps(failures["per_bug_kind"],
                                           indent=2))
        print("Abstention (held-out):",
              json.dumps(abstention["heldout"], indent=2))
        print("Wrote results/cross_seed.json, "
              "results/failure_analysis.json, results/abstention.json")
    elif args.cmd == "status":
        policy = Policy("policy.json")
        print(f"Generation: {policy.generation}")
        print(json.dumps(policy.scores, indent=2))
        heldout = generate("heldout", 120, seed=2007)
        print("Held-out (single-bug, budget 6):",
              json.dumps(evaluate(heldout, policy.scores)))
        hard = generate_hard("heldout", 90, seed=3007)
        print("Held-out (hard, budget 40):",
              json.dumps(evaluate(hard, policy.scores, budget=HARD_BUDGET)))
        expert = generate_expert("heldout", 90, seed=4007)
        print("Held-out (expert, budget 20):",
              json.dumps(evaluate(expert, policy.scores,
                                  budget=EXPERT_BUDGET)))
        insertion = generate_insertion("heldout", 80, seed=5007)
        print("Held-out (insertion, budget 20):",
              json.dumps(evaluate(insertion, policy.scores,
                                  budget=INSERTION_BUDGET)))
        combo = generate_combo("heldout", 80, seed=6007)
        print("Held-out (combo, budget 60):",
              json.dumps(evaluate(combo, policy.scores,
                                  budget=COMBO_BUDGET)))
        triple = generate_triple("heldout", 80, seed=7007)
        print("Held-out (triple, budget 150):",
              json.dumps(evaluate(triple, policy.scores,
                                  budget=TRIPLE_BUDGET)))
        cleaning = Policy("cleaning_policy.json")
        print(f"Cleaning generation: {cleaning.generation}")
        print("Held-out cleaning (budget 30):", json.dumps(evaluate_clean(
            generate_clean("heldout", 128, seed=2007), cleaning.scores)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
