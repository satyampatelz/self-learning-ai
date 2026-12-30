"""Robustness (round 5): cross-seed benchmark, failure analysis, and
confidence / abstention when the checks given do not pin down one fix.

Three honest questions this module answers with measurements:

1. Cross-seed: the headline numbers used one held-out seed. Do they hold
   on other seeds, or was that seed lucky?
2. Failure analysis: which bug families still fail, and why -- was the
   winning fix ranked beyond the budget, or does the program need two
   fixes the beam never combined? (This is what found the round-5
   search-schedule bug: pair expansions were starving single fixes.)
3. Abstention: a fix is only as trustworthy as the checks that judged
   it. With one weak check, many different single fixes "pass" and the
   first one is often wrong on unseen inputs. Confidence here is
   ambiguity, measured directly: 1 / (number of single fixes that pass
   the given checks). It is NOT a probability of correctness, and it is
   deliberately not derived from policy scores -- measured in round 5,
   policy-score margins stay confident even when the chosen fix is
   wrong, because the wrong fix is usually a kind the policy favours.
   Below the confidence threshold the agent abstains and asks for a
   check that separates the alternatives, instead of guessing.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from .agent import (Attempt, Candidate, Policy, attempt, candidates,
                    features_of, order_candidates, partial_passed,
                    run_checks)
from .cleaning import evaluate_clean, generate_clean
from .learner import (EXPERT_BUDGET, HARD_BUDGET, COMBO_BUDGET, INSERTION_BUDGET, TRIPLE_BUDGET,
                      evaluate)
from .tasks import (Task, generate, generate_expert, generate_hard,
                    generate_combo, generate_insertion,
                    generate_triple)

SEEDS = [7, 11, 23, 42, 101]
# Abstain when more than 4 single fixes pass the given checks
# (confidence < 0.25). Chosen on the validation split, reported on
# held-out; see selective_prediction() and results/abstention.json.
DEFAULT_MIN_CONFIDENCE = 0.25


# ---------------------------------------------------------- cross-seed bench
def _summarise(rows: list[dict]) -> dict:
    solved = [r["solved"] for r in rows]
    return {
        "tasks_per_seed": rows[0]["tasks"] if rows else 0,
        "seeds": len(rows),
        "solved_mean": round(statistics.mean(solved), 2) if solved else 0,
        "solved_min": min(solved) if solved else 0,
        "solved_max": max(solved) if solved else 0,
        "solved_total": sum(solved),
        "tasks_total": sum(r["tasks"] for r in rows),
        "avg_tries_mean": round(
            statistics.mean(r["avg_tries"] for r in rows), 2) if rows else 0,
    }


def cross_seed_benchmark(seeds: list[int] = SEEDS, easy_count: int = 120,
                         hard_count: int = 90, expert_count: int = 90,
                         clean_count: int = 128) -> dict:
    """Fresh vs trained on several held-out seeds, all task sets.
    Same budgets as the headline benchmark (easy 6, hard 40, expert 20,
    clean 30).
    Cleaning numbers are identical across seeds: the examples' features
    per family do not change with the seed, so the policy ranking (and
    tries per family) does not either -- stated, not hidden."""
    policy = Policy("policy.json")
    cleaning = Policy("cleaning_policy.json")
    per_seed: dict[str, dict] = {}
    collected: dict[str, dict[str, list[dict]]] = {
        name: {"fresh": [], "trained": []}
        for name in ("easy", "hard", "expert", "insertion", "combo", "triple",
         "cleaning")}
    for seed in seeds:
        easy = generate("heldout", easy_count, seed=seed + 2000)
        hard = generate_hard("heldout", hard_count, seed=seed + 3000)
        expert = generate_expert("heldout", expert_count, seed=seed + 4000)
        insertion = generate_insertion("heldout", 80, seed=seed + 5000)
        combo = generate_combo("heldout", 80, seed=seed + 6000)
        triple = generate_triple("heldout", 80, seed=seed + 7000)
        clean = generate_clean("heldout", clean_count, seed=seed + 2000)
        row = {
            "easy": {"fresh": evaluate(easy, {}),
                     "trained": evaluate(easy, policy.scores)},
            "hard": {"fresh": evaluate(hard, {}, budget=HARD_BUDGET),
                     "trained": evaluate(hard, policy.scores,
                                         budget=HARD_BUDGET)},
            "expert": {"fresh": evaluate(expert, {}, budget=EXPERT_BUDGET),
                       "trained": evaluate(expert, policy.scores,
                                           budget=EXPERT_BUDGET)},
            "insertion": {"fresh": evaluate(insertion, {},
                                            budget=INSERTION_BUDGET),
                          "trained": evaluate(insertion, policy.scores,
                                              budget=INSERTION_BUDGET)},
            "combo": {"fresh": evaluate(combo, {}, budget=COMBO_BUDGET),
                      "trained": evaluate(combo, policy.scores,
                                          budget=COMBO_BUDGET)},
            "triple": {"fresh": evaluate(triple, {}, budget=TRIPLE_BUDGET),
                       "trained": evaluate(triple, policy.scores,
                                           budget=TRIPLE_BUDGET)},
            "cleaning": {"fresh": evaluate_clean(clean, {}),
                         "trained": evaluate_clean(clean, cleaning.scores)},
        }
        per_seed[str(seed)] = row
        for name in collected:
            for who in ("fresh", "trained"):
                collected[name][who].append(row[name][who])
    return {
        "seeds": seeds,
        "policy_generation": policy.generation,
        "cleaning_generation": cleaning.generation,
        "per_seed": per_seed,
        "summary": {name: {who: _summarise(collected[name][who])
                           for who in ("fresh", "trained")}
                    for name in collected},
        "notes": ("Cleaning is seed-invariant: example features per "
                  "family do not change with the seed, so policy "
                  "ranking and tries per family do not either."),
    }


# ----------------------------------------------------------- failure analysis
def _analyse_tasks(tasks: list[Task], policy_scores: dict,
                   budget: int) -> tuple[dict, list[dict]]:
    per_kind: dict[str, dict] = {}
    failures: list[dict] = []
    for task in tasks:
        att = attempt(task.buggy_code, task.checks, policy_scores, budget)
        bucket = per_kind.setdefault(
            task.bug_kind, {"tasks": 0, "solved": 0, "total_tries": 0})
        bucket["tasks"] += 1
        bucket["solved"] += 1 if att.success else 0
        bucket["total_tries"] += len(att.tried)
        if att.success:
            continue
        ordered = order_candidates(candidates(task.buggy_code),
                                   features_of(task.buggy_code),
                                   policy_scores)
        winner_ranks = [i for i, c in enumerate(ordered)
                        if run_checks(c.code, task.checks)]
        best_partial = max((partial_passed(c.code, task.checks)
                            for c in ordered), default=0)
        if winner_ranks:
            reason = "single_fix_exists_but_not_reached"
        elif best_partial == len(task.checks) - 1:
            reason = "needs_two_fixes_pair_not_found"
        else:
            reason = "no_single_fix_and_no_close_half_fix"
        failures.append({
            "name": task.name,
            "bug_kind": task.bug_kind,
            "budget": budget,
            "candidates": len(ordered),
            "winning_single_rank": winner_ranks[0] if winner_ranks else None,
            "best_single_partial": f"{best_partial}/{len(task.checks)}",
            "reason": reason,
        })
    for bucket in per_kind.values():
        bucket["avg_tries"] = round(bucket.pop("total_tries")
                                    / bucket["tasks"], 2)
    return per_kind, failures


def failure_analysis(seeds: list[int] = SEEDS, easy_count: int = 120,
                     hard_count: int = 90, expert_count: int = 90) -> dict:
    """Where the trained agent still fails, per bug family, with the
    mechanical reason for each failure (winner rank / needs two fixes).
    Bug labels are used only here, for reporting -- never by the agent."""
    policy = Policy("policy.json")
    per_kind: dict[str, dict] = {}
    failures: list[dict] = []
    for seed in seeds:
        for tasks, budget in (
                (generate("heldout", easy_count, seed=seed + 2000), 6),
                (generate_hard("heldout", hard_count, seed=seed + 3000),
                 HARD_BUDGET),
                (generate_expert("heldout", expert_count,
                                 seed=seed + 4000), EXPERT_BUDGET)):
            kinds, fails = _analyse_tasks(tasks, policy.scores, budget)
            for kind, bucket in kinds.items():
                total = per_kind.setdefault(
                    kind, {"tasks": 0, "solved": 0, "weighted_tries": 0.0})
                total["tasks"] += bucket["tasks"]
                total["solved"] += bucket["solved"]
                total["weighted_tries"] += bucket["avg_tries"] * bucket["tasks"]
            failures.extend(fails)
    for bucket in per_kind.values():
        bucket["avg_tries"] = round(bucket.pop("weighted_tries")
                                    / bucket["tasks"], 2)
    reasons: dict[str, int] = {}
    for fail in failures:
        reasons[fail["reason"]] = reasons.get(fail["reason"], 0) + 1
    return {
        "seeds": seeds,
        "policy_generation": policy.generation,
        "per_bug_kind": dict(sorted(per_kind.items())),
        "failure_reasons": reasons,
        "failures": failures,
    }


# ------------------------------------------------------- confidence / abstain
@dataclass
class Assessment:
    status: str                 # "solved" | "abstained" | "failed"
    confidence: float           # 1 / (# single fixes passing the checks)
    attempt: Attempt
    alternatives: list[Candidate] = field(default_factory=list)


def passing_single_fixes(code: str, checks: list[tuple[str, object]],
                         policy_scores: dict,
                         exclude_code: str | None = None) -> list[Candidate]:
    """Every single-change fix that passes the given checks, policy
    order first. More than one means the checks do not determine the
    fix -- the extra ones are the ambiguity the agent must not hide."""
    ordered = order_candidates(candidates(code), features_of(code),
                               policy_scores)
    return [c for c in ordered
            if c.code != exclude_code and run_checks(c.code, checks)]


def assess_fix(code: str, checks: list[tuple[str, object]],
               policy_scores: dict, budget: int = HARD_BUDGET,
               min_confidence: float = DEFAULT_MIN_CONFIDENCE) -> Assessment:
    """Attempt a repair, then judge whether the checks actually pinned
    the fix down. If other single fixes also pass and confidence falls
    below the threshold, abstain: return the alternatives so the user
    can add a check that separates them, instead of silently guessing.
    The ambiguity scan enumerates all single-fix candidates, beyond the
    repair budget -- it is a judgement about the checks, not a search."""
    att = attempt(code, checks, policy_scores, budget)
    if not att.success:
        return Assessment("failed", 0.0, att, [])
    if not att.tried:
        return Assessment("solved", 1.0, att, [])   # already correct
    alternatives = passing_single_fixes(code, checks, policy_scores,
                                        exclude_code=att.code)
    confidence = round(1.0 / (1 + len(alternatives)), 4)
    status = "solved" if confidence >= min_confidence else "abstained"
    return Assessment(status, confidence, att, alternatives)


def selective_prediction(split: str = "heldout",
                         seeds: list[int] = SEEDS,
                         checks_shown: int = 1,
                         easy_count: int = 120,
                         hard_count: int = 90) -> dict:
    """Measure abstention: show the agent only the first `checks_shown`
    checks, let it pick its top passing single fix, then judge that fix
    on ALL checks. Report coverage vs wrong-fix rate per confidence
    threshold. Tasks where no single fix passes the shown checks are
    counted separately (two-bug programs) and excluded from coverage."""
    policy = Policy("policy.json")
    rows: list[tuple[float, bool]] = []   # (confidence, top fix truly ok)
    no_single = 0
    for seed in seeds:
        offset = 2000 if split == "heldout" else 0
        tasks = (generate(split, easy_count, seed=seed + offset)
                 + generate_hard(split, hard_count,
                                 seed=seed + offset + 1000))
        for task in tasks:
            shown = task.checks[:checks_shown]
            passing = passing_single_fixes(task.buggy_code, shown,
                                           policy.scores)
            if not passing:
                no_single += 1
                continue
            rows.append((1.0 / len(passing),
                         run_checks(passing[0].code, task.checks)))
    thresholds = {}
    for threshold in (0.0, 0.25, 0.34, 1.0):
        answered = [ok for conf, ok in rows if conf >= threshold]
        wrong = sum(1 for ok in answered if not ok)
        thresholds[str(threshold)] = {
            "coverage": len(answered),
            "of": len(rows),
            "wrong": wrong,
            "wrong_rate": round(wrong / len(answered), 4) if answered else None,
        }
    return {"split": split, "seeds": seeds, "checks_shown": checks_shown,
            "tasks_with_passing_single": len(rows),
            "no_single_fix_passes_shown": no_single,
            "thresholds": thresholds}


def abstention_experiment() -> dict:
    """Threshold chosen on validation, reported on held-out, for weak
    (1 check), medium (2 checks) and full (5 checks) judging."""
    return {
        "default_min_confidence": DEFAULT_MIN_CONFIDENCE,
        "confidence_definition": ("1 / (number of single fixes passing "
                                  "the shown checks); ambiguity, not a "
                                  "probability of correctness"),
        # Validation seeds offset from both training and the gate's
        # validation set, so the threshold is not tuned on either.
        "validation": [selective_prediction(
            "validation", seeds=[7000 + s for s in SEEDS], checks_shown=k)
            for k in (1, 2, 5)],
        "heldout": [selective_prediction("heldout", checks_shown=k)
                    for k in (1, 2, 5)],
    }
