"""Training loop with a validation gate (the Darwin-Godel-Machine idea,
small and honest): a new policy generation is kept only if it beats the
old one on validation tasks. Otherwise it is rolled back."""
from __future__ import annotations

import json
from pathlib import Path

from .agent import Policy, attempt, features_of, kind_scores
from .tasks import Task, generate, generate_hard

BUDGET = 6  # repairs per task on the single-bug benchmark
HARD_BUDGET = 40  # two-bug tasks need room for beam search; stated openly
POOL_FACTOR = 3   # active learning: generate 3x practice, train on the
                  # slice the agent is most uncertain about (plus a
                  # diverse remainder so it does not narrow too early)


def evaluate(tasks: list[Task], policy_scores: dict, budget: int = BUDGET) -> dict:
    solved, total_tried = 0, 0
    for task in tasks:
        att = attempt(task.buggy_code, task.checks, policy_scores, budget)
        solved += 1 if att.success else 0
        total_tried += len(att.tried)
    return {
        "tasks": len(tasks),
        "solved": solved,
        "success_rate": round(solved / len(tasks), 4) if tasks else 0.0,
        "avg_tries": round(total_tried / len(tasks), 2) if tasks else 0.0,
        "budget": budget,
    }


def evaluate_all(policy_scores: dict, seed: int = 7) -> dict:
    """Single-bug held-out (budget 6) plus hard held-out (budget 40)."""
    easy = evaluate(generate("heldout", 120, seed=seed + 2000), policy_scores)
    hard = evaluate(generate_hard("heldout", 90, seed=seed + 3000),
                    policy_scores, budget=HARD_BUDGET)
    return {"easy": easy, "hard": hard,
            "solved": easy["solved"] + hard["solved"],
            "tasks": easy["tasks"] + hard["tasks"]}


def uncertainty(code: str, policy_scores: dict) -> float:
    """How unsure the agent is which fix kind this program needs: small
    margin between the best and second-best kind = high uncertainty.
    A program where no kind has learned weight yet is most uncertain."""
    scores = sorted(kind_scores(code, policy_scores).values(), reverse=True)
    if len(scores) < 2:
        return 1.0
    margin = scores[0] - scores[1]
    return round(1.0 / (1.0 + max(margin, 0.0))
                 + (0.25 if scores[0] <= 0 else 0.0), 4)


def select_active(pool: list[Task], count: int,
                  policy_scores: dict) -> tuple[list[Task], dict]:
    """Active learning (uncertainty sampling): train mostly on the
    practice tasks the agent is least sure about, keep a diverse
    remainder (evenly spaced through the rest) so easy families are
    not forgotten. Deterministic for a given policy."""
    ranked = sorted(pool, key=lambda t: (-uncertainty(t.buggy_code,
                                                      policy_scores),
                                         t.buggy_code))
    if len(ranked) <= count:
        selected = ranked
        active_picked = len(ranked)
    else:
        active_picked = min(count, (7 * count + 9) // 10)  # ceil(70%)
        rest = ranked[active_picked:]
        need = count - active_picked
        if need > 0:
            step = len(rest) / need
            diverse = [rest[int(i * step)] for i in range(need)]
        else:
            diverse = []
        selected = ranked[:active_picked] + diverse
    def mean_unc(tasks: list[Task]) -> float:
        if not tasks:
            return 0.0
        return round(sum(uncertainty(t.buggy_code, policy_scores)
                         for t in tasks) / len(tasks), 4)
    stats = {"pool": len(pool), "selected": len(selected),
             "active_picked": active_picked,
             "mean_uncertainty_pool": mean_unc(pool),
             "mean_uncertainty_selected": mean_unc(selected)}
    return selected, stats


def _practice_pool(generator, count: int, seed: int) -> list[Task]:
    """POOL_FACTOR x count distinct train-split tasks. Different seeds
    re-roll parameters and bug placement; dedupe by buggy code. Only the
    train split is ever pooled -- validation/held-out stay untouched."""
    pool: list[Task] = []
    seen: set[str] = set()
    for i in range(POOL_FACTOR):
        for task in generator("train", count, seed=seed + 1000 * i):
            if task.buggy_code not in seen:
                seen.add(task.buggy_code)
                pool.append(task)
    return pool


def train(policy: Policy, rounds: int = 3, train_count: int = 120,
          seed: int = 7, archive_dir: str | Path = "archive") -> list[dict]:
    validation_easy = generate("validation", 60, seed=seed + 1000)
    validation_hard = generate_hard("validation", 60, seed=seed + 1500)

    def validate(scores: dict) -> dict:
        easy = evaluate(validation_easy, scores)
        hard = evaluate(validation_hard, scores, budget=HARD_BUDGET)
        return {"easy": easy, "hard": hard,
                "solved": easy["solved"] + hard["solved"],
                "tasks": easy["tasks"] + hard["tasks"]}

    log = []
    for round_no in range(1, rounds + 1):
        before_scores = policy.snapshot()
        before = validate(before_scores)
        # Learn: explore with a big budget so the agent can find the fix
        # and learn from which kind of fix it was. Hard tasks (wrong
        # variable, nested condition, two bugs) train alongside easy ones.
        # Active learning: generate a 3x practice pool and train on the
        # tasks the current policy is most uncertain about (selection is
        # made once per round, before learning from any of them).
        easy_pool = _practice_pool(generate, train_count, seed + round_no)
        easy_tasks, easy_stats = select_active(easy_pool, train_count,
                                               policy.scores)
        hard_count = train_count * 3 // 4
        hard_pool = _practice_pool(generate_hard, hard_count,
                                   seed + 500 + round_no)
        hard_tasks, hard_stats = select_active(hard_pool, hard_count,
                                               policy.scores)
        recovered = 0

        def learn_task(task: Task, budget: int) -> None:
            # Active practice, second half: a task the agent fails at the
            # normal exploration budget is exactly where it needs to
            # learn, but a failure alone teaches nothing (the winning
            # fix was never found). Retry once with a much larger
            # exploration budget so the winning fix kind can be found
            # and rewarded. Benchmark budgets stay 6/40 -- only training
            # exploration is bigger, and that is stated openly.
            nonlocal recovered
            att = attempt(task.buggy_code, task.checks, policy.scores,
                          budget=budget)
            if not att.success:
                retry = attempt(task.buggy_code, task.checks, policy.scores,
                                budget=300)
                if retry.success:
                    att = retry
                    recovered += 1
            policy.learn_from(features_of(task.buggy_code), att)

        for task in easy_tasks:
            learn_task(task, budget=60)
        for task in hard_tasks:
            learn_task(task, budget=80)
        after = validate(policy.scores)
        # Gate: more solved wins; on a tie (validation can saturate --
        # round 6 reached 120/120, after which a solved-only gate kept
        # every generation and the policy drifted, held-out hard
        # 450 -> 445 of 450) the generation must also not need more
        # tries on validation than the one it replaces.
        def total_tries(result: dict) -> float:
            return (result["easy"]["avg_tries"] * result["easy"]["tasks"]
                    + result["hard"]["avg_tries"] * result["hard"]["tasks"])
        kept = (after["solved"] > before["solved"]
                or (after["solved"] == before["solved"]
                    and total_tries(after) <= total_tries(before)))
        if kept:
            policy.generation += 1
            Path(archive_dir).mkdir(exist_ok=True)
            (Path(archive_dir) / f"policy_gen{policy.generation}.json").write_text(
                json.dumps({"format": "feature-v2",
                            "generation": policy.generation, "scores": policy.scores,
                            "validation": after}, indent=2) + "\n")
        else:
            policy.restore(before_scores)  # rollback: worse generation dies
        entry = {"round": round_no, "validation_before": before,
                 "validation_after": after, "kept": kept,
                 "generation": policy.generation,
                 "active_learning": {"easy": easy_stats, "hard": hard_stats,
                                     "exploration_recovered": recovered}}
        policy.history.append(entry)
        log.append(entry)
    policy.save()
    return log


def benchmark(seed: int = 7) -> dict:
    """Fresh agent vs trained agent on held-out tasks neither has seen:
    single-bug tasks at budget 6 and hard tasks (wrong variable, nested
    condition, two bugs) at budget 40."""
    heldout = generate("heldout", 120, seed=seed + 2000)
    hard_heldout = generate_hard("heldout", 90, seed=seed + 3000)
    policy = Policy("policy.json")
    return {
        "heldout_tasks": len(heldout),
        "fresh_agent": evaluate(heldout, {}),
        "trained_agent": evaluate(heldout, policy.scores),
        "hard": {
            "heldout_tasks": len(hard_heldout),
            "budget": HARD_BUDGET,
            "fresh_agent": evaluate(hard_heldout, {}, budget=HARD_BUDGET),
            "trained_agent": evaluate(hard_heldout, policy.scores,
                                      budget=HARD_BUDGET),
        },
        "policy_generation": policy.generation,
    }
