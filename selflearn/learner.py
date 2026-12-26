"""Training loop with a validation gate (the Darwin-Godel-Machine idea,
small and honest): a new policy generation is kept only if it beats the
old one on validation tasks. Otherwise it is rolled back."""
from __future__ import annotations

import json
from pathlib import Path

from .agent import Policy, attempt, context_of
from .tasks import Task, generate, generate_hard

BUDGET = 6  # repairs per task on the single-bug benchmark
HARD_BUDGET = 40  # two-bug tasks need room for beam search; stated openly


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
        for task in generate("train", train_count, seed=seed + round_no):
            att = attempt(task.buggy_code, task.checks, policy.scores, budget=60)
            policy.learn_from(context_of(task.buggy_code), att)
        for task in generate_hard("train", train_count * 3 // 4,
                                  seed=seed + 500 + round_no):
            att = attempt(task.buggy_code, task.checks, policy.scores, budget=80)
            policy.learn_from(context_of(task.buggy_code), att)
        after = validate(policy.scores)
        kept = after["solved"] >= before["solved"]
        if kept:
            policy.generation += 1
            Path(archive_dir).mkdir(exist_ok=True)
            (Path(archive_dir) / f"policy_gen{policy.generation}.json").write_text(
                json.dumps({"generation": policy.generation, "scores": policy.scores,
                            "validation": after}, indent=2) + "\n")
        else:
            policy.restore(before_scores)  # rollback: worse generation dies
        entry = {"round": round_no, "validation_before": before,
                 "validation_after": after, "kept": kept,
                 "generation": policy.generation}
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
