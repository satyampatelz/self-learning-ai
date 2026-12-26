"""Training loop with a validation gate (the Darwin-Godel-Machine idea,
small and honest): a new policy generation is kept only if it beats the
old one on validation tasks. Otherwise it is rolled back."""
from __future__ import annotations

import json
from pathlib import Path

from .agent import Policy, attempt, context_of
from .tasks import Task, generate

BUDGET = 6  # repairs the agent may try per task when being tested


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


def train(policy: Policy, rounds: int = 3, train_count: int = 120,
          seed: int = 7, archive_dir: str | Path = "archive") -> list[dict]:
    validation = generate("validation", 80, seed=seed + 1000)
    log = []
    for round_no in range(1, rounds + 1):
        before_scores = policy.snapshot()
        before = evaluate(validation, before_scores)
        # Learn: explore with a big budget so the agent can find the fix
        # and learn from which kind of fix it was.
        for task in generate("train", train_count, seed=seed + round_no):
            att = attempt(task.buggy_code, task.checks, policy.scores, budget=60)
            policy.learn_from(context_of(task.buggy_code), att)
        after = evaluate(validation, policy.scores)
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
    """Fresh agent vs trained agent on held-out tasks neither has seen."""
    heldout = generate("heldout", 120, seed=seed + 2000)
    fresh = evaluate(heldout, {})
    policy = Policy("policy.json")
    trained = evaluate(heldout, policy.scores)
    return {"heldout_tasks": len(heldout), "fresh_agent": fresh,
            "trained_agent": trained, "policy_generation": policy.generation}
