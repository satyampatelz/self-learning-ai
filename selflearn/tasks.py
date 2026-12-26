"""Benchmark tasks: correct program -> inject one bug -> agent must repair.

Train / validation / held-out use disjoint parameter ranges and different
function names, so held-out success means the policy generalised, not that
it memorised answers. The bug label is never given to the agent.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .agent import SAFE_BUILTINS, candidates


@dataclass
class Task:
    name: str
    buggy_code: str
    checks: list[tuple[str, object]]
    bug_kind: str  # for reporting only; never passed to the agent


def _make(rng: random.Random, family: str, split: str) -> tuple[str, str, list] | None:
    """Return (function name, correct code, check inputs) for one family."""
    lo, hi = {"train": (2, 40), "validation": (41, 70), "heldout": (71, 120)}[split]
    a, b = rng.randint(lo, hi), rng.randint(2, 9)
    suffix = {"train": "a", "validation": "b", "heldout": "z"}[split]

    if family == "compare":
        name = f"is_big_{suffix}{a}"
        code = f"def {name}(x):\n    y = x + {b}\n    return y >= {a}\n"
        inputs = [a - b - 1, a - b, a - b + 1, 0, a + 5]
    elif family == "bool":
        name = f"allowed_{suffix}{a}"
        code = (f"def {name}(age, score):\n    ok = age >= {a % 30 + 10}\n"
                f"    return ok and score > {b * 10}\n")
        inputs = [(a % 30 + 10, b * 10 + 1), (a % 30 + 9, b * 10 + 1),
                  (a % 30 + 10, b * 10), (99, 99), (0, 0)]
        return name, code, inputs
    elif family == "loop":
        name = f"sum_upto_{suffix}{a}"
        code = (f"def {name}(n):\n    total = 0\n"
                f"    for i in range(1, n + 1):\n        total += i * {b}\n"
                f"    return total\n")
        inputs = [0, 1, 3, 5, a % 7 + 2]
    elif family == "arith":
        name = f"bill_{suffix}{a}"
        code = f"def {name}(qty):\n    price = {a}\n    return qty * price + {b}\n"
        inputs = [0, 1, 2, 5, b]
    else:
        return None
    return name, code, inputs


def _checks(name: str, correct_code: str, inputs: list) -> list[tuple[str, object]]:
    namespace: dict = {}
    exec(compile(correct_code, "<correct>", "exec"), {"__builtins__": SAFE_BUILTINS}, namespace)
    fn = namespace[name]
    checks = []
    for inp in inputs:
        if isinstance(inp, tuple):
            checks.append((f"{name}{inp!r}", fn(*inp)))
        else:
            checks.append((f"{name}({inp!r})", fn(inp)))
    return checks


# Which bug to inject per family. The agent is not told this.
_BUG_FOR_FAMILY = {
    "compare": "compare_flip",
    "bool": "bool_swap",
    "loop": "const_minus1",
    "arith": "arith_swap",
}


def generate(split: str, count: int, seed: int) -> list[Task]:
    rng = random.Random(seed)
    families = list(_BUG_FOR_FAMILY)
    tasks: list[Task] = []
    seen: set[str] = set()
    attempts = 0
    while len(tasks) < count and attempts < count * 50:
        attempts += 1
        family = families[len(tasks) % len(families)]
        made = _make(rng, family, split)
        if made is None:
            continue
        name, correct_code, inputs = made
        if name in seen:
            continue
        seen.add(name)
        checks = _checks(name, correct_code, inputs)
        bug_kind = _BUG_FOR_FAMILY[family]
        # Inject the bug: pick a mutation of the wanted kind that actually
        # breaks at least one check (otherwise it is not a bug).
        from .agent import run_checks
        options = [c for c in candidates(correct_code)
                   if c.kind == bug_kind and not run_checks(c.code, checks)]
        if not options:
            continue
        buggy = rng.choice(options)
        tasks.append(Task(name, buggy.code, checks, bug_kind))
    return tasks
