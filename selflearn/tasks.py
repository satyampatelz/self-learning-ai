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


def _inject(rng: random.Random, code: str, checks: list, kind: str,
            exclude_node: int | None = None):
    """One bug of the given kind that actually breaks a check.
    Shuffling first and taking the first breaking option is uniform
    among breaking options, without testing every candidate."""
    from .agent import run_checks
    options = [c for c in candidates(code)
               if c.kind == kind and c.node_index != exclude_node]
    rng.shuffle(options)
    for option in options:
        if not run_checks(option.code, checks):
            return option
    return None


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
        # Inject the bug: a mutation of the wanted kind that actually
        # breaks at least one check (otherwise it is not a bug).
        buggy = _inject(rng, correct_code, checks, bug_kind)
        if buggy is None:
            continue
        tasks.append(Task(name, buggy.code, checks, bug_kind))
    return tasks


# --- Harder families (round 2) -------------------------------------------
# wrong_var: code uses the wrong variable. nested: a negated condition
# inside nested ifs. two_bug: two independent bugs in one program, so no
# single fix can pass -- the agent needs its beam search. Same split
# discipline as above: disjoint parameter ranges and name suffixes.

def _make_hard(rng: random.Random, family: str, split: str,
               index: int) -> tuple[str, str, list, tuple[str, ...]] | None:
    lo, hi = {"train": (2, 40), "validation": (41, 70), "heldout": (71, 120)}[split]
    a, b = rng.randint(lo, hi), rng.randint(2, 9)
    suffix = {"train": "a", "validation": "b", "heldout": "z"}[split]

    if family == "wrong_var":
        name = f"total_{suffix}{a}"
        code = (f"def {name}(price, qty, discount):\n"
                f"    subtotal = price * qty\n"
                f"    tax = qty * {b}\n"
                f"    return subtotal + tax - discount\n")
        inputs = [(a, 2, b), (10, 3, 5), (20, 1, 0), (5, 4, 3), (a, 1, a)]
        return name, code, inputs, ("var_swap",)
    if family == "nested":
        name = f"grade_{suffix}{a}"
        threshold = a % 50 + 40
        code = (f"def {name}(score, attendance):\n"
                f"    if score >= {threshold}:\n"
                f"        if attendance >= {b * 10}:\n"
                f"            return 2\n"
                f"        return 1\n"
                f"    return 0\n")
        inputs = [(threshold, b * 10), (threshold, b * 10 - 1),
                  (threshold - 1, 99), (99, 99), (0, 0)]
        return name, code, inputs, ("negate_condition",)
    if family == "two_bug":
        template = index % 4
        if template == 0:  # arithmetic + boundary
            name = f"payout_{suffix}{a}"
            limit = a % 30 + 10
            code = (f"def {name}(hours):\n"
                    f"    base = hours * {b}\n"
                    f"    if hours >= {limit}:\n"
                    f"        return base + {a}\n"
                    f"    return base\n")
            inputs = [0, 2, limit - 1, limit, limit + 5]
            return name, code, inputs, ("arith_swap", "compare_flip")
        if template == 1:  # boolean + boundary
            name = f"allowed_{suffix}{a}"
            age_min = a % 30 + 10
            code = (f"def {name}(age, score):\n"
                    f"    ok = age >= {age_min}\n"
                    f"    return ok and score > {b * 10}\n")
            inputs = [(age_min, b * 10 + 1), (age_min - 1, b * 10 + 1),
                      (age_min, b * 10), (99, 99), (0, 0)]
            return name, code, inputs, ("bool_swap", "compare_flip")
        if template == 2:  # loop bound + accumulator direction
            name = f"sum_upto_{suffix}{a}"
            code = (f"def {name}(n):\n    total = 0\n"
                    f"    for i in range(1, n + 1):\n        total += i * {b}\n"
                    f"    return total\n")
            inputs = [0, 1, 3, 5, a % 7 + 2]
            return name, code, inputs, ("const_minus1", "aug_assign_swap")
        # wrong variable + boundary
        name = f"final_{suffix}{a}"
        code = (f"def {name}(price, qty, discount):\n"
                f"    subtotal = price * qty\n"
                f"    if subtotal >= {a}:\n"
                f"        return subtotal - discount\n"
                f"    return subtotal\n")
        inputs = [(a, 1, 10), (a - 1, 1, 10), (10, 2, 5), (50, 3, 20), (1, 1, 0)]
        return name, code, inputs, ("var_swap", "compare_flip")
    return None


def generate_hard(split: str, count: int, seed: int) -> list[Task]:
    rng = random.Random(seed)
    families = ["wrong_var", "nested", "two_bug"]
    tasks: list[Task] = []
    seen: set[str] = set()
    attempts = 0
    while len(tasks) < count and attempts < count * 50:
        attempts += 1
        family = families[len(tasks) % len(families)]
        made = _make_hard(rng, family, split, len(tasks) // len(families))
        if made is None:
            continue
        name, correct_code, inputs, bug_kinds = made
        if name in seen:
            continue
        seen.add(name)
        checks = _checks(name, correct_code, inputs)
        first = _inject(rng, correct_code, checks, bug_kinds[0])
        if first is None:
            continue
        buggy_code = first.code
        if len(bug_kinds) == 2:
            # Second bug on a different node, and it must not undo the
            # first (final code still broken, different from correct).
            second = _inject(rng, buggy_code, checks, bug_kinds[1],
                             exclude_node=first.node_index)
            if second is None or second.code == correct_code:
                continue
            buggy_code = second.code
        tasks.append(Task(name, buggy_code, checks, "+".join(bug_kinds)))
    return tasks


# --- Expert families (round 7) ------------------------------------------
# The easy+hard families saturated (450/450 cross-seed), so these need
# fix kinds the agent did not have before round 7: operand order
# (`discount - subtotal`), comparison direction (`score > limit` where
# `<` was meant -- a boundary flip cannot fix it), and min/max confusion
# (capping with max() instead of min()). Same split discipline: disjoint
# parameter ranges and name suffixes; the bug label is never given out.

def _make_expert(rng: random.Random, family: str,
                 split: str) -> tuple[str, str, list, str] | None:
    lo, hi = {"train": (2, 40), "validation": (41, 70), "heldout": (71, 120)}[split]
    a, b = rng.randint(lo, hi), rng.randint(2, 9)
    suffix = {"train": "a", "validation": "b", "heldout": "z"}[split]

    if family == "operand":
        name = f"net_{suffix}{a}"
        code = (f"def {name}(price, qty, discount):\n"
                f"    subtotal = price * qty\n"
                f"    tax = subtotal // {b}\n"
                f"    gross = subtotal + tax\n"
                f"    saving = discount + qty\n"
                f"    after = gross - saving\n"
                f"    fee = qty * {b} + price\n"
                f"    due = after - fee\n"
                f"    return due + tax\n")
        # Enough varied inputs that a coincidental wrong-variable fix
        # cannot pass them all (measured: with 5 inputs it could, and
        # training then rewarded var_swap for an operand bug).
        inputs = [(a, 2, b), (10, 3, 5), (20, 1, 0), (5, 4, 3), (a, 1, a),
                  (7, 5, 11), (30, 2, 7), (3, 9, 4)]
        return name, code, inputs, "operand_swap"
    if family == "direction":
        name = f"band_{suffix}{a}"
        threshold = a % 50 + 30
        code = (f"def {name}(score, bonus):\n"
                f"    total = score + bonus\n"
                f"    low = total < {threshold}\n"
                f"    high = total > {threshold + b * 10}\n"
                f"    top = total > {threshold + b * 20}\n"
                f"    if low:\n        return 0\n"
                f"    if top:\n        return 3\n"
                f"    if high:\n        return 2\n"
                f"    return 1\n")
        inputs = [(threshold - 6, 5), (threshold - 1, 0), (threshold, 0),
                  (threshold - 4, 5), (threshold + b * 10 - 1, 0),
                  (threshold + b * 10, 0), (threshold + b * 10 - 3, 4),
                  (threshold + b * 20, 0), (threshold + b * 20 + 1, 0),
                  (0, 0)]
        return name, code, inputs, "compare_direction"
    if family == "minmax":
        name = f"capped_{suffix}{a}"
        # Cap well above the floors in every split (train a is small;
        # a cap below boosted's floor makes capped constant and lets
        # spurious fixes pass -- measured). boosted's floor (b+10)
        # must also exceed floored's (b), otherwise bypassing boosted
        # with a wrong-variable fix passes every check.
        cap = a + 60
        code = (f"def {name}(score, bonus, penalty):\n"
                f"    total = score + bonus - penalty\n"
                f"    boosted = max(total, {b + 10})\n"
                f"    capped = min(boosted, {cap})\n"
                f"    floored = max(capped - bonus, {b})\n"
                f"    adjusted = min(floored + bonus, {cap + b})\n"
                f"    return adjusted - penalty\n")
        inputs = [(cap + 10, 5, 3), (cap - 10, 5, 3), (0, 0, 0), (1, 1, 9),
                  (cap, b, 2), (cap + 30, 1, 20), (2, 3, 50),
                  (cap - 2, 20, 1), (0, 20, 30)]
        return name, code, inputs, "minmax_swap"
    return None


def generate_expert(split: str, count: int, seed: int) -> list[Task]:
    rng = random.Random(seed)
    families = ["operand", "direction", "minmax"]
    tasks: list[Task] = []
    seen: set[str] = set()
    attempts = 0
    while len(tasks) < count and attempts < count * 50:
        attempts += 1
        family = families[len(tasks) % len(families)]
        made = _make_expert(rng, family, split)
        if made is None:
            continue
        name, correct_code, inputs, bug_kind = made
        if name in seen:
            continue
        seen.add(name)
        checks = _checks(name, correct_code, inputs)
        buggy = _inject(rng, correct_code, checks, bug_kind)
        if buggy is None:
            continue
        tasks.append(Task(name, buggy.code, checks, bug_kind))
    return tasks


# --- Insertion families (round 9) ---------------------------------------
# The honest limit found in round 8: fixes mutated tokens already in
# the file, so `range(1, n)` could never become `range(1, n + 1)` --
# the `+ 1` was never there. Round 9 adds insert_plus1/insert_minus1
# (wrap an expression in `expr + 1` / `expr - 1`). Bug injection here
# is the reverse: the buggy program is the correct one with the
# inserted piece removed, so templates give both versions directly.
# Checks are varied enough that a coincidental token mutation (e.g.
# const-1 on a threshold) cannot pass them all.

def _make_insertion(rng: random.Random, family: str,
                    split: str) -> tuple[str, str, str, list, str] | None:
    lo, hi = {"train": (2, 40), "validation": (41, 70), "heldout": (71, 120)}[split]
    a, b = rng.randint(lo, hi), rng.randint(2, 9)
    suffix = {"train": "a", "validation": "b", "heldout": "z"}[split]

    if family == "range_bound":
        name = f"sum_upto_{suffix}{a}"
        correct = (f"def {name}(n):\n    total = 0\n"
                   f"    for i in range(1, n + 1):\n"
                   f"        total += i * {b}\n"
                   f"    return total\n")
        buggy = correct.replace("range(1, n + 1)", "range(1, n)")
        inputs = [0, 1, 3, 5, a % 7 + 2]
        return name, correct, buggy, inputs, "insert_plus1"
    if family == "return_plus":
        name = f"with_fee_{suffix}{a}"
        correct = (f"def {name}(price, qty):\n"
                   f"    subtotal = price * qty\n"
                   f"    tax = subtotal // {b}\n"
                   f"    total = subtotal + tax\n"
                   f"    return total + 1\n")
        buggy = correct.replace("return total + 1", "return total")
        inputs = [(a, 2), (10, 3), (0, 5), (7, 1), (a, 1), (3, 9)]
        return name, correct, buggy, inputs, "insert_plus1"
    if family == "last_index":
        name = f"last_pos_{suffix}{a}"
        correct = (f"def {name}(items, extra):\n"
                   f"    count = len(items) + extra\n"
                   f"    if count > {b}:\n"
                   f"        return len(items) - 1\n"
                   f"    return count\n")
        buggy = correct.replace("return len(items) - 1",
                                "return len(items)")
        inputs = [([1, 2, 3], b), ([1], b + 5), ([], b + 1),
                  (list(range(b + 3)), 0), ([9, 8], 0), ([5], 0)]
        return name, correct, buggy, inputs, "insert_minus1"
    if family == "compare_plus":
        name = f"passes_{suffix}{a}"
        correct = (f"def {name}(score, limit, bonus):\n"
                   f"    total = score + bonus\n"
                   f"    if score + 1 >= limit:\n"
                   f"        return total\n"
                   f"    return score\n")
        buggy = correct.replace("if score + 1 >= limit:",
                                "if score >= limit:")
        inputs = [(a - 1, a, b), (a - 2, a, b), (a, a, 0),
                  (0, 1, 5), (10, 11, 3), (10, 12, 3)]
        return name, correct, buggy, inputs, "insert_plus1"
    return None


def generate_insertion(split: str, count: int, seed: int) -> list[Task]:
    rng = random.Random(seed)
    families = ["range_bound", "return_plus", "last_index", "compare_plus"]
    tasks: list[Task] = []
    seen: set[str] = set()
    attempts = 0
    while len(tasks) < count and attempts < count * 50:
        attempts += 1
        family = families[len(tasks) % len(families)]
        made = _make_insertion(rng, family, split)
        if made is None:
            continue
        name, correct_code, buggy_code, inputs, bug_kind = made
        if name in seen or buggy_code == correct_code:
            continue
        seen.add(name)
        checks = _checks(name, correct_code, inputs)
        from .agent import run_checks
        if run_checks(buggy_code, checks):
            continue  # not actually broken
        tasks.append(Task(name, buggy_code, checks, bug_kind))
    return tasks


# --- Combo families (round 10) ------------------------------------------
# Two bugs at once from the expert/insertion families: operand order +
# comparison direction, min/max + boundary, range insertion + accumulator
# direction, operand order + return insertion. Single-fix families are
# saturated cross-seed; these need the beam search to combine two
# different fix kinds neither of which passes alone. Templates give
# correct and buggy directly (insertion bugs cannot be injected by
# mutation). Checks varied so a coincidental single fix cannot pass.

def _make_combo(rng: random.Random, family: str,
                split: str) -> tuple[str, str, str, list, str] | None:
    lo, hi = {"train": (2, 40), "validation": (41, 70), "heldout": (71, 120)}[split]
    a, b = rng.randint(lo, hi), rng.randint(2, 9)
    suffix = {"train": "a", "validation": "b", "heldout": "z"}[split]

    if family == "operand_direction":
        name = f"net_band_{suffix}{a}"
        threshold = a % 50 + 30
        correct = (f"def {name}(price, qty, discount):\n"
                   f"    subtotal = price * qty\n"
                   f"    tax = subtotal // {b}\n"
                   f"    gross = subtotal + tax\n"
                   f"    saving = discount + qty\n"
                   f"    after = gross - saving\n"
                   f"    if after < {threshold}:\n"
                   f"        return after\n"
                   f"    return after + tax\n")
        buggy = (correct.replace("after = gross - saving",
                                 "after = saving - gross")
                        .replace(f"if after < {threshold}:",
                                 f"if after > {threshold}:"))
        inputs = [(a, 2, b), (10, 3, 5), (20, 1, 0), (5, 4, 3),
                  (a, 1, a), (7, 5, 11), (30, 2, 7), (3, 9, 4),
                  (1, 1, 0), (50, 2, 10)]
        return name, correct, buggy, inputs, "operand_swap+compare_direction"
    if family == "minmax_boundary":
        name = f"capped_band_{suffix}{a}"
        cap = a + 60
        correct = (f"def {name}(score, bonus, penalty):\n"
                   f"    total = score + bonus - penalty\n"
                   f"    boosted = max(total, {b + 10})\n"
                   f"    capped = min(boosted, {cap})\n"
                   f"    if capped >= {cap - b}:\n"
                   f"        return capped + bonus\n"
                   f"    return capped - penalty\n")
        buggy = (correct.replace("capped = min(boosted,",
                                 "capped = max(boosted,")
                        .replace(f"if capped >= {cap - b}:",
                                 f"if capped > {cap - b}:"))
        inputs = [(cap + 10, 5, 3), (cap - 10, 5, 3), (0, 0, 0),
                  (1, 1, 9), (cap - b, 2, 2), (cap - b - 5, 5, 0),
                  (cap + 30, 1, 20), (2, 3, 50), (cap - 2, 20, 1),
                  (0, 20, 30)]
        return name, correct, buggy, inputs, "minmax_swap+compare_flip"
    if family == "range_accumulator":
        name = f"sum_band_{suffix}{a}"
        correct = (f"def {name}(n, start):\n"
                   f"    total = start\n"
                   f"    for i in range(1, n + 1):\n"
                   f"        total += i * {b}\n"
                   f"    return total\n")
        buggy = (correct.replace("range(1, n + 1)", "range(1, n)")
                        .replace("total += i", "total -= i"))
        inputs = [(0, a), (1, 0), (3, 5), (5, b), (a % 7 + 2, 10),
                  (4, 100)]
        return name, correct, buggy, inputs, "insert_plus1+aug_assign_swap"
    if family == "operand_return":
        name = f"due_fee_{suffix}{a}"
        correct = (f"def {name}(price, qty, discount):\n"
                   f"    subtotal = price * qty\n"
                   f"    tax = subtotal // {b}\n"
                   f"    gross = subtotal + tax\n"
                   f"    saving = discount + qty\n"
                   f"    after = gross - saving\n"
                   f"    return after + 1\n")
        buggy = (correct.replace("after = gross - saving",
                                 "after = saving - gross")
                        .replace("return after + 1", "return after"))
        inputs = [(a, 2, b), (10, 3, 5), (20, 1, 0), (5, 4, 3),
                  (a, 1, a), (7, 5, 11), (30, 2, 7), (3, 9, 4)]
        return name, correct, buggy, inputs, "operand_swap+insert_plus1"
    return None


def generate_combo(split: str, count: int, seed: int) -> list[Task]:
    rng = random.Random(seed)
    families = ["operand_direction", "minmax_boundary",
                "range_accumulator", "operand_return"]
    tasks: list[Task] = []
    seen: set[str] = set()
    attempts = 0
    while len(tasks) < count and attempts < count * 50:
        attempts += 1
        family = families[len(tasks) % len(families)]
        made = _make_combo(rng, family, split)
        if made is None:
            continue
        name, correct_code, buggy_code, inputs, bug_kind = made
        if name in seen or buggy_code == correct_code:
            continue
        seen.add(name)
        checks = _checks(name, correct_code, inputs)
        from .agent import run_checks
        if run_checks(buggy_code, checks):
            continue
        tasks.append(Task(name, buggy_code, checks, bug_kind))
    return tasks


# --- Triple families (round 11) -----------------------------------------
# Three bugs at once. Depth-2 beam search cannot reach these at any
# budget; round 11 adds a depth-3 stage expanding the best pair
# results with a third fix. Templates give correct/buggy directly.

def _make_triple(rng: random.Random, family: str,
                 split: str) -> tuple[str, str, str, list, str] | None:
    lo, hi = {"train": (2, 40), "validation": (41, 70), "heldout": (71, 120)}[split]
    a, b = rng.randint(lo, hi), rng.randint(2, 9)
    suffix = {"train": "a", "validation": "b", "heldout": "z"}[split]

    if family == "operand_direction_return":
        name = f"net_fee_{suffix}{a}"
        threshold = a % 50 + 30
        correct = (f"def {name}(price, qty, discount):\n"
                   f"    subtotal = price * qty\n"
                   f"    tax = subtotal // {b}\n"
                   f"    gross = subtotal + tax\n"
                   f"    saving = discount + qty\n"
                   f"    after = gross - saving\n"
                   f"    if after < {threshold}:\n"
                   f"        return after + 1\n"
                   f"    return after + tax\n")
        buggy = (correct.replace("after = gross - saving",
                                 "after = saving - gross")
                        .replace(f"if after < {threshold}:",
                                 f"if after > {threshold}:")
                        .replace("return after + 1", "return after"))
        inputs = [(a, 2, b), (10, 3, 5), (20, 1, 0), (5, 4, 3),
                  (a, 1, a), (7, 5, 11), (30, 2, 7), (3, 9, 4),
                  (1, 1, 0), (50, 2, 10)]
        return (name, correct, buggy, inputs,
                "operand_swap+compare_direction+insert_plus1")
    if family == "range_accumulator_boundary":
        name = f"sum_gate_{suffix}{a}"
        correct = (f"def {name}(n, start):\n"
                   f"    total = start\n"
                   f"    for i in range(1, n + 1):\n"
                   f"        total += i * {b}\n"
                   f"    if total >= {a}:\n"
                   f"        return total\n"
                   f"    return start\n")
        buggy = (correct.replace("range(1, n + 1)", "range(1, n)")
                        .replace("total += i", "total -= i")
                        .replace(f"if total >= {a}:", f"if total > {a}:"))
        inputs = [(0, a), (1, 0), (3, 5), (5, b), (a % 7 + 2, 10),
                  (4, 100), (2, a - 2 * b), (6, 0)]
        return (name, correct, buggy, inputs,
                "insert_plus1+aug_assign_swap+compare_flip")
    if family == "minmax_boundary_bool":
        name = f"capped_ok_{suffix}{a}"
        cap = a + 60
        correct = (f"def {name}(score, bonus, penalty):\n"
                   f"    total = score + bonus - penalty\n"
                   f"    boosted = max(total, {b + 10})\n"
                   f"    capped = min(boosted, {cap})\n"
                   f"    ok = capped >= {cap - b} and bonus > 0\n"
                   f"    if ok:\n"
                   f"        return capped + bonus\n"
                   f"    return capped - penalty\n")
        buggy = (correct.replace("capped = min(boosted,",
                                 "capped = max(boosted,")
                        .replace(f"capped >= {cap - b}",
                                 f"capped > {cap - b}")
                        .replace("and bonus > 0", "or bonus > 0"))
        inputs = [(cap + 10, 5, 3), (cap - 10, 5, 3), (0, 0, 0),
                  (1, 1, 9), (cap - b, 2, 2), (cap - b, 0, 2),
                  (cap + 30, 1, 20), (2, 3, 50), (cap - 2, 20, 1),
                  (0, 20, 30)]
        return (name, correct, buggy, inputs,
                "minmax_swap+compare_flip+bool_swap")
    if family == "operand_minmax_return":
        name = f"due_cap_{suffix}{a}"
        cap = a + 80
        correct = (f"def {name}(price, qty, discount):\n"
                   f"    subtotal = price * qty\n"
                   f"    tax = subtotal // {b}\n"
                   f"    gross = subtotal + tax\n"
                   f"    saving = discount + qty\n"
                   f"    after = gross - saving\n"
                   f"    capped = min(after, {cap})\n"
                   f"    return capped + 1\n")
        buggy = (correct.replace("after = gross - saving",
                                 "after = saving - gross")
                        .replace("capped = min(after,",
                                 "capped = max(after,")
                        .replace("return capped + 1", "return capped"))
        inputs = [(a, 2, b), (10, 3, 5), (20, 1, 0), (5, 4, 3),
                  (a, 1, a), (7, 5, 11), (30, 2, 7), (3, 9, 4),
                  (60, 3, 5), (1, 1, 0)]
        return (name, correct, buggy, inputs,
                "operand_swap+minmax_swap+insert_plus1")
    return None


def generate_triple(split: str, count: int, seed: int) -> list[Task]:
    rng = random.Random(seed)
    families = ["operand_direction_return", "range_accumulator_boundary",
                "minmax_boundary_bool", "operand_minmax_return"]
    tasks: list[Task] = []
    seen: set[str] = set()
    attempts = 0
    while len(tasks) < count and attempts < count * 50:
        attempts += 1
        family = families[len(tasks) % len(families)]
        made = _make_triple(rng, family, split)
        if made is None:
            continue
        name, correct_code, buggy_code, inputs, bug_kind = made
        if name in seen or buggy_code == correct_code:
            continue
        seen.add(name)
        checks = _checks(name, correct_code, inputs)
        from .agent import run_checks
        if run_checks(buggy_code, checks):
            continue
        tasks.append(Task(name, buggy_code, checks, bug_kind))
    return tasks
