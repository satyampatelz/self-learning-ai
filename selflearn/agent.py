"""A self-improving repair agent.

The agent does not train a foundation model. It does something smaller and
real: it tries to fix broken Python code, remembers which kind of fix worked
in which kind of situation, rewrites its own policy from that experience,
and only keeps a new policy generation if it scores better on validation
tasks it did not learn from.
"""
from __future__ import annotations

import ast
import copy
import functools
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

MUTATION_KINDS = [
    "arith_swap",
    "aug_assign_swap",
    "bool_swap",
    "compare_flip",
    "const_minus1",
    "const_plus1",
    "negate_condition",
    "var_swap",
]

_COMPARE_FLIP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE,
                 ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
_ARITH_SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv,
               ast.FloorDiv: ast.Mult, ast.Mod: ast.Mult, ast.Div: ast.Mult}


@dataclass
class Candidate:
    kind: str
    node_index: int
    detail: str
    code: str


@dataclass
class Attempt:
    success: bool
    code: str | None
    tried: list[str] = field(default_factory=list)   # kinds, in order tried
    winning_kind: str | None = None                  # "+"-joined if two fixes
    winning_kinds: list[str] = field(default_factory=list)


@functools.lru_cache(maxsize=4096)
def context_of(code: str) -> str:
    """Coarse situation signature. Deliberately does NOT include the bug
    label, so the agent cannot cheat by reading the answer."""
    tree = ast.parse(code)
    has_loop = any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(tree))
    has_bool = any(isinstance(n, ast.BoolOp) for n in ast.walk(tree))
    has_compare = any(isinstance(n, ast.Compare) for n in ast.walk(tree))
    if has_bool:
        return "bool"
    if has_loop:
        return "loop"
    if has_compare:
        return "compare"
    return "arith"


def _local_names(tree: ast.AST) -> list[str]:
    names: list[str] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.arg) and n.arg not in names:
            names.append(n.arg)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id not in names:
            names.append(n.id)
    return names


@functools.lru_cache(maxsize=8192)
def candidates(code: str) -> tuple[Candidate, ...]:
    """Every single-change repair the agent knows how to try.
    Cached: the same program is re-examined by fresh/trained agents and
    by validation before/after each generation."""
    tree = ast.parse(code)
    nodes = list(ast.walk(tree))
    names = _local_names(tree)
    out: list[Candidate] = []

    def emit(kind: str, idx: int, detail: str, mutate, undo) -> None:
        # Mutate the shared tree, unparse, then restore. Deep-copying the
        # whole AST per candidate was the training bottleneck.
        target = nodes[idx]
        mutate(target)
        try:
            code = ast.unparse(tree)
        except Exception:
            return
        finally:
            undo(target)
        out.append(Candidate(kind, idx, detail, code))

    for idx, node in enumerate(nodes):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE_FLIP:
            orig = node.ops
            emit("compare_flip", idx, f"flip {type(node.ops[0]).__name__}",
                 lambda t: setattr(t, "ops", [_COMPARE_FLIP[type(orig[0])]()]),
                 lambda t: setattr(t, "ops", orig))
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITH_SWAP:
            orig = node.op
            emit("arith_swap", idx, f"swap {type(node.op).__name__}",
                 lambda t: setattr(t, "op", _ARITH_SWAP[type(orig)]()),
                 lambda t: setattr(t, "op", orig))
        if isinstance(node, ast.AugAssign) and type(node.op) in (ast.Add, ast.Sub):
            orig = node.op
            emit("aug_assign_swap", idx, "swap +=/-=",
                 lambda t: setattr(t, "op", ast.Sub() if isinstance(orig, ast.Add) else ast.Add()),
                 lambda t: setattr(t, "op", orig))
        if isinstance(node, ast.BoolOp):
            orig = node.op
            emit("bool_swap", idx, "swap and/or",
                 lambda t: setattr(t, "op", ast.Or() if isinstance(orig, ast.And) else ast.And()),
                 lambda t: setattr(t, "op", orig))
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            orig = node.value
            emit("const_plus1", idx, f"{orig}->{orig + 1}",
                 lambda t: setattr(t, "value", orig + 1),
                 lambda t: setattr(t, "value", orig))
            emit("const_minus1", idx, f"{orig}->{orig - 1}",
                 lambda t: setattr(t, "value", orig - 1),
                 lambda t: setattr(t, "value", orig))
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            orig = node.id
            for other in names:
                if other != orig:
                    emit("var_swap", idx, f"use {other} instead of {orig}",
                         lambda t, o=other: setattr(t, "id", o),
                         lambda t: setattr(t, "id", orig))
        if isinstance(node, (ast.If, ast.While)):
            orig = node.test
            def _negate(t, orig=orig):
                if isinstance(orig, ast.UnaryOp) and isinstance(orig.op, ast.Not):
                    t.test = orig.operand
                else:
                    t.test = ast.UnaryOp(op=ast.Not(), operand=orig)
            emit("negate_condition", idx, "negate condition",
                 _negate, lambda t: setattr(t, "test", orig))
    # Different mutations can produce identical code; trying it twice
    # would waste budget, so keep only the first of each.
    seen: set[str] = set()
    unique: list[Candidate] = []
    for cand in out:
        if cand.code not in seen:
            seen.add(cand.code)
            unique.append(cand)
    return tuple(unique)


def order_candidates(cands, context: str, policy: dict) -> list[Candidate]:
    """Policy = learned score per (context, mutation kind). Unseen kinds
    score 0, so a fresh agent tries repairs in a fixed, dumb order."""
    scores = policy.get(context, {})
    return sorted(cands, key=lambda c: (-scores.get(c.kind, 0.0), c.node_index, c.kind))


SAFE_BUILTINS = {"range": range, "len": len, "sum": sum, "min": min,
                 "max": max, "abs": abs, "int": int, "float": float,
                 "bool": bool, "True": True, "False": False, "None": None}


def partial_passed(code: str, checks: list[tuple[str, object]]) -> int:
    """How many checks pass. Beam search uses this as its compass:
    a half-fixed program usually passes more checks than a broken one."""
    return _partial_passed_cached(code, tuple(checks))


@functools.lru_cache(maxsize=32768)
def _partial_passed_cached(code: str, checks: tuple) -> int:
    namespace: dict = {}
    try:
        exec(compile(code, "<candidate>", "exec"), {"__builtins__": SAFE_BUILTINS}, namespace)
    except Exception:
        return 0
    passed = 0
    for expr, expected in checks:
        try:
            if eval(expr, {"__builtins__": SAFE_BUILTINS}, namespace) == expected:
                passed += 1
        except Exception:
            pass
    return passed


def run_checks(code: str, checks: list[tuple[str, object]]) -> bool:
    """checks: (expression, expected value). In-process, for our own
    generated benchmark tasks only."""
    return partial_passed(code, checks) == len(checks)


def _search(code: str, policy: dict, budget: int, score, total: int) -> Attempt:
    """Beam search over repairs, depth at most 2 (two-bug programs).

    Budget = candidate programs actually tested. Small budgets (<=6,
    the single-bug benchmark) stay purely depth-1, exactly as before.
    Larger budgets interleave the two searches so neither starves:
    first slice of single fixes -> beam of the most promising
    half-fixes (best partial score, at most two per fix kind so one
    kind cannot crowd out the rest) expanded round-robin with a
    second fix -> remaining single fixes -> remaining beam expansions.
    """
    if score(code) == total:
        return Attempt(True, code, [], None, [])
    context = context_of(code)
    ordered = order_candidates(candidates(code), context, policy)
    tried: list[str] = []
    seen = {code}
    evaluated: list[tuple[int, int, Candidate]] = []  # (passed, rank, cand)
    next_single = 0

    def try_singles(limit: int) -> Attempt | None:
        nonlocal next_single
        while next_single < len(ordered) and len(tried) < limit:
            cand = ordered[next_single]
            rank = next_single
            next_single += 1
            if cand.code in seen:
                continue
            passed = score(cand.code)
            tried.append(cand.kind)
            seen.add(cand.code)
            if passed == total:
                return Attempt(True, cand.code, tried, cand.kind, [cand.kind])
            evaluated.append((passed, rank, cand))
        return None

    if budget <= 6:
        return try_singles(budget) or Attempt(False, None, tried, None, [])

    # Stage A: first slice of single fixes.
    result = try_singles(min(len(ordered), max(6, budget // 4)))
    if result:
        return result

    # Build the beam and its round-robin second-fix pairs: every beam
    # member's best second fix comes before any member's second-best,
    # so one wrong half-fix cannot eat the whole remaining budget.
    beam: list[Candidate] = []
    per_kind: dict[str, int] = {}
    for passed, rank, cand in sorted(evaluated, key=lambda e: (-e[0], e[1])):
        if len(beam) >= 5:
            break
        if per_kind.get(cand.kind, 0) >= 2:
            continue
        per_kind[cand.kind] = per_kind.get(cand.kind, 0) + 1
        beam.append(cand)
    expansions = [order_candidates(candidates(c.code), context, policy)
                  for c in beam]
    pairs: list[tuple[Candidate, Candidate]] = []
    for pos in range(max((len(e) for e in expansions), default=0)):
        for cand, cand_list in zip(beam, expansions):
            if pos < len(cand_list):
                pairs.append((cand, cand_list[pos]))
    next_pair = 0

    def try_pairs(limit: int) -> Attempt | None:
        nonlocal next_pair
        while next_pair < len(pairs) and len(tried) < limit:
            cand, cand2 = pairs[next_pair]
            next_pair += 1
            if cand2.code in seen:
                continue
            tried.append(cand2.kind)
            seen.add(cand2.code)
            if score(cand2.code) == total:
                kinds = [cand.kind, cand2.kind]
                return Attempt(True, cand2.code, tried, "+".join(kinds), kinds)
        return None

    # Stage B: beam expansions (all remaining budget if no singles left).
    singles_left = next_single < len(ordered)
    result = try_pairs(budget // 2 if singles_left else budget)
    if result:
        return result
    # Stage C: remaining single fixes.
    result = try_singles(max(len(tried), (3 * budget) // 4))
    if result:
        return result
    # Stage D: remaining beam expansions, then any singles still left.
    result = try_pairs(budget)
    if result:
        return result
    result = try_singles(budget)
    return result or Attempt(False, None, tried, None, [])


def attempt(code: str, checks: list[tuple[str, object]], policy: dict,
            budget: int) -> Attempt:
    """Try at most `budget` repairs, best-guess first according to policy.
    With a budget above 6 this also searches two-fix combinations."""
    return _search(code, policy, budget,
                   lambda c: partial_passed(c, checks), len(checks))


def attempt_with_assert_file(code: str, assert_code: str, policy: dict,
                             budget: int) -> Attempt:
    """Fix mode for a user's own file: candidate + their asserts run in a
    separate process with a timeout. Only run this on code you trust.
    Asserts give a yes/no answer, so the beam is ranked by policy order
    alone (no partial score)."""
    def passes(candidate_code: str) -> int:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate.py"
            path.write_text(candidate_code + "\n\n" + assert_code + "\n")
            try:
                result = subprocess.run([sys.executable, str(path)],
                                        capture_output=True, timeout=3)
                return 1 if result.returncode == 0 else 0
            except subprocess.TimeoutExpired:
                return 0

    return _search(code, policy, budget, passes, 1)


class Policy:
    """The agent's learned brain: scores + generation history on disk."""

    def __init__(self, path: str | Path = "policy.json"):
        self.path = Path(path)
        if self.path.exists():
            data = json.loads(self.path.read_text())
            self.scores: dict = data.get("scores", {})
            self.generation: int = data.get("generation", 0)
            self.history: list = data.get("history", [])
        else:
            self.scores, self.generation, self.history = {}, 0, []

    def learn_from(self, context: str, att: Attempt) -> None:
        """Reward the fix that worked; lightly penalise kinds that were
        tried first and failed. This is the actual learning step."""
        if not att.success or not att.winning_kinds:
            return
        ctx = self.scores.setdefault(context, {})
        # Penalise each failed kind once (beam search may try a kind
        # many times; counting every try would swamp the reward).
        # Scores are capped: without a cap, an old generation's score
        # (e.g. compare_flip at 90) drowns out a newly learned kind of
        # fix forever, and the agent stops adapting.
        for kind in sorted(set(att.tried) - set(att.winning_kinds)):
            ctx[kind] = round(max(-5.0, ctx.get(kind, 0.0) - 0.15), 4)
        for kind in att.winning_kinds:
            ctx[kind] = round(min(10.0, ctx.get(kind, 0.0) + 1.0), 4)

    def save(self) -> None:
        self.path.write_text(json.dumps(
            {"generation": self.generation, "scores": self.scores,
             "history": self.history}, indent=2) + "\n")

    def snapshot(self) -> dict:
        return copy.deepcopy(self.scores)

    def restore(self, scores: dict) -> None:
        self.scores = copy.deepcopy(scores)
