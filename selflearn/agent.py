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
    "return_swap_var",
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
    winning_kind: str | None = None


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


def candidates(code: str) -> list[Candidate]:
    """Every single-change repair the agent knows how to try."""
    tree = ast.parse(code)
    nodes = list(ast.walk(tree))
    names = _local_names(tree)
    out: list[Candidate] = []

    def emit(kind: str, idx: int, detail: str, mutate) -> None:
        new_tree = copy.deepcopy(tree)
        target = list(ast.walk(new_tree))[idx]
        mutate(target)
        ast.fix_missing_locations(new_tree)
        try:
            out.append(Candidate(kind, idx, detail, ast.unparse(new_tree)))
        except Exception:
            pass

    for idx, node in enumerate(nodes):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE_FLIP:
            emit("compare_flip", idx, f"flip {type(node.ops[0]).__name__}",
                 lambda t: setattr(t, "ops", [_COMPARE_FLIP[type(t.ops[0])]()]))
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITH_SWAP:
            emit("arith_swap", idx, f"swap {type(node.op).__name__}",
                 lambda t: setattr(t, "op", _ARITH_SWAP[type(t.op)]()))
        if isinstance(node, ast.AugAssign) and type(node.op) in (ast.Add, ast.Sub):
            emit("aug_assign_swap", idx, "swap +=/-=",
                 lambda t: setattr(t, "op", ast.Sub() if isinstance(t.op, ast.Add) else ast.Add()))
        if isinstance(node, ast.BoolOp):
            emit("bool_swap", idx, "swap and/or",
                 lambda t: setattr(t, "op", ast.Or() if isinstance(t.op, ast.And) else ast.And()))
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            emit("const_plus1", idx, f"{node.value}->{node.value + 1}",
                 lambda t: setattr(t, "value", t.value + 1))
            emit("const_minus1", idx, f"{node.value}->{node.value - 1}",
                 lambda t: setattr(t, "value", t.value - 1))
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Name):
            for other in names:
                if other != node.value.id:
                    emit("return_swap_var", idx, f"return {other} instead of {node.value.id}",
                         lambda t, o=other: setattr(t, "value", ast.Name(id=o, ctx=ast.Load())))
    return out


def order_candidates(cands: list[Candidate], context: str, policy: dict) -> list[Candidate]:
    """Policy = learned score per (context, mutation kind). Unseen kinds
    score 0, so a fresh agent tries repairs in a fixed, dumb order."""
    scores = policy.get(context, {})
    return sorted(cands, key=lambda c: (-scores.get(c.kind, 0.0), c.node_index, c.kind))


SAFE_BUILTINS = {"range": range, "len": len, "sum": sum, "min": min,
                 "max": max, "abs": abs, "int": int, "float": float,
                 "bool": bool, "True": True, "False": False, "None": None}


def run_checks(code: str, checks: list[tuple[str, object]]) -> bool:
    """checks: (expression, expected value). In-process, for our own
    generated benchmark tasks only."""
    namespace: dict = {}
    try:
        exec(compile(code, "<candidate>", "exec"), {"__builtins__": SAFE_BUILTINS}, namespace)
        for expr, expected in checks:
            if eval(expr, {"__builtins__": SAFE_BUILTINS}, namespace) != expected:
                return False
        return True
    except Exception:
        return False


def attempt(code: str, checks: list[tuple[str, object]], policy: dict,
            budget: int) -> Attempt:
    """Try at most `budget` repairs, best-guess first according to policy."""
    if run_checks(code, checks):
        return Attempt(True, code, [], None)
    context = context_of(code)
    tried: list[str] = []
    for cand in order_candidates(candidates(code), context, policy)[:budget]:
        tried.append(cand.kind)
        if run_checks(cand.code, checks):
            return Attempt(True, cand.code, tried, cand.kind)
    return Attempt(False, None, tried, None)


def attempt_with_assert_file(code: str, assert_code: str, policy: dict,
                             budget: int) -> Attempt:
    """Fix mode for a user's own file: candidate + their asserts run in a
    separate process with a timeout. Only run this on code you trust."""
    def passes(candidate_code: str) -> bool:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate.py"
            path.write_text(candidate_code + "\n\n" + assert_code + "\n")
            try:
                result = subprocess.run([sys.executable, str(path)],
                                        capture_output=True, timeout=3)
                return result.returncode == 0
            except subprocess.TimeoutExpired:
                return False

    if passes(code):
        return Attempt(True, code, [], None)
    context = context_of(code)
    tried: list[str] = []
    for cand in order_candidates(candidates(code), context, policy)[:budget]:
        tried.append(cand.kind)
        if passes(cand.code):
            return Attempt(True, cand.code, tried, cand.kind)
    return Attempt(False, None, tried, None)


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
        if not att.success or att.winning_kind is None:
            return
        ctx = self.scores.setdefault(context, {})
        for kind in att.tried[:-1]:
            ctx[kind] = round(ctx.get(kind, 0.0) - 0.15, 4)
        ctx[att.winning_kind] = round(ctx.get(att.winning_kind, 0.0) + 1.0, 4)

    def save(self) -> None:
        self.path.write_text(json.dumps(
            {"generation": self.generation, "scores": self.scores,
             "history": self.history}, indent=2) + "\n")

    def snapshot(self) -> dict:
        return copy.deepcopy(self.scores)

    def restore(self, scores: dict) -> None:
        self.scores = copy.deepcopy(scores)
