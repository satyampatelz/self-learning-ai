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
import math
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

MUTATION_KINDS = [
    "arith_swap",
    "aug_assign_swap",
    "bool_swap",
    "compare_direction",
    "compare_flip",
    "const_minus1",
    "const_plus1",
    "insert_minus1",
    "insert_plus1",
    "minmax_swap",
    "negate_condition",
    "operand_swap",
    "var_swap",
]

_COMPARE_FLIP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE,
                 ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
# Round 7: direction is a different bug from boundary. `x < limit`
# written as `x > limit` cannot be fixed by compare_flip (that only
# moves the boundary: `<` -> `<=`), so it needs its own fix kind.
_COMPARE_DIRECTION = {ast.Lt: ast.Gt, ast.Gt: ast.Lt,
                      ast.LtE: ast.GtE, ast.GtE: ast.LtE}
_ARITH_SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv,
               ast.FloorDiv: ast.Mult, ast.Mod: ast.Mult, ast.Div: ast.Mult}
# Operand order only matters for non-commutative operators:
# `price - discount` vs `discount - price` is a real, common bug that
# no operator swap can undo.
_NONCOMMUTATIVE = (ast.Sub, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)


@dataclass
class Candidate:
    kind: str
    node_index: int
    detail: str
    code: str
    # Where in the program this fix applies, e.g. "loc:in_range" for a
    # constant inside range(...), "loc:condition_negated" for an if whose
    # test already starts with `not`. The policy learns per location too.
    features: tuple[str, ...] = ()


@dataclass
class Attempt:
    success: bool
    code: str | None
    tried: list[str] = field(default_factory=list)   # kinds, in order tried
    winning_kind: str | None = None                  # "+"-joined if two fixes
    winning_kinds: list[str] = field(default_factory=list)
    winning_features: list[tuple[str, ...]] = field(default_factory=list)
    failed: list[tuple[str, tuple[str, ...]]] = field(default_factory=list)


@functools.lru_cache(maxsize=4096)
def context_of(code: str) -> str:
    """Coarse situation signature. Deliberately does NOT include the bug
    label, so the agent cannot cheat by reading the answer."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "unknown"   # unparseable code has no situation signature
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


@functools.lru_cache(maxsize=4096)
def features_of(code: str) -> tuple[str, ...]:
    """Structural features of a program (round 3: feature-based policy).

    The old policy had one coarse context per program (bool/loop/compare/
    arith), so learning "negate the condition" for nested-if programs also
    disturbed plain comparison programs -- two generations rolled back
    because of exactly that. Now the policy holds a weight per
    (feature, fix kind) and a candidate's score is the sum over the
    features present, so similar programs share what they should and
    differ where they must. The coarse context stays as one feature
    ("ctx:...") so old policy files migrate without losing what they
    learned. No feature reveals the bug label.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        # A file that does not parse cannot be repaired by mutating its
        # AST; say so with a feature instead of crashing the caller.
        return ("bias", "ctx:unknown", "unparseable")
    nodes = list(ast.walk(tree))
    feats = ["bias", f"ctx:{context_of(code)}"]
    has_loop = any(isinstance(n, (ast.For, ast.While)) for n in nodes)
    has_bool = any(isinstance(n, ast.BoolOp) for n in nodes)
    has_if = any(isinstance(n, ast.If) for n in nodes)
    if has_loop:
        feats.append("has_loop")
    if has_bool:
        feats.append("has_bool")
    if any(isinstance(n, ast.Compare) for n in nodes):
        feats.append("has_compare")
    if has_if:
        feats.append("has_if")
    # An if inside another if: the nested-condition family.
    if any(isinstance(child, ast.If)
           for n in nodes if isinstance(n, ast.If)
           for child in ast.walk(n) if child is not n):
        feats.append("nested_if")
    if any(isinstance(n, ast.AugAssign) for n in nodes):
        feats.append("has_augassign")
    if any(isinstance(n, ast.BinOp) for n in nodes):
        feats.append("has_arith")
    if any(isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not)
           for n in nodes):
        feats.append("has_not")
    if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
           and n.func.id == "range" for n in nodes):
        feats.append("range_call")
    # Round 7 program shapes: a min()/max() call can have the wrong one
    # of the pair; a subtraction/division can have its operands swapped.
    if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
           and n.func.id in ("min", "max") for n in nodes):
        feats.append("has_minmax")
    if any(isinstance(n, ast.BinOp)
           and isinstance(n.op, _NONCOMMUTATIVE) for n in nodes):
        feats.append("has_noncommutative")
    if any(isinstance(n, ast.Compare)
           and any(isinstance(x, ast.Constant)
                   for x in [n.left, *n.comparators]) for n in nodes):
        feats.append("const_compare")
    names = _local_names(tree)
    if len(names) >= 4:
        feats.append("many_vars")   # wrong-variable bugs live here
    elif len(names) <= 2:
        feats.append("few_vars")
    # Name-use signals (round 6): a defined name that is never read, or
    # one name read where two different names would be expected, is the
    # classic fingerprint of a wrong-variable bug. These describe the
    # program only -- they do not reveal which name is wrong.
    load_counts: dict[str, int] = {}
    for n in nodes:
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            load_counts[n.id] = load_counts.get(n.id, 0) + 1
    if any(load_counts.get(name, 0) == 0 for name in names):
        feats.append("has_unused_var")
    if any(count >= 2 for count in load_counts.values()):
        feats.append("has_duplicated_load")
    if sum(isinstance(n, ast.Return) for n in nodes) >= 2:
        feats.append("multi_return")
    if not (has_loop or has_bool or has_if):
        feats.append("plain")
    return tuple(feats)


def _ancestors(node: ast.AST, parents: dict[int, ast.AST]):
    current = parents.get(id(node))
    while current is not None:
        yield current
        current = parents.get(id(current))


@functools.lru_cache(maxsize=8192)
def candidates(code: str) -> tuple[Candidate, ...]:
    """Every single-change repair the agent knows how to try.
    Cached: the same program is re-examined by fresh/trained agents and
    by validation before/after each generation. Unparseable code has no
    candidates: every repair here is an AST mutation."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ()
    nodes = list(ast.walk(tree))
    names = _local_names(tree)
    out: list[Candidate] = []

    parents: dict[int, ast.AST] = {}
    for parent in nodes:
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent

    def loc_features(node: ast.AST) -> tuple[str, ...]:
        """Where this fix sits: inside a condition, a return, range(...),
        under a `not`, ... Learned separately from program features, so
        e.g. const+1 inside range() can score high while const+1 in a
        comparison scores low."""
        feats: list[str] = []
        child, current = node, parents.get(id(node))
        while current is not None:
            if isinstance(current, (ast.If, ast.While)) and child is current.test:
                feats.append("loc:in_condition")
            elif isinstance(current, ast.Return):
                feats.append("loc:in_return")
            elif isinstance(current, ast.Assign):
                feats.append("loc:in_assign")
            elif isinstance(current, ast.AugAssign):
                feats.append("loc:in_augassign")
            elif (isinstance(current, ast.Call)
                  and isinstance(current.func, ast.Name)
                  and current.func.id == "range" and child in current.args):
                feats.append("loc:in_range")
            elif isinstance(current, ast.Compare):
                feats.append("loc:in_compare")
            elif isinstance(current, ast.BoolOp):
                feats.append("loc:in_boolop")
            elif isinstance(current, ast.BinOp):
                feats.append("loc:in_binop")
            if isinstance(current, ast.UnaryOp) and isinstance(current.op, ast.Not):
                feats.append("loc:under_not")
            child, current = current, parents.get(id(current))
        if isinstance(node, (ast.If, ast.While)):
            negated = (isinstance(node.test, ast.UnaryOp)
                       and isinstance(node.test.op, ast.Not))
            feats.append("loc:condition_negated" if negated
                         else "loc:condition_plain")
            if any(isinstance(a, ast.If) for a in _ancestors(node, parents)):
                feats.append("loc:nested_if_node")
        # The operator/direction being changed is itself a feature:
        # flipping `>` is a different lesson from flipping `==`, and
        # `-=` in a loop accumulator is suspicious in a way `+=` is not.
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            feats.append(f"loc:compare_{type(node.ops[0]).__name__}")
        elif isinstance(node, ast.BoolOp):
            feats.append(f"loc:bool_{type(node.op).__name__}")
        elif isinstance(node, ast.BinOp):
            feats.append(f"loc:binop_{type(node.op).__name__}")
        elif isinstance(node, ast.AugAssign):
            feats.append(f"loc:augassign_{type(node.op).__name__}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, int):
            if node.value == 0:
                feats.append("loc:const_zero")
            elif node.value == 1:
                feats.append("loc:const_one")
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in ("min", "max")):
            feats.append(f"loc:call_{node.func.id}")
        return tuple(dict.fromkeys(feats))

    # Name-use counts for var_swap candidate features (round 6).
    load_counts: dict[str, int] = {}
    arg_names: set[str] = set()
    assigned_names: set[str] = set()
    for n in nodes:
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            load_counts[n.id] = load_counts.get(n.id, 0) + 1
        elif isinstance(n, ast.arg):
            arg_names.add(n.arg)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            assigned_names.add(n.id)

    def var_features(node: ast.Name, other: str) -> tuple[str, ...]:
        """Why this particular variable swap looks suspicious: the
        replacement is never read anywhere (someone meant to use it),
        the name being replaced is read in several places (one of those
        reads may belong to another name), the same name appears on
        both sides of one expression (`subtotal - subtotal`), or the
        replacement is a computed local rather than a parameter."""
        feats: list[str] = []
        if load_counts.get(other, 0) == 0:
            feats.append("loc:var_replacement_unused")
        if load_counts.get(node.id, 0) >= 2:
            feats.append("loc:var_original_duplicated")
        if other in assigned_names and other not in arg_names:
            feats.append("loc:var_replacement_local")
        parent = parents.get(id(node))
        if isinstance(parent, ast.BinOp):
            sides = [parent.left, parent.right]
            if any(isinstance(s, ast.Name) and s is not node
                   and s.id == node.id for s in sides):
                feats.append("loc:var_same_expr_duplicate")
        return tuple(feats)

    def emit(kind: str, idx: int, detail: str, mutate, undo,
             extra_features: tuple[str, ...] = ()) -> None:
        # Mutate the shared tree, unparse, then restore. Deep-copying the
        # whole AST per candidate was the training bottleneck.
        target = nodes[idx]
        feats = loc_features(target) + extra_features
        mutate(target)
        try:
            code = ast.unparse(tree)
        except Exception:
            return
        finally:
            undo(target)
        out.append(Candidate(kind, idx, detail, code, feats))

    def emit_wrap(kind: str, idx: int, detail: str, op) -> None:
        """Round 9 insertion fix: wrap an existing expression in
        `expr + 1` / `expr - 1` -- the missing piece was never in the
        file (`range(1, n)` where `range(1, n + 1)` was meant), so no
        token mutation could ever fix it. Replace the node in its
        parent slot, unparse, then restore the original node."""
        node = nodes[idx]
        parent = parents.get(id(node))
        if parent is None:
            return
        feats = loc_features(node)
        wrapped = ast.BinOp(left=node, op=op(),
                            right=ast.Constant(value=1))
        for field_name, value in ast.iter_fields(parent):
            if value is node:
                setattr(parent, field_name, wrapped)
                try:
                    code = ast.unparse(tree)
                except Exception:
                    return
                finally:
                    setattr(parent, field_name, node)
                out.append(Candidate(kind, idx, detail, code, feats))
                return
            if isinstance(value, list):
                for pos, item in enumerate(value):
                    if item is node:
                        value[pos] = wrapped
                        try:
                            code = ast.unparse(tree)
                        except Exception:
                            return
                        finally:
                            value[pos] = node
                        out.append(Candidate(kind, idx, detail, code,
                                             feats))
                        return

    for idx, node in enumerate(nodes):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE_FLIP:
            orig = node.ops
            emit("compare_flip", idx, f"flip {type(node.ops[0]).__name__}",
                 lambda t: setattr(t, "ops", [_COMPARE_FLIP[type(orig[0])]()]),
                 lambda t: setattr(t, "ops", orig))
        if (isinstance(node, ast.Compare) and len(node.ops) == 1
                and type(node.ops[0]) in _COMPARE_DIRECTION):
            orig = node.ops
            emit("compare_direction", idx,
                 f"reverse {type(node.ops[0]).__name__}",
                 lambda t: setattr(t, "ops",
                                   [_COMPARE_DIRECTION[type(orig[0])]()]),
                 lambda t: setattr(t, "ops", orig))
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITH_SWAP:
            orig = node.op
            emit("arith_swap", idx, f"swap {type(node.op).__name__}",
                 lambda t: setattr(t, "op", _ARITH_SWAP[type(orig)]()),
                 lambda t: setattr(t, "op", orig))
        if isinstance(node, ast.BinOp) and isinstance(node.op,
                                                      _NONCOMMUTATIVE):
            orig_left, orig_right = node.left, node.right
            def _swap_operands(t, left=orig_left, right=orig_right):
                t.left, t.right = right, left
            emit("operand_swap", idx, "swap operand order",
                 _swap_operands,
                 lambda t, left=orig_left, right=orig_right:
                 setattr(t, "left", left) or setattr(t, "right", right))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("min", "max") and node.args):
            orig_id = node.func.id
            emit("minmax_swap", idx,
                 f"{orig_id}->{'max' if orig_id == 'min' else 'min'}",
                 lambda t, o=orig_id: setattr(
                     t.func, "id", "max" if o == "min" else "min"),
                 lambda t, o=orig_id: setattr(t.func, "id", o))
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
                         lambda t: setattr(t, "id", orig),
                         extra_features=var_features(node, other))
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            # Insertion sites: a name used as a range bound, in a
            # comparison, a return, an arithmetic operand, or an
            # assignment value. Not a call's function name (wrapping
            # `range` itself is nonsense) and not a bare condition
            # (truthiness of x+1 is a different bug family).
            parent = parents.get(id(node))
            # Deliberately narrow sites (range/len argument, comparison,
            # return): wrapping every arithmetic operand flooded the
            # search space and cost a hard task (89/90, measured), while
            # every insertion family lives at one of these sites.
            wrappable = (
                (isinstance(parent, ast.Call) and node in parent.args)
                or isinstance(parent, (ast.Compare, ast.Return)))
            if wrappable:
                emit_wrap("insert_plus1", idx, f"{node.id} -> {node.id} + 1",
                          ast.Add)
                emit_wrap("insert_minus1", idx,
                          f"{node.id} -> {node.id} - 1", ast.Sub)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "len" and len(node.args) == 1):
            # len(items) where len(items) - 1 (last index) was meant.
            emit_wrap("insert_minus1", idx, "len(...) -> len(...) - 1",
                      ast.Sub)
            emit_wrap("insert_plus1", idx, "len(...) -> len(...) + 1",
                      ast.Add)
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


_LEGACY_CONTEXTS = {"bool", "loop", "compare", "arith"}


def _as_features(features) -> tuple[str, ...]:
    """Accept a feature tuple, or a legacy coarse-context string."""
    if isinstance(features, str):
        return (f"ctx:{features}",) if features in _LEGACY_CONTEXTS else (features,)
    return tuple(features)


def candidate_score(cand: Candidate, features, policy: dict) -> float:
    """Sum of learned weights over program features + fix location."""
    total = 0.0
    for feat in dict.fromkeys([*_as_features(features), *cand.features]):
        total += policy.get(feat, {}).get(cand.kind, 0.0)
    return total


def kind_scores(code: str, policy: dict) -> dict[str, float]:
    """Best score per fix kind for this program. Active learning uses the
    gap between the top two kinds as the agent's uncertainty."""
    feats = features_of(code)
    best: dict[str, float] = {}
    for cand in candidates(code):
        score = candidate_score(cand, feats, policy)
        if cand.kind not in best or score > best[cand.kind]:
            best[cand.kind] = score
    return best


def order_candidates(cands, features, policy: dict) -> list[Candidate]:
    """Policy = learned weight per (feature, mutation kind); a candidate
    scores the sum over the program's features and its own location.
    Unseen kinds score 0, so a fresh agent tries repairs in a fixed,
    dumb order."""
    feats = _as_features(features)
    ranked = sorted(cands, key=lambda c: (-candidate_score(c, feats, policy),
                                          c.node_index, c.kind))
    # Anti-flooding cap (round 12): one saturated kind (var_swap after
    # easy+hard training scored ~33 from summed feature weights) filled
    # the first 100+ positions, so expert fixes ranked ~146th and a
    # fresh policy could never learn them -- expert validation fell
    # 45 -> 0 and the gate rolled back every generation. At most 3
    # candidates of one kind in the first 24 positions; the rest keep
    # ranked order after. Measured: fresh training now reaches
    # generation 3 (525/540 held-out); generation 13 moves
    # 539 -> 531 before retraining (expert 90 -> 82).
    head, tail, counts = [], [], {}
    for cand in ranked:
        if len(head) < 24 and counts.get(cand.kind, 0) < 3:
            head.append(cand)
            counts[cand.kind] = counts.get(cand.kind, 0) + 1
        else:
            tail.append(cand)
    return head + tail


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
    half-fixes (best partial score, at most three per fix kind so one
    kind cannot crowd out the rest; beam widened 5 -> 8 in round 5,
    which lifted the fresh agent cross-seed and left the trained
    agent unchanged) expanded round-robin with a second fix -> ALL
    remaining single fixes -> a SECOND beam built from every single
    fix evaluated by then (round 6: the first beam only ever saw the
    first slice, and failure analysis showed every remaining
    two-bug failure had its correct half-fix ranked just below that
    slice, so it never entered the beam at all) -> remaining pairs
    and singles.
    """
    if score(code) == total:
        return Attempt(True, code, [], None, [])
    feats = features_of(code)
    ordered = order_candidates(candidates(code), feats, policy)
    tried: list[str] = []
    tried_cands: list[Candidate] = []
    seen = {code}
    evaluated: list[tuple[int, int, Candidate]] = []  # (passed, rank, cand)
    next_single = 0

    def finish(fixed_code: str, winning: list[Candidate]) -> Attempt:
        kinds = [c.kind for c in winning]
        winning_ids = {id(c) for c in winning}
        return Attempt(True, fixed_code, tried, "+".join(kinds), kinds,
                       [c.features for c in winning],
                       [(c.kind, c.features) for c in tried_cands
                        if id(c) not in winning_ids])

    def failure() -> Attempt:
        return Attempt(False, None, tried, None, [], [],
                       [(c.kind, c.features) for c in tried_cands])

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
            tried_cands.append(cand)
            seen.add(cand.code)
            if passed == total:
                return finish(cand.code, [cand])
            evaluated.append((passed, rank, cand))
        return None

    if budget <= 6:
        return try_singles(budget) or failure()

    # Stage A: first slice of single fixes.
    result = try_singles(min(len(ordered), max(6, budget // 4)))
    if result:
        return result

    def build_pairs(exclude_codes: set[str],
                    min_partial: int | None = None,
                    ) -> list[tuple[Candidate, Candidate]]:
        """Beam of the most promising half-fixes evaluated so far, and
        its round-robin second-fix pairs: every beam member's best
        second fix comes before any member's second-best, so one wrong
        half-fix cannot eat the whole remaining budget. Candidates in
        `exclude_codes` already had their expansions queued, and
        `min_partial` (second beam only) keeps only half-fixes that
        already pass nearly every check."""
        beam: list[Candidate] = []
        per_kind: dict[str, int] = {}
        for passed, rank, cand in sorted(evaluated,
                                         key=lambda e: (-e[0], e[1])):
            if len(beam) >= 8:
                break
            if cand.code in exclude_codes:
                continue
            if min_partial is not None and passed < min_partial:
                continue
            if per_kind.get(cand.kind, 0) >= 3:
                continue
            per_kind[cand.kind] = per_kind.get(cand.kind, 0) + 1
            beam.append(cand)
        expansions = [order_candidates(candidates(c.code),
                                       features_of(c.code), policy)
                      for c in beam]
        built: list[tuple[Candidate, Candidate]] = []
        for pos in range(max((len(e) for e in expansions), default=0)):
            for cand, cand_list in zip(beam, expansions):
                if pos < len(cand_list):
                    built.append((cand, cand_list[pos]))
        return built

    pairs = build_pairs(exclude_codes=set())
    beamed_codes = {cand.code for cand, _ in pairs}
    next_pair = 0
    pair_evaluated: list[tuple[int, Candidate, Candidate]] = []

    def try_pairs(limit: int) -> Attempt | None:
        nonlocal next_pair
        while next_pair < len(pairs) and len(tried) < limit:
            cand, cand2 = pairs[next_pair]
            next_pair += 1
            if cand2.code in seen:
                continue
            tried.append(cand2.kind)
            tried_cands.append(cand2)
            seen.add(cand2.code)
            passed = score(cand2.code)
            if passed == total:
                return finish(cand2.code, [cand, cand2])
            pair_evaluated.append((passed, cand, cand2))
        return None

    # Stage B: beam expansions (all remaining budget if no singles left).
    # Round 13: when every single fix plus a small second-beam tranche
    # fits inside the budget (two-bug budget, short candidate list),
    # do not let first-beam pairs eat the tries stage C needs to reach
    # the tail of the singles list. The round-12 anti-flooding cap
    # pushes a flooded kind's candidates past position 24, so the
    # correct half-fix can sit at rank 29 of 30; with the old stage-B
    # cap it was never even evaluated and the second beam had nothing
    # to expand (regression test). Longer candidate lists (combo
    # budget) keep the old split: there the pairs are the mechanism,
    # because the singles can never all be evaluated anyway.
    singles_fit = 24 < len(ordered) and len(ordered) + 6 <= budget <= 40
    singles_left = next_single < len(ordered)
    stage_b_cap = (min(budget // 2, len(tried) + 4) if singles_fit
                   else budget // 2)
    result = try_pairs(stage_b_cap if singles_left else budget)
    if result:
        return result
    # Stage C: remaining single fixes before the last pair tranche
    # (pairs already had stage B). Round 5 failure analysis found the
    # old 3/4 cap starved single fixes: every var_swap failure had its
    # winning single fix at rank 23 of 30, never reached because pair
    # expansions ate the budget first. (Round 6 first tried reserving
    # a slice of this stage for the second beam below; measured
    # cross-seed that starved the fresh agent's singles, 395 -> 380
    # of 450, so the singles keep the whole stage and the second beam
    # uses whatever budget the singles leave -- in the failing family
    # that is 6 tries, enough for its best second fix.)
    # Round 9: insertion candidates lengthened the singles list, so
    # stage C could now eat the whole budget and the second beam got
    # zero tries (regression test). Reserve a small slice ONLY when a
    # near-complete half-fix already evaluated is outside the first
    # beam -- unconditional reservation starved fresh singles in
    # round 6's measurement, conditional reservation does not.
    # (The correct half-fix may not even be evaluated yet when this
    # decision is made -- it sits in the singles stage C is about to
    # run -- so the reserve cannot be conditioned on seeing it. It is
    # gated on the two-bug budget instead, where a second beam is the
    # mechanism that solves the family.)
    reserve = (6 if singles_fit else 8) if budget >= 40 else 0
    result = try_singles(budget - reserve)
    if result:
        return result
    if reserve and not any(
            passed >= total - 1 and cand.code not in beamed_codes
            for passed, _rank, cand in evaluated):
        # No near-complete half-fix exists, so the second beam has
        # nothing to work with -- give the reserve back to the singles
        # (round 5's starved-single regression lives here).
        result = try_singles(budget)
        if result:
            return result
    # Stage D: second beam, built from ALL singles evaluated by now.
    # The first beam only saw the stage-A slice; round 6 failure
    # analysis showed every remaining two-bug failure had its correct
    # half-fix at rank 11-19 -- just below that slice -- passing 4/5
    # checks, so it never entered the beam. Its best second fix is
    # tried within the first few pairs here. Only half-fixes passing
    # all but one check earn a second-beam place: measured cross-seed,
    # an unrestricted second beam solved the wrong-variable family
    # but starved the loop two-bug family, whose correct pair sat in
    # the first beam's leftover expansions (35/35 -> 25/35), while
    # interleaving the two queues gave the fresh agent's gains back.
    # A near-complete half-fix is strong evidence; the rest is not.
    new_pairs = build_pairs(
        exclude_codes=beamed_codes,
        min_partial=total - 1 if total >= 3 else None)
    if new_pairs:
        pairs[next_pair:next_pair] = new_pairs
    # Round 11 depth-3: with a triple budget, pairs may not eat the
    # whole budget -- the third fix needs its own tranche.
    pair_cap = budget * 2 // 3 if budget >= 90 else budget
    result = try_pairs(pair_cap)
    if result:
        return result
    # Stage E: any singles the reserve held back, then leftover pairs.
    result = try_singles(pair_cap)
    if result:
        return result
    result = try_pairs(pair_cap)
    if result:
        return result
    if budget >= 90 and pair_evaluated:
        # Stage F: expand the best pair results with a third fix,
        # round-robin so one wrong pair cannot eat the tranche.
        beam_pairs = sorted(pair_evaluated, key=lambda e: -e[0])[:8]
        expansions = [order_candidates(candidates(c2.code),
                                       features_of(c2.code), policy)
                      for _passed, _c1, c2 in beam_pairs]
        for pos in range(max((len(e) for e in expansions), default=0)):
            for (_passed, cand, cand2), cand_list in zip(beam_pairs,
                                                         expansions):
                if len(tried) >= budget:
                    return failure()
                if pos >= len(cand_list):
                    continue
                cand3 = cand_list[pos]
                if cand3.code in seen:
                    continue
                tried.append(cand3.kind)
                tried_cands.append(cand3)
                seen.add(cand3.code)
                if score(cand3.code) == total:
                    return finish(cand3.code, [cand, cand2, cand3])
    result = try_singles(budget)
    if result:
        return result
    result = try_pairs(budget)
    return result or failure()


def _search_depth3(code: str, policy: dict, budget: int, score,
                   total: int) -> Attempt:
    """Round 11: proper beam search to depth 3 for triple budgets.
    The staged depth-2 schedule only ever expanded pairs built from
    the first slice of singles, so a correct first fix ranked below
    that slice could never reach a third fix (measured: 3 of 4 triple
    families unsolved at budget 600). Here each level keeps a beam of
    the best partial results, with per-kind diversity so one fix kind
    cannot crowd out the rest."""
    if score(code) == total:
        return Attempt(True, code, [], None, [])
    tried: list[str] = []
    tried_cands: list[Candidate] = []
    seen = {code}

    def finish(fixed_code, winning):
        kinds = [c.kind for c in winning]
        winning_ids = {id(c) for c in winning}
        return Attempt(True, fixed_code, tried, "+".join(kinds), kinds,
                       [c.features for c in winning],
                       [(c.kind, c.features) for c in tried_cands
                        if id(c) not in winning_ids])

    def expand(level, limit):
        """level: list of (passed, winning-so-far, code). Evaluate
        next-fix expansions round-robin until limit; return
        (result_or_None, evaluated_next_level)."""
        expansions = [order_candidates(candidates(item_code),
                                       features_of(item_code), policy)
                      for _passed, _winning, item_code in level]
        evaluated = []
        for pos in range(max((len(e) for e in expansions), default=0)):
            for (_passed, winning, _item_code), cand_list in zip(
                    level, expansions):
                if len(tried) >= limit:
                    return None, evaluated
                if pos >= len(cand_list):
                    continue
                cand = cand_list[pos]
                if cand.code in seen:
                    continue
                tried.append(cand.kind)
                tried_cands.append(cand)
                seen.add(cand.code)
                passed = score(cand.code)
                if passed == total:
                    return finish(cand.code, winning + [cand]), evaluated
                evaluated.append((passed, winning + [cand], cand.code))
        return None, evaluated

    def beam(evaluated, width=12):
        picked, per_kind = [], {}
        for item in sorted(evaluated, key=lambda e: -e[0]):
            kind = item[1][-1].kind
            if per_kind.get(kind, 0) >= 4:
                continue
            per_kind[kind] = per_kind.get(kind, 0) + 1
            picked.append(item)
            if len(picked) >= width:
                break
        return picked

    result, level1 = expand([(0, [], code)], max(20, budget // 5))
    if result:
        return result
    result, level2 = expand(beam(level1), budget * 11 // 20)
    if result:
        return result
    result, _level3 = expand(beam(level2), budget)
    if result:
        return result
    return Attempt(False, None, tried, None, [], [],
                   [(c.kind, c.features) for c in tried_cands])


def attempt(code: str, checks: list[tuple[str, object]], policy: dict,
            budget: int) -> Attempt:
    """Try at most `budget` repairs, best-guess first according to policy.
    Budget above 6 searches two-fix combinations; budget 90+ searches
    three-fix combinations with a depth-3 beam (round 11)."""
    if budget >= 90:
        return _search_depth3(code, policy, budget,
                              lambda c: partial_passed(c, checks),
                              len(checks))
    return _search(code, policy, budget,
                   lambda c: partial_passed(c, checks), len(checks))


def _assert_passes(candidate_code: str, assert_code: str) -> bool:
    """Candidate + user's asserts in a separate process with a timeout.
    Only run this on code you trust."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate.py"
        path.write_text(candidate_code + "\n\n" + assert_code + "\n")
        try:
            result = subprocess.run([sys.executable, str(path)],
                                    capture_output=True, timeout=3)
            return result.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def attempt_with_assert_file(code: str, assert_code: str, policy: dict,
                             budget: int) -> Attempt:
    """Fix mode for a user's own file. Asserts give a yes/no answer, so
    the beam is ranked by policy order alone (no partial score)."""
    return _search(code, policy, budget,
                   lambda c: 1 if _assert_passes(c, assert_code) else 0, 1)


def passing_single_fixes_assert(code: str, assert_code: str, policy: dict,
                                exclude_code: str | None = None,
                                limit: int = 8) -> list[Candidate]:
    """Other single fixes that also pass the user's asserts (round 5
    abstention): if several exist, the asserts do not determine the
    fix and picking the first would be a guess. Stops after `limit`
    alternatives -- past that, confidence is already below any sane
    threshold, and each check costs a subprocess."""
    ordered = order_candidates(candidates(code), features_of(code), policy)
    found: list[Candidate] = []
    for cand in ordered:
        if cand.code == exclude_code:
            continue
        if _assert_passes(cand.code, assert_code):
            found.append(cand)
            if len(found) >= limit:
                break
    return found


class Policy:
    """The agent's learned brain: feature weights + generation history.

    scores[feature][kind] = weight. A legacy policy file (one coarse
    context per program) migrates on load: its "bool"/"loop"/... scores
    become the "ctx:bool"/"ctx:loop"/... feature weights, so nothing it
    learned is lost and new feature weights start at zero.
    """

    def __init__(self, path: str | Path = "policy.json"):
        self.path = Path(path)
        if self.path.exists():
            data = json.loads(self.path.read_text())
            raw: dict = data.get("scores", {})
            # Round 7: legacy ctx: weights were allowed up to 10 while
            # every other feature caps at 3, so one legacy feature
            # outweighed three learned ones and a new fix kind could
            # never overtake an old kind (generation 8 scored 0/90 on
            # the expert families). Clamp on load so all features are
            # comparable; measured on generation 8 this kept easy/hard
            # solved counts and slightly improved easy tries.
            self.scores = {
                (f"ctx:{key}" if key in _LEGACY_CONTEXTS else key): {
                    kind: max(-1.5, min(3.0, weight))
                    for kind, weight in value.items()}
                for key, value in raw.items()
            }
            self.generation: int = data.get("generation", 0)
            self.history: list = data.get("history", [])
        else:
            self.scores, self.generation, self.history = {}, 0, []

    def _update(self, feature: str, kind: str, delta: float) -> None:
        # Weights are capped: without a cap, an old generation's weight
        # drowns out a newly learned kind of fix forever, and the agent
        # stops adapting. One cap for every feature (round 7: the wider
        # legacy ctx: cap was exactly that drowning effect).
        cap = 3.0
        weights = self.scores.setdefault(feature, {})
        weights[kind] = round(
            max(-cap / 2, min(cap, weights.get(kind, 0.0) + delta)), 4)

    def learn_from(self, features, att: Attempt) -> None:
        """Reward the fix that worked; lightly penalise kinds that were
        tried first and failed. This is the actual learning step.

        The reward is spread over the program's features (scaled by
        1/sqrt(n) so programs with many features do not learn faster),
        plus a stronger update on the winning fix's location features --
        "const+1 inside range()" is a sharper lesson than "const+1 in a
        program that happens to contain a loop".
        """
        if not att.success or not att.winning_kinds:
            return
        feats = list(dict.fromkeys(_as_features(features)))
        scale = 1.0 / math.sqrt(len(feats)) if feats else 1.0
        # Penalise each failed kind once (beam search may try a kind
        # many times; counting every try would swamp the reward).
        for kind in sorted(set(att.tried) - set(att.winning_kinds)):
            for feat in feats:
                self._update(feat, kind, -0.15 * scale)
        for kind in att.winning_kinds:
            for feat in feats:
                self._update(feat, kind, 1.0 * scale)
        for kind, loc_feats in zip(att.winning_kinds, att.winning_features):
            for feat in loc_feats:
                self._update(feat, kind, 0.6)
        seen_failed: set[tuple[str, str]] = set()
        for kind, loc_feats in att.failed:
            if kind in att.winning_kinds:
                continue
            for feat in loc_feats:
                if (kind, feat) not in seen_failed:
                    seen_failed.add((kind, feat))
                    self._update(feat, kind, -0.08)

    def penalize(self, features, kinds, amount: float = 0.3) -> None:
        """Penalise kinds that looked right but were wrong -- e.g. a
        cleaning pipeline that fit the examples yet failed on unseen
        values (a false rule). Shared by both skills."""
        feats = list(dict.fromkeys(_as_features(features)))
        if not feats:
            return
        scale = 1.0 / math.sqrt(len(feats))
        for kind in dict.fromkeys(kinds):
            for feat in feats:
                self._update(feat, kind, -amount * scale)

    def save(self) -> None:
        # Create the parent directory and replace atomically: a crash
        # mid-write must not leave a half-written policy.json that the
        # next run fails to parse (losing everything learned).
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(
            {"format": "feature-v2", "generation": self.generation,
             "scores": self.scores, "history": self.history}, indent=2) + "\n")
        tmp.replace(self.path)

    def snapshot(self) -> dict:
        return copy.deepcopy(self.scores)

    def restore(self, scores: dict) -> None:
        self.scores = copy.deepcopy(scores)
