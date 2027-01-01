"""Second skill: learn a data-cleaning rule from examples.

Same loop as the repair skill, different domain. The user (or a training
task) shows a few raw -> cleaned pairs. The agent searches pipelines of
small string operations (strip, lower, title, digits_only, ...) for one
that reproduces every example, then applies it to new values. Which
pipelines it tries first is governed by the same feature-weight Policy
the repair skill uses -- here the features describe the examples (input
has a currency symbol, output is all digits, ...) and the "kinds" being
weighted are operations instead of fix kinds. Training generations are
kept only if they beat the previous generation on validation tasks,
exactly like repair; otherwise they roll back.

Honest limit: the operation library is hand-built. The agent learns
which combination of known operations a cleaning job needs; it does not
invent new operations, and a job needing an operation outside the
library cannot be solved. A pipeline that fits the examples but fails
on unseen values is counted as a failure (a "false rule"), never as a
success -- and during training its operations are penalised.
"""
from __future__ import annotations

import itertools
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from .agent import Attempt, Policy

CLEAN_BUDGET = 30     # pipelines tried per task on the benchmark
EXPLORE_BUDGET = 900  # training exploration only; stated openly, like repair


# ---------------------------------------------------------------- operations
def _strip(s: str) -> str:
    return s.strip()


def _collapse_spaces(s: str) -> str:
    return " ".join(s.split())


def _lower(s: str) -> str:
    return s.lower()


def _upper(s: str) -> str:
    return s.upper()


def _title(s: str) -> str:
    return s.title()


def _remove_punct(s: str) -> str:
    return re.sub(r"[^\w\s]", "", s)


def _remove_spaces(s: str) -> str:
    return re.sub(r"\s+", "", s)


def _spaces_to_underscore(s: str) -> str:
    return re.sub(r"\s+", "_", s.strip())


def _spaces_to_hyphen(s: str) -> str:
    return re.sub(r"\s+", "-", s.strip())


def _digits_only(s: str) -> str:
    return re.sub(r"\D", "", s)


def _remove_digits(s: str) -> str:
    return re.sub(r"\d", "", s)


def _strip_currency(s: str) -> str:
    return re.sub(r"[₹$€£,\s]", "", s)


def _date_dmy_to_iso(s: str) -> str:
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", s.strip())
    if not m:
        return s
    d, mo, y = m.groups()
    return f"{y}-{int(mo):02d}-{int(d):02d}"


def _last10_digits(s: str) -> str:
    digits = re.sub(r"\D", "", s)
    return digits[-10:] if len(digits) > 10 else digits


def _percent_to_fraction(s: str) -> str:
    m = re.fullmatch(r"(\d+(?:\.\d+)?)%", s.strip())
    if not m:
        return s
    value = float(m.group(1)) / 100.0
    return ("%.4f" % value).rstrip("0").rstrip(".") or "0"


_BOOL_MAP = {"yes": "true", "y": "true", "true": "true",
             "no": "false", "n": "false", "false": "false"}


def _bool_to_true_false(s: str) -> str:
    return _BOOL_MAP.get(s.strip().lower(), s)


def _strip_leading_zeros(s: str) -> str:
    t = s.strip()
    return t.lstrip("0") or ("0" if t else t)


def _capitalize_first(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def _prepend_hash(s: str) -> str:
    return "#" + s


def _initials(s: str) -> str:
    return " ".join(w[0].upper() + "." for w in s.split() if w)


def _reverse_words(s: str) -> str:
    return " ".join(reversed(s.split()))


# Prior order for a fresh agent: common cleaning steps first. This is the
# untrained baseline's only knowledge, stated openly.
OPS: dict[str, callable] = {
    "strip": _strip,
    "collapse_spaces": _collapse_spaces,
    "lower": _lower,
    "upper": _upper,
    "title": _title,
    "remove_punct": _remove_punct,
    "remove_spaces": _remove_spaces,
    "spaces_to_underscore": _spaces_to_underscore,
    "spaces_to_hyphen": _spaces_to_hyphen,
    "digits_only": _digits_only,
    "remove_digits": _remove_digits,
    "strip_currency": _strip_currency,
    "date_dmy_to_iso": _date_dmy_to_iso,
    "last10_digits": _last10_digits,
    "percent_to_fraction": _percent_to_fraction,
    "bool_to_true_false": _bool_to_true_false,
    "strip_leading_zeros": _strip_leading_zeros,
    "capitalize_first": _capitalize_first,
    "prepend_hash": _prepend_hash,
    "initials": _initials,
    "reverse_words": _reverse_words,
}
_OP_INDEX = {name: i for i, name in enumerate(OPS)}
# capitalize_first may follow lower (sentence case), so it is
# not in the conflicting set.
_CASE_OPS = {"lower", "upper", "title"}
_TERMINAL_OPS = {"date_dmy_to_iso", "percent_to_fraction",
                 "bool_to_true_false", "strip_currency",
                 "strip_leading_zeros", "prepend_hash", "initials",
                 "last10_digits"}


def apply_pipeline(pipeline: tuple[str, ...], value: str) -> str:
    for op in pipeline:
        if op not in OPS:
            raise ValueError(
                f"unknown cleaning operation {op!r}; "
                f"known operations: {', '.join(OPS)}")
        value = OPS[op](value)
    return value


def _valid_pipeline(pipeline: tuple[str, ...]) -> bool:
    """Prune combinations that are contradictory or redundant, so the
    search space stays honest-sized instead of padded with no-ops."""
    ops = set(pipeline)
    if len(ops) != len(pipeline):
        return False
    if len(ops & _CASE_OPS) > 1:
        return False
    if "remove_spaces" in ops and ops & {"spaces_to_underscore",
                                          "spaces_to_hyphen"}:
        return False
    if len(ops & {"spaces_to_underscore", "spaces_to_hyphen"}) > 1:
        return False
    if {"digits_only", "remove_digits"} <= ops:
        return False
    if {"strip", "collapse_spaces"} <= ops:  # collapse already strips
        return False
    for op in pipeline[:-1]:
        if op in _TERMINAL_OPS:
            return False
    if "initials" in ops and not ops <= {"strip", "collapse_spaces",
                                         "initials"}:
        return False
    return True


_ALL_PIPELINES: tuple[tuple[str, ...], ...] = tuple(
    p for length in (1, 2, 3)
    for p in itertools.permutations(OPS, length)
    if _valid_pipeline(p)
)


# ------------------------------------------------------------------- features
def features_of_examples(examples: list[tuple[str, str]]) -> tuple[str, ...]:
    """Features of the example pairs -- what a human would look at before
    guessing the rule. No family label is included."""
    feats = {"bias"}
    for raw, cleaned in examples:
        if raw != raw.strip():
            feats.add("in:edge_space")
        if re.search(r"\s{2,}", raw):
            feats.add("in:multi_space")
        if "@" in raw:
            feats.add("in:has_at")
        if re.search(r"[₹$€£]", raw):
            feats.add("in:has_currency")
        if "%" in raw:
            feats.add("in:has_percent")
        if re.search(r"\d{1,2}/\d{1,2}/\d{4}", raw):
            feats.add("in:date_like")
        if raw.strip().startswith("+"):
            feats.add("in:has_plus")
        if "-" in raw:
            feats.add("in:has_hyphen")
        if re.search(r"\d", raw):
            feats.add("in:has_digit")
        if re.search(r"[^\w\s@₹$€£%+./-]", raw):
            feats.add("in:has_punct")
        letters = [c for c in raw if c.isalpha()]
        if letters and all(c.isupper() for c in letters):
            feats.add("in:all_upper")
        elif letters and all(c.islower() for c in letters):
            feats.add("in:all_lower")
        elif letters:
            feats.add("in:mixed_case")
        words = raw.split()
        feats.add(f"in:words_{min(len(words), 3)}")
        if raw.strip().lower() in _BOOL_MAP:
            feats.add("in:bool_word")
        if re.fullmatch(r"\s*0\d+\s*", raw):
            feats.add("in:leading_zero")
        if len(re.sub(r"\D", "", raw)) >= 10:
            feats.add("in:many_digits")
        # Output shape: legitimately visible in the examples given.
        if "@" in cleaned:
            feats.add("out:has_at")
        if cleaned.isdigit():
            feats.add("out:all_digits")
        if re.fullmatch(r"\d+\.\d+", cleaned):
            feats.add("out:decimal")
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", cleaned):
            feats.add("out:iso_date")
        if "-" in cleaned:
            feats.add("out:has_hyphen")
        if "_" in cleaned:
            feats.add("out:has_underscore")
        if cleaned.startswith("#"):
            feats.add("out:starts_hash")
        if cleaned in ("true", "false"):
            feats.add("out:bool")
        if re.fullmatch(r"([A-Z]\. )*[A-Z]\.", cleaned):
            feats.add("out:initials")
        cwords = cleaned.split()
        feats.add(f"out:words_{min(len(cwords), 3)}")
        cletters = [c for c in cleaned if c.isalpha()]
        if cletters and all(c.islower() for c in cletters):
            feats.add("out:all_lower")
        elif cletters and all(c.isupper() for c in cletters):
            feats.add("out:all_upper")
        elif cleaned == cleaned.title() and cletters:
            feats.add("out:title_case")
        if len(cleaned) < len(raw.strip()):
            feats.add("change:shrinks")
    return tuple(sorted(feats))


# ---------------------------------------------------------------------- tasks
@dataclass
class CleanTask:
    name: str
    family: str  # ground truth for reporting only; never a feature
    examples: list[tuple[str, str]]
    hidden: list[tuple[str, str]]


_FIRST = {
    "train": ["Aarav", "Priya", "Rohan", "Sneha", "Vikram", "Ananya",
              "Karan", "Divya", "Arjun", "Meera", "Nikhil", "Pooja"],
    "validation": ["Rahul", "Kavita", "Amit", "Neha", "Sanjay", "Ritu",
                   "Varun", "Shreya", "Deepak", "Anjali", "Manish", "Kiran"],
    "heldout": ["Aditya", "Ishita", "Rajesh", "Tanvi", "Suresh", "Naina",
                "Harsh", "Simran", "Gaurav", "Payal", "Tarun", "Rekha"],
}
_LAST = {
    "train": ["Sharma", "Verma", "Gupta", "Yadav", "Mishra", "Tiwari",
              "Chauhan", "Rathore", "Saxena", "Dubey", "Pandey", "Shukla"],
    "validation": ["Singh", "Kumar", "Patel", "Das", "Roy", "Ghosh",
                   "Bose", "Nair", "Menon", "Iyer", "Reddy", "Rao"],
    "heldout": ["Chandra", "Prasad", "Kumari", "Devi", "Sahu", "Mahto",
                "Rani", "Kaur", "Gill", "Malhotra", "Kapoor", "Arora"],
}
_WORDS = {
    "train": ["machine", "learning", "data", "python", "model", "training",
              "feature", "vector", "cluster", "regression"],
    "validation": ["neural", "network", "gradient", "tensor", "epoch",
                   "dataset", "pipeline", "inference", "embedding", "token"],
    "heldout": ["sorting", "network", "vector", "compiler", "database",
                "kernel", "protocol", "cache", "thread", "socket"],
}


def _pairs(pipeline, raws):
    return [(r, apply_pipeline(pipeline, r)) for r in raws]


def _family_raws(family: str, split: str, rng: random.Random,
                 count: int) -> tuple[tuple[str, ...], list[str]]:
    """Ground-truth pipeline + raw values for one family. Value pools are
    disjoint per split, so held-out values were never trained on."""
    first, last, words = _FIRST[split], _LAST[split], _WORDS[split]
    base = {"train": 0, "validation": 5000, "heldout": 9000}[split]
    raws: list[str] = []
    seen: set[str] = set()

    def add(raw: str) -> None:
        if raw not in seen:
            seen.add(raw)
            raws.append(raw)

    while len(raws) < count:
        f, l = rng.choice(first), rng.choice(last)
        if family == "name_title":
            add(f"  {f.upper()}   {l.lower()} ")
            pipeline = ("collapse_spaces", "title")
        elif family == "email_lower":
            domain = rng.choice(["GMAIL.COM", "Yahoo.IN", "Outlook.COM"])
            add(f" {f}.{l}@{domain} ")
            pipeline = ("strip", "lower")
        elif family == "slug":
            add(f"{rng.choice(words).title()} {rng.choice(words).title()} "
                f"{rng.randint(2, 99)}!")
            pipeline = ("lower", "remove_punct", "spaces_to_hyphen")
        elif family == "currency":
            amount = base + rng.randint(100, 99999)
            add(f" {rng.choice(['₹', '$', '€'])}{amount:,}.50 ")
            pipeline = ("strip", "strip_currency")
        elif family == "date_iso":
            year = {"train": 2024, "validation": 2026,
                    "heldout": 2028}[split] + rng.randint(0, 1)
            add(f" {rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/"
                f"{year} ")
            pipeline = ("strip", "date_dmy_to_iso")
        elif family == "phone_last10":
            prefix = {"train": "6", "validation": "8",
                      "heldout": "9"}[split]
            num = prefix + str(rng.randint(100000000, 999999999))
            add(rng.choice([f"+91 {num[:5]}-{num[5:]}", f"0{num}",
                            f"+91{num}"]))
            pipeline = ("digits_only", "last10_digits")
        elif family == "percent_fraction":
            pct = {"train": [5, 15, 25, 35, 45, 55],
                   "validation": [12, 22, 32, 42, 52, 62],
                   "heldout": [8, 18, 28, 38, 48, 58]}[split]
            add(f" {rng.choice(pct)}% ")
            pipeline = ("strip", "percent_to_fraction")
        elif family == "bool_normalize":
            variants = {
                "train": [" Yes ", " NO ", " y ", " n ", " True ",
                          " FALSE "],
                "validation": ["yes", "no", "Y", "N", "true", "false"],
                "heldout": ["  YES  ", "  No  ", "  Y  ", "  N  ",
                            "  TRUE  ", "  False  "]}[split]
            add(rng.choice(variants))
            pipeline = ("strip", "lower", "bool_to_true_false")
        elif family == "username":
            add(f" {f} {l} ")
            pipeline = ("strip", "lower", "spaces_to_underscore")
        elif family == "sentence_case":
            add(f"{rng.choice(words).upper()}   {rng.choice(words)} "
                f"{rng.choice(words)}.")
            pipeline = ("collapse_spaces", "lower", "capitalize_first")
        elif family == "code_upper":
            letters = "".join(rng.choices("abcdefghjkmnpqrstuvwxyz", k=2))
            add(f" {letters} {base // 10 + rng.randint(100, 399)} ")
            pipeline = ("remove_spaces", "upper")
        elif family == "leading_zeros":
            add(f" 00{base + rng.randint(10, 999)} ")
            pipeline = ("strip", "strip_leading_zeros")
        elif family == "hashtag":
            add(f"{rng.choice(words).title()} {rng.choice(words).title()}")
            pipeline = ("lower", "remove_spaces", "prepend_hash")
        elif family == "initials":
            add(f"{f.lower()} {l.lower()}")
            pipeline = ("initials",)
        elif family == "reverse_name":
            add(f"{f.lower()} {l.lower()}")
            pipeline = ("reverse_words", "title")
        elif family == "messy_name_digits":
            add(f"{f.lower()}{rng.randint(10, 99)} {l.lower()}"
                f"{rng.randint(10, 99)}")
            pipeline = ("remove_digits", "title")
        else:  # pragma: no cover
            raise ValueError(family)
    return pipeline, raws


FAMILIES = ["name_title", "email_lower", "slug", "currency", "date_iso",
            "phone_last10", "percent_fraction", "bool_normalize", "username",
            "sentence_case", "code_upper", "leading_zeros", "hashtag",
            "initials", "reverse_name", "messy_name_digits"]


def generate_clean(split: str, count: int, seed: int = 7) -> list[CleanTask]:
    """count tasks spread evenly over families; 3 examples + 3 hidden
    pairs each, all values from the split's own pool."""
    rng = random.Random(seed + {"train": 11, "validation": 22,
                                "heldout": 33}[split])
    tasks: list[CleanTask] = []
    per_family = max(1, count // len(FAMILIES))
    for family in FAMILIES:
        for i in range(per_family):
            pipeline, raws = _family_raws(family, split, rng, 6)
            pairs = _pairs(pipeline, raws)
            tasks.append(CleanTask(name=f"{split}-{family}-{i}",
                                   family=family, examples=pairs[:3],
                                   hidden=pairs[3:]))
    rng.shuffle(tasks)
    return tasks[:count]


# -------------------------------------------------------------------- attempt
@dataclass
class CleanAttempt:
    success: bool                 # fits examples AND hidden (if given)
    pipeline: tuple[str, ...] | None
    tried: list[tuple[str, ...]] = field(default_factory=list)
    false_rule: bool = False      # fit the examples, failed unseen values


def ranked_pipelines(examples, policy_scores: dict):
    feats = features_of_examples(examples)
    op_score = {op: sum(policy_scores.get(feat, {}).get(op, 0.0)
                        for feat in feats) for op in OPS}
    return sorted(
        _ALL_PIPELINES,
        # Mean, not sum: summing would bias search toward longer
        # pipelines merely for containing more rewarded operations
        # (that pushed the one-operation initials rule out of budget).
        key=lambda p: (-(sum(op_score[op] for op in p) / len(p)
                         - 0.08 * (len(p) - 1)),
                       len(p), tuple(_OP_INDEX[op] for op in p)))


def attempt_clean(examples, hidden, policy_scores: dict,
                  budget: int = CLEAN_BUDGET) -> CleanAttempt:
    """Try pipelines in policy order. Stop at the first that fits every
    example -- that is all a real user could check. If hidden pairs are
    given (benchmark/training labels), success also requires matching
    them; a pipeline that fits examples but not hidden values is a
    false rule and the search does NOT continue using hidden labels."""
    if not examples:
        # No examples means no rule was learned. Without this guard the
        # first pipeline "fits" vacuously and success is claimed for
        # a rule nobody demonstrated.
        return CleanAttempt(False, None, [])
    tried: list[tuple[str, ...]] = []
    for pipeline in ranked_pipelines(examples, policy_scores):
        if len(tried) >= budget:
            break
        tried.append(pipeline)
        if all(apply_pipeline(pipeline, raw) == cleaned
               for raw, cleaned in examples):
            if hidden and not all(
                    apply_pipeline(pipeline, raw) == cleaned
                    for raw, cleaned in hidden):
                return CleanAttempt(False, pipeline, tried, false_rule=True)
            return CleanAttempt(True, pipeline, tried)
    return CleanAttempt(False, None, tried)


def evaluate_clean(tasks: list[CleanTask], policy_scores: dict,
                   budget: int = CLEAN_BUDGET) -> dict:
    solved = false_rules = total_tried = 0
    for task in tasks:
        att = attempt_clean(task.examples, task.hidden, policy_scores, budget)
        solved += 1 if att.success else 0
        false_rules += 1 if att.false_rule else 0
        total_tried += len(att.tried)
    return {"tasks": len(tasks), "solved": solved,
            "success_rate": round(solved / len(tasks), 4) if tasks else 0.0,
            "avg_tries": round(total_tried / len(tasks), 2) if tasks else 0.0,
            "false_rules": false_rules, "budget": budget}


# ------------------------------------------------------------- learn + validate
def train_cleaning(policy: Policy, rounds: int = 3, train_count: int = 128,
                   seed: int = 7,
                   archive_dir: str | Path = "archive") -> list[dict]:
    """The shared loop: learn from training tasks (big exploration budget
    so the winning rule can be found), keep the new generation only if
    validation solved count does not drop and avg tries do not worsen,
    otherwise roll back."""
    validation = generate_clean("validation", 96, seed=seed + 1000)

    def gate_key(result: dict):
        return (result["solved"], -result["avg_tries"])

    log = []
    for round_no in range(1, rounds + 1):
        before_scores = policy.snapshot()
        before = evaluate_clean(validation, before_scores)
        recovered = false_rules = 0
        # Batch update: attempt every training task with the round's
        # starting policy first, then learn from all of them at once.
        # Online updates let early families drown later ones inside the
        # same round (the initials rule was pushed out of exploration
        # budget before it was ever tried, so it never earned weight).
        attempts = []
        for task in generate_clean("train", train_count,
                                   seed=seed + round_no):
            feats = features_of_examples(task.examples)
            att = attempt_clean(task.examples, task.hidden, policy.scores,
                                budget=EXPLORE_BUDGET)
            attempts.append((feats, att))
        for feats, att in attempts:
            if att.success and att.pipeline:
                if len(att.tried) > CLEAN_BUDGET:
                    recovered += 1
                policy.learn_from(feats, Attempt(
                    success=True, code="+".join(att.pipeline),
                    winning_kinds=list(att.pipeline)))
            elif att.false_rule and att.pipeline:
                false_rules += 1
                policy.penalize(feats, list(att.pipeline))
        after = evaluate_clean(validation, policy.scores)
        kept = gate_key(after) >= gate_key(before)
        if kept:
            policy.generation += 1
            Path(archive_dir).mkdir(exist_ok=True)
            (Path(archive_dir)
             / f"cleaning_policy_gen{policy.generation}.json").write_text(
                json.dumps({"format": "feature-v2",
                            "generation": policy.generation,
                            "scores": policy.scores,
                            "validation": after}, indent=2) + "\n")
        else:
            policy.restore(before_scores)
        entry = {"round": round_no, "validation_before": before,
                 "validation_after": after, "kept": kept,
                 "generation": policy.generation,
                 "exploration_recovered": recovered,
                 "false_rules_penalised": false_rules}
        policy.history.append(entry)
        log.append(entry)
    policy.save()
    return log


def benchmark_cleaning(seed: int = 7) -> dict:
    heldout = generate_clean("heldout", 128, seed=seed + 2000)
    policy = Policy("cleaning_policy.json")
    return {"heldout_tasks": len(heldout), "families": len(FAMILIES),
            "budget": CLEAN_BUDGET,
            "fresh_agent": evaluate_clean(heldout, {}),
            "trained_agent": evaluate_clean(heldout, policy.scores),
            "policy_generation": policy.generation}
