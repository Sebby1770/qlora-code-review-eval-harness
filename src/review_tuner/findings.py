"""Disagreement labels and a composite regression gate."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from review_tuner.data import index_by_id, iter_examples, iter_predictions, write_json
from review_tuner.evaluate import iter_scores
from review_tuner.metrics import ExampleScore, f1_for_sets
from review_tuner.schema import SEVERITY_ORDER, DatasetError, Prediction, ReviewExample

CATEGORIES: frozenset[str] = frozenset(
    {"security", "correctness", "performance", "style", "tests"}
)
PRIMARY_LABELS: tuple[str, ...] = ("missed_security", "missed", "partial", "caught")
EXTRA_LABELS: tuple[str, ...] = ("severity_mismatch", "hallucinated_path", "clean_miss")
SEVERITY_RANK: dict[str, int] = {
    name: len(SEVERITY_ORDER) - 1 - index for index, name in enumerate(SEVERITY_ORDER)
}
_HIGH_IMPACT = frozenset({"blocker", "high"})
_CATEGORY_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "security",
        (
            "injection",
            "xss",
            "auth",
            "secret",
            "token",
            "sanitiz",
            "overflow",
            "csrf",
            "privilege",
        ),
    ),
    (
        "correctness",
        (
            "bug",
            "null",
            "off-by",
            "race",
            "incorrect",
            "wrong",
            "edge case",
            "exception",
        ),
    ),
    ("performance", ("n+1", "allocat", "cache", "slow", "complexity", "o(n")),
    ("style", ("rename", "format", "nit", "readability")),
    ("tests", ("test", "assert", "coverage", "regression")),
)

_LINE_CITE = re.compile(r"(?i)\bline\s+(\d{1,5})\b")
_L_CITE = re.compile(r"(?i)(?<![A-Za-z0-9])L(\d{1,5})\b")
_COLON_CITE = re.compile(r":(\d{1,5})(?!\d)")
_HUNK_HEADER = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+(\d+)(?:,\d+)?\s+@@")
_PATH_TOKEN = re.compile(r"(?i)\b[\w./-]+\.(?:py|ts|tsx|js|go|rs|java|rb|c|h|cpp)\b")


def cited_lines(text: str) -> frozenset[int]:
    """Return line numbers cited as `line N`, `Lnnn`, or `:N`, ignoring clock times."""

    found: set[int] = set()
    for match in _LINE_CITE.finditer(text):
        found.add(int(match.group(1)))
    for match in _L_CITE.finditer(text):
        found.add(int(match.group(1)))
    for match in _COLON_CITE.finditer(text):
        start = match.start()
        if start > 0 and text[start - 1].isdigit():
            continue
        found.add(int(match.group(1)))
    return frozenset(found)


def diff_new_lines(diff: str) -> frozenset[int]:
    """Return new-file line numbers for added and context lines in unified hunks."""

    included: set[int] = set()
    new_line: int | None = None
    for line in diff.splitlines():
        header = _HUNK_HEADER.match(line)
        if header:
            new_line = int(header.group(1))
            continue
        if new_line is None:
            continue
        if line.startswith("+") and not line.startswith("+++"):
            included.add(new_line)
            new_line += 1
        elif line.startswith(" "):
            included.add(new_line)
            new_line += 1
    return frozenset(included)


def line_hit(prediction: str, diff: str, golden_comment: str) -> float:
    """Share of prediction line cites that land in the diff or the golden comment."""

    cited = cited_lines(prediction)
    if not cited:
        return 0.0
    universe = diff_new_lines(diff) | cited_lines(golden_comment)
    if not universe:
        return 0.0
    return len(cited & universe) / len(cited)


def infer_categories(text: str, tags: tuple[str, ...]) -> frozenset[str]:
    """Categories from known tags, plus cue hits for categories the tags omit."""

    found = {tag for tag in tags if tag in CATEGORIES}
    lowered = text.lower()
    for category, cues in _CATEGORY_CUES:
        if category in found:
            continue
        if any(cue in lowered for cue in cues):
            found.add(category)
    return frozenset(found)


def category_f1(
    pred_text: str,
    pred_tags: tuple[str, ...],
    gold_text: str,
    gold_tags: tuple[str, ...],
) -> float:
    """Set F1 over inferred categories. Both empty is 1.0; one empty is 0.0."""

    return f1_for_sets(
        tuple(infer_categories(pred_text, pred_tags)),
        tuple(infer_categories(gold_text, gold_tags)),
    )


def severity_distance(predicted: str | None, golden: str) -> int | None:
    """Absolute severity-rank distance, or None when the prediction is missing or invalid."""

    if predicted is None:
        return None
    predicted_rank = SEVERITY_RANK.get(predicted.strip().lower())
    golden_rank = SEVERITY_RANK.get(golden.strip().lower())
    if predicted_rank is None or golden_rank is None:
        return None
    return abs(predicted_rank - golden_rank)


def hallucinated_paths(prediction: str, file_path: str, diff: str) -> tuple[str, ...]:
    """Sorted path-like tokens that are neither in the file path nor the diff."""

    found: set[str] = set()
    for match in _PATH_TOKEN.finditer(prediction):
        token = match.group(0)
        if token in file_path or token in diff:
            continue
        found.add(token)
    return tuple(sorted(found))


@dataclass(frozen=True, slots=True)
class Disagreement:
    """Why one prediction failed, or that it was caught."""

    id: str
    primary: str
    labels: tuple[str, ...]
    line_hit: float
    category_f1: float
    severity_distance: int | None
    hallucinated_paths: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "primary": self.primary,
            "labels": list(self.labels),
            "line_hit": self.line_hit,
            "category_f1": self.category_f1,
            "severity_distance": self.severity_distance,
            "hallucinated_paths": list(self.hallucinated_paths),
        }


def classify(
    example: ReviewExample, prediction: Prediction, score: ExampleScore
) -> Disagreement:
    """Label one scored prediction. Primary priority is security, then miss, partial, caught."""

    if (
        example.severity in _HIGH_IMPACT
        and "security" in example.tags
        and score.must_mention_recall < 1.0
    ):
        primary = "missed_security"
    elif example.must_mention and score.must_mention_recall == 0.0:
        primary = "missed"
    elif example.must_mention and 0.0 < score.must_mention_recall < 1.0:
        primary = "partial"
    else:
        primary = "caught"

    paths = hallucinated_paths(prediction.prediction, example.file_path, example.diff)
    labels: list[str] = [primary]
    if score.severity_accuracy == 0:
        labels.append("severity_mismatch")
    if paths:
        labels.append("hallucinated_path")
    if score.composite < 0.4 and primary != "caught":
        labels.append("clean_miss")
    return Disagreement(
        id=example.id,
        primary=primary,
        labels=tuple(labels),
        line_hit=line_hit(prediction.prediction, example.diff, example.target_comment),
        category_f1=category_f1(
            prediction.prediction,
            prediction.tags,
            example.target_comment,
            example.tags,
        ),
        severity_distance=severity_distance(prediction.severity, example.severity),
        hallucinated_paths=paths,
    )


def summarize(rows: list[Disagreement]) -> dict[str, Any]:
    """Primary counts, extra-label rates, and means. Severity mean is null when absent."""

    primary_counts = {name: 0 for name in PRIMARY_LABELS}
    extra_counts = {name: 0 for name in EXTRA_LABELS}
    for row in rows:
        primary_counts[row.primary] = primary_counts.get(row.primary, 0) + 1
        present = set(row.labels)
        for name in EXTRA_LABELS:
            if name in present:
                extra_counts[name] += 1
    count = len(rows)
    distances = [row.severity_distance for row in rows if row.severity_distance is not None]
    return {
        "count": count,
        "primary_counts": primary_counts,
        "label_rates": {
            name: (extra_counts[name] / count if count else 0.0) for name in EXTRA_LABELS
        },
        "mean_line_hit": (sum(row.line_hit for row in rows) / count) if count else None,
        "mean_category_f1": (sum(row.category_f1 for row in rows) / count) if count else None,
        "mean_severity_distance": (
            sum(distances) / len(distances) if distances else None
        ),
    }


def format_summary(summary: dict[str, Any]) -> str:
    """Text table of primary counts and means."""

    counts = summary["primary_counts"]
    lines = ["primary            count"]
    for name in PRIMARY_LABELS:
        lines.append(f"{name:<18}{int(counts.get(name, 0)):5d}")
    lines.append("")
    lines.append(f"mean_line_hit           {_format_metric(summary['mean_line_hit'])}")
    lines.append(f"mean_category_f1        {_format_metric(summary['mean_category_f1'])}")
    lines.append(
        f"mean_severity_distance  {_format_metric(summary['mean_severity_distance'])}"
    )
    return "\n".join(lines) + "\n"


def _format_metric(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "n/a"
    return f"{value:.4f}"


def collect_disagreements(
    golden_path: str, predictions_path: str
) -> list[Disagreement]:
    """Score aligned rows with score_example and classify each one."""

    examples = list(iter_examples(golden_path))
    predictions = list(iter_predictions(predictions_path))
    scores = list(iter_scores(examples, predictions))
    by_id = index_by_id(predictions)
    return [
        classify(example, by_id[example.id], score)
        for example, score in zip(examples, scores, strict=True)
    ]


def disagree_main(argv: list[str] | None = None) -> int:
    """Classify prediction disagreements and optionally write JSON."""

    parser = argparse.ArgumentParser(
        prog="review-eval disagree",
        description="Classify why predictions miss a golden review set.",
    )
    parser.add_argument("--golden", required=True, help="Path to golden JSONL examples.")
    parser.add_argument("--predictions", required=True, help="Path to prediction JSONL.")
    parser.add_argument("--json", help="Optional path for the summary and per-example rows.")
    args = parser.parse_args(argv)
    try:
        rows = collect_disagreements(args.golden, args.predictions)
        summary = summarize(rows)
        print(format_summary(summary), end="")
        if args.json:
            write_json(
                args.json,
                {
                    "summary": summary,
                    "examples": [row.as_dict() for row in rows],
                },
            )
    except DatasetError as exc:
        print(f"dataset error: {exc}", file=sys.stderr)
        return 1
    return 0


def _as_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return float(value)


def extract_composite(payload: object) -> float | None:
    """First numeric composite: top-level, then aggregate, then summary."""

    if not isinstance(payload, dict):
        return None
    direct = _as_number(payload.get("composite"))
    if direct is not None:
        return direct
    for key in ("aggregate", "summary"):
        nested = payload.get(key)
        if isinstance(nested, dict):
            found = _as_number(nested.get("composite"))
            if found is not None:
                return found
    return None


def load_report_payload(path: str) -> object:
    """Read a report JSON object, or raise DatasetError."""

    source = Path(path)
    try:
        return json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetError(f"could not read composite from {source}: {exc}") from exc


def load_report_composite(path: str) -> float:
    """Read a report JSON and return its composite, or raise DatasetError."""

    payload = load_report_payload(path)
    composite = extract_composite(payload)
    if composite is None:
        raise DatasetError(f"missing composite in {path}")
    return composite


def extract_missed_security(payload: object) -> float | None:
    """missed_security count from disagreement.primary_counts, or disagreement.missed_security.

    Looks at the top-level object, then aggregate, then summary.
    """

    if not isinstance(payload, dict):
        return None
    containers: list[dict[str, Any]] = [payload]
    for key in ("aggregate", "summary"):
        nested = payload.get(key)
        if isinstance(nested, dict):
            containers.append(nested)
    for container in containers:
        disagreement = container.get("disagreement")
        if not isinstance(disagreement, dict):
            continue
        counts = disagreement.get("primary_counts")
        if isinstance(counts, dict) and "missed_security" in counts:
            found = _as_number(counts.get("missed_security"))
            if found is not None:
                return found
        direct = _as_number(disagreement.get("missed_security"))
        if direct is not None:
            return direct
    return None


def extract_disagreement_metric(payload: object, name: str) -> float | None:
    """Numeric field on disagreement, then aggregate.disagreement, then summary.disagreement."""

    if not isinstance(payload, dict):
        return None
    containers: list[dict[str, Any]] = [payload]
    for key in ("aggregate", "summary"):
        nested = payload.get(key)
        if isinstance(nested, dict):
            containers.append(nested)
    for container in containers:
        disagreement = container.get("disagreement")
        if isinstance(disagreement, dict):
            found = _as_number(disagreement.get(name))
            if found is not None:
                return found
    return None


def _non_negative_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be >= 0") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def gate_main(argv: list[str] | None = None) -> int:
    """Exit 1 when the candidate composite drops, or missed_security rises, too far."""

    parser = argparse.ArgumentParser(
        prog="review-eval gate",
        description="Fail when a candidate report composite drops versus a baseline.",
    )
    parser.add_argument("--baseline", required=True, help="Baseline eval JSON.")
    parser.add_argument("--candidate", required=True, help="Candidate eval JSON.")
    parser.add_argument(
        "--max-drop",
        type=_non_negative_float,
        default=0.02,
        help="Maximum allowed composite drop. Must be >= 0. Default: 0.02.",
    )
    parser.add_argument(
        "--max-missed-security",
        type=_non_negative_float,
        default=None,
        help=(
            "Maximum allowed rise in missed_security versus the baseline. "
            "Omit to skip this check. Must be >= 0."
        ),
    )
    parser.add_argument(
        "--max-line-hit-drop",
        type=_non_negative_float,
        default=None,
        help=(
            "Maximum allowed drop in disagreement.mean_line_hit versus the baseline. "
            "Omit to skip this check. Must be >= 0."
        ),
    )
    args = parser.parse_args(argv)
    try:
        baseline_payload = load_report_payload(args.baseline)
        candidate_payload = load_report_payload(args.candidate)
        baseline = extract_composite(baseline_payload)
        candidate = extract_composite(candidate_payload)
        if baseline is None:
            raise DatasetError(f"missing composite in {args.baseline}")
        if candidate is None:
            raise DatasetError(f"missing composite in {args.candidate}")
        baseline_missed: float | None = None
        candidate_missed: float | None = None
        if args.max_missed_security is not None:
            baseline_missed = extract_missed_security(baseline_payload)
            candidate_missed = extract_missed_security(candidate_payload)
            if baseline_missed is None:
                raise DatasetError(f"missing missed_security in {args.baseline}")
            if candidate_missed is None:
                raise DatasetError(f"missing missed_security in {args.candidate}")
        baseline_line_hit: float | None = None
        candidate_line_hit: float | None = None
        if args.max_line_hit_drop is not None:
            baseline_line_hit = extract_disagreement_metric(baseline_payload, "mean_line_hit")
            candidate_line_hit = extract_disagreement_metric(candidate_payload, "mean_line_hit")
            if baseline_line_hit is None:
                raise DatasetError(f"missing mean_line_hit in {args.baseline}")
            if candidate_line_hit is None:
                raise DatasetError(f"missing mean_line_hit in {args.candidate}")
    except DatasetError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    drop = baseline - candidate
    composite_fail = candidate < baseline - args.max_drop
    missed_fail = False
    rise = 0.0
    if (
        args.max_missed_security is not None
        and baseline_missed is not None
        and candidate_missed is not None
    ):
        rise = candidate_missed - baseline_missed
        missed_fail = rise > args.max_missed_security
    line_hit_fail = False
    line_hit_drop = 0.0
    if (
        args.max_line_hit_drop is not None
        and baseline_line_hit is not None
        and candidate_line_hit is not None
    ):
        line_hit_drop = baseline_line_hit - candidate_line_hit
        line_hit_fail = line_hit_drop > args.max_line_hit_drop
    if composite_fail:
        print(f"fail: baseline {baseline:.4f} candidate {candidate:.4f} drop {drop:.4f}")
    if missed_fail:
        print(
            f"fail: missed_security baseline {baseline_missed:.4f} "
            f"candidate {candidate_missed:.4f} rise {rise:.4f}"
        )
    if line_hit_fail:
        print(
            f"fail: line_hit baseline {baseline_line_hit:.4f} "
            f"candidate {candidate_line_hit:.4f} drop {line_hit_drop:.4f}"
        )
    if composite_fail or missed_fail or line_hit_fail:
        return 1
    print(f"pass: baseline {baseline:.4f} candidate {candidate:.4f} drop {drop:.4f}")
    return 0
