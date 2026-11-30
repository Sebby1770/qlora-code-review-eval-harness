import json

from review_tuner.cli import COMMANDS, HELP
from review_tuner.data import write_jsonl
from review_tuner.findings import (
    category_f1,
    cited_lines,
    classify,
    diff_new_lines,
    disagree_main,
    hallucinated_paths,
    infer_categories,
    line_hit,
    severity_distance,
)
from review_tuner.metrics import ExampleScore
from review_tuner.schema import Prediction, ReviewExample


def _example(
    *,
    severity: str = "high",
    tags: tuple[str, ...] = ("security",),
    must_mention: tuple[str, ...] = ("check",),
) -> ReviewExample:
    return ReviewExample(
        id="ex",
        diff="@@ -1,0 +10,1 @@\n+added\n",
        file_path="services/session.py",
        language="python",
        context="context",
        target_comment="Restore the check.",
        severity=severity,
        tags=tags,
        must_mention=must_mention,
    )


def _score(
    *,
    must_mention_recall: float = 1.0,
    severity_accuracy: float = 1.0,
    tag_f1: float = 1.0,
    composite: float = 1.0,
) -> ExampleScore:
    return ExampleScore(
        id="ex",
        exact_match=0.0,
        token_f1=0.0,
        must_mention_recall=must_mention_recall,
        forbidden_rate=0.0,
        severity_accuracy=severity_accuracy,
        tag_f1=tag_f1,
        composite=composite,
    )


def test_diff_new_lines_marks_added_line_10() -> None:
    diff = "@@ -1,0 +10,1 @@\n+added\n"
    assert diff_new_lines(diff) == frozenset({10})

    counted = "\n".join(
        [
            "--- a/session.py",
            "+++ b/session.py",
            "@@ -8,2 +10,3 @@",
            " kept",
            "-removed",
            "+added",
        ]
    )
    assert diff_new_lines(counted) == frozenset({10, 11})


def test_line_hit_rewards_cited_new_lines_only() -> None:
    diff = "@@ -1,0 +10,1 @@\n+added\n"
    assert line_hit("check line 10", diff, "no numbers here") == 1.0
    assert line_hit("check line 999", diff, "no numbers here") == 0.0
    assert line_hit("no cite", diff, "no numbers here") == 0.0
    assert line_hit("line 3", "not a unified diff", "no numbers here") == 0.0


def test_cited_lines_skips_clock_times() -> None:
    assert cited_lines("at 10:30 see line 12 and L14 and file.py:15") == frozenset(
        {12, 14, 15}
    )


def test_classify_missed_security_when_high_severity_recall_is_zero() -> None:
    row = classify(
        _example(),
        Prediction(id="ex", prediction="Looks fine.", severity="high", tags=("security",)),
        _score(must_mention_recall=0.0, composite=0.5),
    )
    assert row.primary == "missed_security"
    assert row.labels == ("missed_security",)


def test_classify_caught_when_recall_and_severity_match() -> None:
    row = classify(
        _example(),
        Prediction(
            id="ex",
            prediction="Restore the check on line 10.",
            severity="high",
            tags=("security",),
        ),
        _score(must_mention_recall=1.0, severity_accuracy=1.0, composite=1.0),
    )
    assert row.primary == "caught"
    assert row.labels == ("caught",)
    assert row.severity_distance == 0
    assert row.line_hit == 1.0


def test_classify_missed_and_partial_labels() -> None:
    missed = classify(
        _example(severity="medium", tags=("tests",)),
        Prediction(id="ex", prediction="Nothing relevant.", severity="medium"),
        _score(must_mention_recall=0.0, composite=0.1),
    )
    assert missed.primary == "missed"
    assert missed.labels == ("missed", "clean_miss")

    partial = classify(
        _example(severity="medium", tags=("correctness",), must_mention=("check", "retry")),
        Prediction(id="ex", prediction="See evil.py for the bug.", severity="low", tags=("style",)),
        _score(
            must_mention_recall=0.5,
            severity_accuracy=0.0,
            tag_f1=0.0,
            composite=0.2,
        ),
    )
    assert partial.primary == "partial"
    assert partial.labels == (
        "partial",
        "severity_mismatch",
        "hallucinated_path",
        "clean_miss",
    )
    assert partial.hallucinated_paths == ("evil.py",)
    assert partial.severity_distance == 1


def test_hallucinated_paths_flags_unknown_files_only() -> None:
    diff = "@@ -1 +1 @@\n+return token\n"
    assert hallucinated_paths("see evil.py", "services/session.py", diff) == ("evil.py",)
    assert hallucinated_paths("see services/session.py", "services/session.py", diff) == ()


def test_category_f1_both_empty_is_perfect() -> None:
    assert category_f1("hello", (), "world", ()) == 1.0


def test_infer_categories_and_severity_distance() -> None:
    assert infer_categories("possible overflow", ()) == frozenset({"security"})
    assert infer_categories("possible overflow", ("security",)) == frozenset({"security"})
    assert severity_distance(None, "high") is None
    assert severity_distance("nope", "high") is None
    assert severity_distance("nit", "blocker") == 4


def test_disagree_main_prints_counts_and_writes_json(tmp_path, capsys) -> None:
    golden = tmp_path / "golden.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    out = tmp_path / "disagree.json"
    write_jsonl(
        golden,
        [
            {
                "id": "ex",
                "language": "python",
                "file_path": "services/session.py",
                "context": "context",
                "diff": "@@ -1,0 +10,1 @@\n+added\n",
                "expected_comment": "Restore the check.",
                "severity": "high",
                "tags": ["security"],
                "rubric": {"must_mention": ["check"]},
            }
        ],
    )
    write_jsonl(
        predictions,
        [
            {
                "id": "ex",
                "prediction": "Restore the check on line 10.",
                "severity": "high",
                "tags": ["security"],
            }
        ],
    )
    assert (
        disagree_main(
            [
                "--golden",
                str(golden),
                "--predictions",
                str(predictions),
                "--json",
                str(out),
            ]
        )
        == 0
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["summary"]["primary_counts"]["caught"] == 1
    assert payload["examples"][0]["id"] == "ex"
    assert "mean_line_hit" in capsys.readouterr().out
    assert "disagree" in COMMANDS
    assert "gate" in COMMANDS
    assert "disagree" in HELP
    assert "gate" in HELP
