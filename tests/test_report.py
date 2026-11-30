import json

from review_tuner.data import write_jsonl
from review_tuner.evaluate import main as evaluate_main
from review_tuner.metrics import score_example
from review_tuner.report import (
    bootstrap_ci,
    build_eval_report,
    example_detail,
    gate_status,
    letter_grade,
    render_html,
    render_markdown,
    report_main,
)
from review_tuner.schema import Prediction, ReviewExample


def _example(
    example_id: str,
    language: str = "python",
    severity: str = "high",
    tags: tuple[str, ...] = ("security", "tests"),
) -> ReviewExample:
    return ReviewExample(
        id=example_id,
        diff="- old\n+ new",
        file_path="service.py",
        language=language,
        context="Context.",
        target_comment="Restore the expires_at check and add a regression test.",
        severity=severity,
        tags=tags,
        must_mention=("expires_at check", "regression test"),
    )


def test_letter_grade_and_gate_boundaries() -> None:
    assert letter_grade(0.90) == "A"
    assert letter_grade(0.899) == "B"
    assert letter_grade(0.80) == "B"
    assert letter_grade(0.70) == "C"
    assert letter_grade(0.60) == "D"
    assert letter_grade(0.599) == "F"
    assert gate_status(0.60) == "pass"
    assert gate_status(0.55) == "weak"
    assert gate_status(0.49) == "fail"
    assert gate_status(0.75, threshold=0.80) == "weak"


def test_bootstrap_ci_is_deterministic_and_skipped_for_tiny_sets() -> None:
    values = [0.10, 0.20, 0.30, 0.80]
    first = bootstrap_ci(values)
    second = bootstrap_ci(values)
    assert first == second
    assert first["low"] <= first["high"]
    assert first["samples"] == 1000
    assert first["seed"] == 1337
    assert bootstrap_ci([0.1, 0.2]) == {}


def test_reports_include_grade_details_and_escape_html() -> None:
    example = _example("one")
    prediction = Prediction(
        id="one",
        prediction=(
            "Restore the expires_at check and add a regression test. "
            "<script>alert(1)</script>"
        ),
        severity="high",
        tags=("security", "tests"),
    )
    score = score_example(example, prediction)
    report = build_eval_report([example], [prediction], [score])
    details = [
        {
            **score.as_dict(),
            "language": example.language,
            "file_path": example.file_path,
            "severity_expected": example.severity,
            "diff": example.diff,
            "expected_comment": example.target_comment,
            "prediction": prediction.prediction,
            "missed_must_mention": [],
            "security_fail": 0.0,
        }
    ]
    markdown = render_markdown(report, details)
    html = render_html(report, details)
    assert f"Grade {report['letter_grade']}" in markdown
    assert "<details>" in html
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "d add" in html


def test_example_detail_adds_disagreement_to_reports() -> None:
    example = _example("one")
    prediction = Prediction(
        id="one",
        prediction="Looks fine.",
        severity="nit",
        tags=("style",),
    )
    row = example_detail(example, prediction)
    assert row["primary"] == "missed_security"
    assert "severity_mismatch" in row["labels"]
    report = build_eval_report([example], [prediction], [score_example(example, prediction)])
    assert report["disagreement"]["count"] == 1
    assert report["disagreement"]["primary_counts"]["missed_security"] == 1
    assert report["disagreement"]["primary_counts"]["caught"] == 0
    assert set(report["disagreement"]["label_rates"]) >= {
        "severity_mismatch",
        "hallucinated_path",
        "clean_miss",
    }
    assert 0.0 <= report["disagreement"]["mean_line_hit"] <= 1.0
    markdown = render_markdown(report, [row])
    html = render_html(report, [row])
    assert "## Disagreement" in markdown
    assert "| `missed_security` | 1 |" in markdown
    assert "Mean line-hit" in markdown
    assert "Mean line-hit" in html
    assert "Disagreement: `missed_security`" in markdown
    assert "<h2>Disagreement</h2>" in html
    assert "missed_security" in html


def test_disagreement_by_language_splits_primary_counts() -> None:
    python_example = _example("py", "python")
    go_example = _example("go", "go")
    missed = Prediction(id="py", prediction="Looks fine.", severity="nit", tags=("style",))
    caught = Prediction(
        id="go",
        prediction="Restore the expires_at check and add a regression test.",
        severity="high",
        tags=("security", "tests"),
    )
    report = build_eval_report(
        [python_example, go_example],
        [missed, caught],
        [
            score_example(python_example, missed),
            score_example(go_example, caught),
        ],
    )
    by_language = report["disagreement"]["by_language"]
    assert list(by_language) == ["go", "python"]
    assert by_language["python"]["count"] == 1
    assert by_language["python"]["primary_counts"]["missed_security"] == 1
    assert by_language["python"]["primary_counts"]["caught"] == 0
    assert by_language["go"]["count"] == 1
    assert by_language["go"]["primary_counts"]["caught"] == 1
    assert by_language["go"]["primary_counts"]["missed_security"] == 0
    assert report["disagreement"]["count"] == 2
    assert report["disagreement"]["primary_counts"]["missed_security"] == 1
    assert report["disagreement"]["primary_counts"]["caught"] == 1
    rows = [example_detail(python_example, missed), example_detail(go_example, caught)]
    markdown = render_markdown(report, rows)
    html = render_html(report, rows)
    assert "### By language" in markdown
    assert "| `python` | 1 | 1 | 0 | 0 | 0 |" in markdown
    assert "| `go` | 1 | 0 | 0 | 0 | 1 |" in markdown
    assert "By language" in html
    assert "missed_security 1" in html
    assert "caught 1" in html


def test_disagreement_by_severity_splits_primary_counts() -> None:
    high_example = _example("high-one", "python", "high")
    low_example = _example("low-one", "python", "low")
    missed = Prediction(id="high-one", prediction="Looks fine.", severity="nit", tags=("style",))
    caught = Prediction(
        id="low-one",
        prediction="Restore the expires_at check and add a regression test.",
        severity="low",
        tags=("security", "tests"),
    )
    report = build_eval_report(
        [high_example, low_example],
        [missed, caught],
        [score_example(high_example, missed), score_example(low_example, caught)],
    )
    by_severity = report["disagreement"]["by_severity"]
    assert list(by_severity) == ["high", "low"]
    assert by_severity["high"]["count"] == 1
    assert by_severity["high"]["primary_counts"]["missed_security"] == 1
    assert by_severity["high"]["primary_counts"]["caught"] == 0
    assert by_severity["low"]["count"] == 1
    assert by_severity["low"]["primary_counts"]["caught"] == 1
    assert by_severity["low"]["primary_counts"]["missed_security"] == 0
    assert report["disagreement"]["count"] == 2
    assert report["disagreement"]["by_language"]["python"]["count"] == 2
    rows = [example_detail(high_example, missed), example_detail(low_example, caught)]
    markdown = render_markdown(report, rows)
    html = render_html(report, rows)
    assert "### By severity" in markdown
    assert "| `high` | 1 | 1 | 0 | 0 | 0 |" in markdown
    assert "| `low` | 1 | 0 | 0 | 0 | 1 |" in markdown
    assert "By severity" in html


def test_disagreement_by_tag_counts_each_distinct_tag() -> None:
    security_example = _example("high-one", "python", "high", ("security", "tests"))
    tests_only = _example("low-one", "python", "low", ("tests",))
    missed = Prediction(id="high-one", prediction="Looks fine.", severity="nit", tags=("style",))
    caught = Prediction(
        id="low-one",
        prediction="Restore the expires_at check and add a regression test.",
        severity="low",
        tags=("security", "tests"),
    )
    report = build_eval_report(
        [security_example, tests_only],
        [missed, caught],
        [score_example(security_example, missed), score_example(tests_only, caught)],
    )
    by_tag = report["disagreement"]["by_tag"]
    assert list(by_tag) == ["security", "tests"]
    assert by_tag["security"]["count"] == 1
    assert by_tag["security"]["primary_counts"]["missed_security"] == 1
    assert by_tag["tests"]["count"] == 2
    assert by_tag["tests"]["primary_counts"]["missed_security"] == 1
    assert by_tag["tests"]["primary_counts"]["caught"] == 1
    assert report["disagreement"]["count"] == 2
    rows = [example_detail(security_example, missed), example_detail(tests_only, caught)]
    markdown = render_markdown(report, rows)
    html = render_html(report, rows)
    assert "### By tag" in markdown
    assert "| `security` | 1 | 1 | 0 | 0 | 0 |" in markdown
    assert "| `tests` | 2 | 1 | 0 | 0 | 1 |" in markdown
    assert "By tag" in html


def test_evaluate_cli_writes_markdown_and_html(tmp_path) -> None:
    golden_path = tmp_path / "golden.jsonl"
    prediction_path = tmp_path / "predictions.jsonl"
    write_jsonl(
        golden_path,
        [
            {
                "id": "one",
                "language": "python",
                "file_path": "auth.py",
                "context": "Refresh token flow.",
                "diff": "- expires_at check\n+ no check",
                "expected_comment": "Restore the expires_at check and add a regression test.",
                "severity": "high",
                "tags": ["security", "tests"],
                "rubric": {"must_mention": ["expires_at check", "regression test"]},
            }
        ],
    )
    write_jsonl(
        prediction_path,
        [
            {
                "id": "one",
                "prediction": "Restore the expires_at check and add a regression test.",
                "severity": "high",
                "tags": ["security", "tests"],
            }
        ],
    )
    aggregate_path = tmp_path / "eval.json"
    examples_path = tmp_path / "eval_examples.jsonl"
    md_path = tmp_path / "eval.md"
    html_path = tmp_path / "eval.html"
    assert (
        evaluate_main(
            [
                "--golden",
                str(golden_path),
                "--predictions",
                str(prediction_path),
                "--out",
                str(aggregate_path),
                "--per-example-out",
                str(examples_path),
                "--report-md",
                str(md_path),
                "--report-html",
                str(html_path),
            ]
        )
        == 0
    )
    aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
    assert aggregate["letter_grade"] == "A"
    assert aggregate["gate"] == "pass"
    assert "bootstrap_ci" not in aggregate
    assert aggregate["disagreement"]["primary_counts"]["caught"] == 1
    assert aggregate["disagreement"]["count"] == 1
    assert md_path.read_text(encoding="utf-8")
    assert "<details>" in html_path.read_text(encoding="utf-8")

    regenerated_md = tmp_path / "from_json.md"
    assert (
        report_main(
            [
                "--eval",
                str(aggregate_path),
                "--examples",
                str(examples_path),
                "--golden",
                str(golden_path),
                "--predictions",
                str(prediction_path),
                "--report-md",
                str(regenerated_md),
            ]
        )
        == 0
    )
    assert regenerated_md.read_text(encoding="utf-8")


def test_build_eval_report_omits_ci_for_two_examples() -> None:
    examples = [_example("one"), _example("two")]
    predictions = [
        Prediction(
            id=example.id,
            prediction=example.target_comment,
            severity="high",
            tags=("security", "tests"),
        )
        for example in examples
    ]
    scores = [
        score_example(example, prediction)
        for example, prediction in zip(examples, predictions, strict=True)
    ]
    report = build_eval_report(examples, predictions, scores)
    assert "bootstrap_ci" not in report
    assert report["letter_grade"] == "A"
