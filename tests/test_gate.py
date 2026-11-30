import json

from review_tuner.findings import gate_main


def _write(path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_gate_passes_when_drop_is_zero(tmp_path, capsys) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write(baseline, {"composite": 0.8})
    _write(candidate, {"composite": 0.8})
    assert (
        gate_main(
            ["--baseline", str(baseline), "--candidate", str(candidate), "--max-drop", "0.02"]
        )
        == 0
    )
    assert "pass:" in capsys.readouterr().out


def test_gate_fails_when_candidate_drops_too_far(tmp_path, capsys) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write(baseline, {"composite": 0.5})
    _write(candidate, {"composite": 0.4})
    assert (
        gate_main(
            ["--baseline", str(baseline), "--candidate", str(candidate), "--max-drop", "0.02"]
        )
        == 1
    )
    message = capsys.readouterr().out
    assert "0.5000" in message
    assert "0.4000" in message
    assert "0.1000" in message


def test_gate_exits_2_when_composite_missing(tmp_path, capsys) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write(baseline, {"composite": 0.5})
    _write(candidate, {"count": 1})
    assert gate_main(["--baseline", str(baseline), "--candidate", str(candidate)]) == 2
    assert "missing composite" in capsys.readouterr().err


def test_gate_reads_nested_composite(tmp_path) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write(baseline, {"aggregate": {"composite": 0.5}})
    _write(candidate, {"summary": {"composite": 0.5}})
    assert gate_main(["--baseline", str(baseline), "--candidate", str(candidate)]) == 0


def test_gate_passes_when_drop_equals_max(tmp_path) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write(baseline, {"composite": 1})
    _write(candidate, {"composite": 0.5})
    assert (
        gate_main(
            ["--baseline", str(baseline), "--candidate", str(candidate), "--max-drop", "0.5"]
        )
        == 0
    )


def test_gate_fails_when_missed_security_rises(tmp_path, capsys) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write(
        baseline,
        {"composite": 0.8, "disagreement": {"count": 2, "primary_counts": {"missed_security": 1}}},
    )
    _write(
        candidate,
        {"composite": 0.8, "disagreement": {"primary_counts": {"missed_security": 3}}},
    )
    assert (
        gate_main(
            [
                "--baseline",
                str(baseline),
                "--candidate",
                str(candidate),
                "--max-missed-security",
                "0",
            ]
        )
        == 1
    )
    message = capsys.readouterr().out
    assert "missed_security" in message
    assert "rise 2.0000" in message


def test_gate_allows_missed_security_rise_within_max(tmp_path) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write(baseline, {"composite": 0.8, "disagreement": {"missed_security": 1}})
    _write(
        candidate,
        {"aggregate": {"composite": 0.8, "disagreement": {"primary_counts": {"missed_security": 2}}}},
    )
    assert (
        gate_main(
            [
                "--baseline",
                str(baseline),
                "--candidate",
                str(candidate),
                "--max-missed-security",
                "1",
            ]
        )
        == 0
    )


def test_gate_exits_2_when_missed_security_missing(tmp_path, capsys) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write(baseline, {"composite": 0.8, "disagreement": {"primary_counts": {"missed_security": 0}}})
    _write(candidate, {"composite": 0.8})
    assert (
        gate_main(
            [
                "--baseline",
                str(baseline),
                "--candidate",
                str(candidate),
                "--max-missed-security",
                "0",
            ]
        )
        == 2
    )
    assert "missing missed_security" in capsys.readouterr().err


def test_gate_fails_when_line_hit_drops(tmp_path, capsys) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write(baseline, {"composite": 0.8, "disagreement": {"mean_line_hit": 1.0}})
    _write(candidate, {"composite": 0.8, "disagreement": {"mean_line_hit": 0.4}})
    assert (
        gate_main(
            [
                "--baseline",
                str(baseline),
                "--candidate",
                str(candidate),
                "--max-line-hit-drop",
                "0.1",
            ]
        )
        == 1
    )
    message = capsys.readouterr().out
    assert "line_hit" in message
    assert "drop 0.6000" in message


def test_gate_allows_line_hit_drop_equal_to_max(tmp_path) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write(baseline, {"composite": 0.8, "disagreement": {"mean_line_hit": 0.5}})
    _write(
        candidate,
        {"aggregate": {"composite": 0.8, "disagreement": {"mean_line_hit": 0.0}}},
    )
    assert (
        gate_main(
            [
                "--baseline",
                str(baseline),
                "--candidate",
                str(candidate),
                "--max-line-hit-drop",
                "0.5",
            ]
        )
        == 0
    )


def test_gate_exits_2_when_line_hit_missing(tmp_path, capsys) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    _write(baseline, {"composite": 0.8, "disagreement": {"mean_line_hit": 1}})
    _write(candidate, {"composite": 0.8})
    assert (
        gate_main(
            [
                "--baseline",
                str(baseline),
                "--candidate",
                str(candidate),
                "--max-line-hit-drop",
                "0",
            ]
        )
        == 2
    )
    assert "missing mean_line_hit" in capsys.readouterr().err


def test_gate_exits_2_when_report_is_unreadable(tmp_path, capsys) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    baseline.write_text("{", encoding="utf-8")
    _write(candidate, {"composite": 0.5})
    assert gate_main(["--baseline", str(baseline), "--candidate", str(candidate)]) == 2
    assert "could not read composite" in capsys.readouterr().err
