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


def test_gate_exits_2_when_report_is_unreadable(tmp_path, capsys) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    baseline.write_text("{", encoding="utf-8")
    _write(candidate, {"composite": 0.5})
    assert gate_main(["--baseline", str(baseline), "--candidate", str(candidate)]) == 2
    assert "could not read composite" in capsys.readouterr().err
