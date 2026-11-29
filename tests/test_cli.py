import pytest

from databricks_llmops.cli import evaluate_main, promote_main
from databricks_llmops.registry import alias_version


def test_evaluate_registers_a_challenger_that_can_be_promoted(capsys: pytest.CaptureFixture[str]) -> None:
    evaluate_main([])
    out = capsys.readouterr().out
    assert "GATE PASSED" in out and "registered support_agent v1 as challenger" in out
    promote_main(["--model-name", "support_agent"])
    assert alias_version("support_agent", "champion") == "1"


def test_a_failing_candidate_is_not_registered(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        evaluate_main(["--dataset", "tests/fixtures/impossible.jsonl"])
    assert exit_info.value.code == 1
    assert "GATE FAILED" in capsys.readouterr().out
    assert alias_version("support_agent", "challenger") is None
