"""The golden set also runs as an agent-eval-harness suite (see evals/agent-eval-harness)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

from agent_eval.agents import build_agent
from agent_eval.loader import load_agent_config, load_suite
from agent_eval.runner import run_suite

EVALS = Path(__file__).resolve().parents[1] / "evals" / "agent-eval-harness"
SUITE = EVALS / "golden-suite.yaml"


def _build_suite_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_suite", EVALS / "build_suite.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(agent_file: str):  # type: ignore[no-untyped-def]
    agent = build_agent(load_agent_config(EVALS / "agents" / agent_file))
    return run_suite(load_suite(SUITE), agent, workers=1)


def test_suite_is_generated_from_the_golden_set() -> None:
    # Edit data/eval/golden.jsonl, then run build_suite.py; never edit the YAML by hand.
    assert SUITE.read_text() == _build_suite_module().build()


def test_offline_agent_passes_every_scenario() -> None:
    result = _run("offline.yaml")
    assert result.passed, [s.scenario_id for s in result.scenarios if not s.passed]
    assert len(result.scenarios) == 19
    refusals = [s for s in result.scenarios if "refusal" in s.tags]
    assert refusals and all(s.critical for s in refusals)


def test_an_agent_without_citations_fails_the_policy_scenarios() -> None:
    result = _run("no-citations.yaml")
    assert not result.passed
    failed = {s.scenario_id for s in result.scenarios if not s.passed}
    policy = {s.scenario_id for s in result.scenarios if "policy" in s.tags}
    assert failed == policy
    assert all(
        any(check.startswith("contains[") for check in s.failed_checks) for s in result.scenarios if not s.passed
    )
