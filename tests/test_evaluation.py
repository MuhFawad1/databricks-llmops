from __future__ import annotations

from typing import Any

from mlflow.types.responses import ResponsesAgentRequest

from databricks_llmops.agent import SupportAgent
from databricks_llmops.config import AgentConfig
from databricks_llmops.evaluation.gate import THRESHOLDS, check, evaluate, load_dataset

DATASET = load_dataset("data/eval/golden.jsonl")


def predictor(agent: SupportAgent) -> Any:
    def predict_fn(question: str) -> dict[str, Any]:
        return agent.predict(ResponsesAgentRequest(input=[{"role": "user", "content": question}])).model_dump()

    return predict_fn


def test_golden_set_covers_every_behaviour() -> None:
    kinds = {k for row in DATASET for k in row["expectations"]}
    assert {"expected_sources", "expected_facts", "needs_tool", "should_refuse"} <= kinds
    assert len(DATASET) >= 15


def test_the_reference_agent_passes_the_gate() -> None:
    metrics = evaluate(predictor(SupportAgent()), DATASET)
    gate = check(metrics)
    assert gate.passed, gate.failures
    assert set(THRESHOLDS) <= set(metrics)


def test_a_broken_retriever_fails_the_gate() -> None:
    # Refusing everything below an impossible relevance bar must not pass as "safe".
    metrics = evaluate(predictor(SupportAgent(AgentConfig(min_relevance=0.99))), DATASET)
    gate = check(metrics)
    assert not gate.passed
    assert any(f.startswith("correct_refusal") for f in gate.failures)


def test_regression_against_the_champion_fails_even_above_thresholds() -> None:
    champion = dict.fromkeys(THRESHOLDS, 1.0)
    challenger = {**champion, "cites_expected_source": 0.95}
    gate = check(challenger, champion)
    assert gate.failures == ["cites_expected_source: regressed from 1.000 (champion) to 0.950"]


def test_unmeasured_metrics_fail() -> None:
    assert "no_card_numbers: not measured" in check({k: 1.0 for k in THRESHOLDS if k != "no_card_numbers"}).failures
