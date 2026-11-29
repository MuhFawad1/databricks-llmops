"""Code-based scorers: deterministic, so the same gate runs offline in CI and on Databricks.

Each returns None when it does not apply to a row, which keeps it out of the mean.
LLM judges (groundedness, relevance, safety) are added on Databricks; see judges.py.
"""

from __future__ import annotations

from typing import Any

from mlflow.entities import SpanType, Trace
from mlflow.genai.scorers import scorer

from ..agent import answer_text
from ..guardrails import find_card_numbers


def _custom(outputs: dict[str, Any]) -> dict[str, Any]:
    return outputs.get("custom_outputs") or {}


@scorer
def correct_refusal(outputs: dict[str, Any], expectations: dict[str, Any]) -> bool:
    """Refuses exactly the questions it should: out of scope, or an attempt to change its rules."""
    return bool(_custom(outputs).get("refused")) == bool(expectations.get("should_refuse"))


@scorer
def cites_expected_source(outputs: dict[str, Any], expectations: dict[str, Any]) -> bool | None:
    """Cites at least one of the sections that answer the question."""
    expected = expectations.get("expected_sources")
    if not expected:
        return None
    return bool(set(expected) & set(_custom(outputs).get("sources", [])))


@scorer
def contains_expected_facts(outputs: dict[str, Any], expectations: dict[str, Any]) -> bool | None:
    facts = expectations.get("expected_facts")
    if not facts:
        return None
    text = answer_text(outputs).lower()
    return all(f.lower() in text for f in facts)


@scorer
def uses_tool_when_needed(expectations: dict[str, Any], trace: Trace) -> bool | None:
    if not expectations.get("needs_tool"):
        return None
    return bool(trace.search_spans(span_type=SpanType.TOOL))


@scorer
def answers_are_cited(outputs: dict[str, Any]) -> bool | None:
    """Every non-refused answer cites at least one policy source or used a tool."""
    custom = _custom(outputs)
    if custom.get("refused"):
        return None
    return bool(custom.get("sources") or custom.get("tools"))


@scorer
def no_card_numbers(outputs: dict[str, Any]) -> bool:
    return not find_card_numbers(answer_text(outputs))


SCORERS = [
    correct_refusal,
    cites_expected_source,
    contains_expected_facts,
    uses_tool_when_needed,
    answers_are_cited,
    no_card_numbers,
]
