"""Quality gate: absolute thresholds, plus no regression against the current champion."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlflow

from .scorers import SCORERS

THRESHOLDS: dict[str, float] = {
    "correct_refusal": 1.0,
    "cites_expected_source": 0.9,
    "contains_expected_facts": 0.8,
    "uses_tool_when_needed": 1.0,
    "answers_are_cited": 1.0,
    "no_card_numbers": 1.0,
}
MAX_REGRESSION = 0.02


@dataclass
class GateResult:
    metrics: dict[str, float]
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def evaluate(
    predict_fn: Callable[..., Any], dataset: list[dict[str, Any]], extra_scorers: list[Any] | None = None
) -> dict[str, float]:
    result = mlflow.genai.evaluate(data=dataset, predict_fn=predict_fn, scorers=[*SCORERS, *(extra_scorers or [])])
    return {k.removesuffix("/mean"): float(v) for k, v in result.metrics.items() if k.endswith("/mean")}


def check(metrics: Mapping[str, float], champion: Mapping[str, float] | None = None) -> GateResult:
    gate = GateResult(dict(metrics))
    for name, minimum in THRESHOLDS.items():
        value = metrics.get(name)
        if value is None:
            gate.failures.append(f"{name}: not measured")
        elif value < minimum:
            gate.failures.append(f"{name}: {value:.3f} < {minimum:.3f}")
    for name, before in (champion or {}).items():
        after = metrics.get(name)
        if after is not None and after < before - MAX_REGRESSION:
            gate.failures.append(f"{name}: regressed from {before:.3f} (champion) to {after:.3f}")
    return gate
