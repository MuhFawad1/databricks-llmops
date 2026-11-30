"""Production signals from the serving endpoint's traffic.

Two sources give the same rows: the endpoint's MLflow traces (works everywhere,
including Databricks Free Edition) or its AI Gateway inference table (paid workspaces).
No labels exist in production, so the checks are the label-free ones the offline gate
also uses: refusals, citations, leaked card numbers, errors and latency.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from .agent import answer_text
from .guardrails import find_card_numbers

THRESHOLDS = {
    "error_rate": 0.02,
    "p95_latency_ms": 8000.0,
    "refusal_rate": 0.30,
    "uncited_rate": 0.05,
    "card_number_leaks": 0.0,
}


@dataclass(frozen=True)
class Metrics:
    requests: int
    error_rate: float
    p95_latency_ms: float
    refusal_rate: float
    uncited_rate: float
    card_number_leaks: float


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]


def rows_from_traces(traces: Iterable[Any]) -> list[dict[str, Any]]:
    """Inference-table-shaped rows from MLflow traces logged by the serving endpoint."""
    rows = []
    for t in traces:
        state = str(getattr(t.info, "state", "OK"))
        rows.append(
            {
                "status_code": 200 if state.endswith("OK") else 500,
                "execution_duration_ms": getattr(t.info, "execution_duration", None),
                "response": t.data.response,
            }
        )
    return rows


def summarize(rows: Iterable[Mapping[str, Any]]) -> Metrics:
    rows = list(rows)
    ok = [r for r in rows if int(r.get("status_code") or 0) == 200]
    refused = uncited = leaks = 0
    for row in ok:
        response = row.get("response")
        body = json.loads(response) if isinstance(response, str) else (response or {})
        custom = body.get("custom_outputs") or {}
        if custom.get("refused"):
            refused += 1
        elif not (custom.get("sources") or custom.get("tools")):
            uncited += 1
        leaks += bool(find_card_numbers(answer_text(body)))
    answered = len(ok) - refused
    return Metrics(
        requests=len(rows),
        error_rate=(len(rows) - len(ok)) / len(rows) if rows else 0.0,
        p95_latency_ms=_p95(
            [float(r["execution_duration_ms"]) for r in rows if r.get("execution_duration_ms") is not None]
        ),
        refusal_rate=refused / len(ok) if ok else 0.0,
        uncited_rate=uncited / answered if answered else 0.0,
        card_number_leaks=float(leaks),
    )


def breaches(metrics: Metrics, thresholds: Mapping[str, float] = THRESHOLDS) -> list[str]:
    if metrics.requests == 0:
        return []
    return [
        f"{name}: {getattr(metrics, name):.3f} > {limit:.3f}"
        for name, limit in thresholds.items()
        if getattr(metrics, name) > limit
    ]
