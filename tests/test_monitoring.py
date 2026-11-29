import json

from databricks_llmops.monitoring import THRESHOLDS, Metrics, breaches, summarize


def row(
    status: int = 200, ms: float = 900, refused: bool = False, sources: list[str] | None = None, text: str = "ok [1]"
) -> dict:
    body = {
        "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
        "custom_outputs": {"refused": refused, "sources": ["a"] if sources is None else sources, "tools": []},
    }
    return {"status_code": status, "execution_duration_ms": ms, "response": json.dumps(body)}


def test_summarize_counts_label_free_signals() -> None:
    rows = [
        row(),
        row(refused=True, sources=[]),
        row(sources=[]),
        row(status=500),
        row(text="card 4111 1111 1111 1111"),
    ]
    m = summarize(rows)
    assert m.requests == 5
    assert m.error_rate == 0.2
    assert m.refusal_rate == 0.25
    assert m.uncited_rate == 1 / 3
    assert m.card_number_leaks == 1


def test_breaches_name_each_signal() -> None:
    found = breaches(summarize([row(), row(text="4111 1111 1111 1111"), row(ms=12000)]))
    assert any(f.startswith("card_number_leaks") for f in found)
    assert any(f.startswith("p95_latency_ms") for f in found)


def test_no_traffic_is_not_a_breach() -> None:
    assert breaches(Metrics(0, 0, 0, 0, 0, 0)) == []
    assert set(THRESHOLDS) == {"error_rate", "p95_latency_ms", "refusal_rate", "uncited_rate", "card_number_leaks"}
