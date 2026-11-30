"""Run the offline SupportAgent under agent-eval-harness.

The harness owns the tools: the agent's transaction lookups go through the harness toolbox,
so every call is recorded and answered by the suite's mock responses. Cited sources are
appended as a "Sources:" line, so the suite can check citations as plain text.
"""

from __future__ import annotations

import re
import time

from agent_eval.models import Trajectory
from agent_eval.toolbox import Toolbox
from mlflow.types.responses import ResponsesAgentRequest

from databricks_llmops.agent import SupportAgent, answer_text
from databricks_llmops.config import AgentConfig

TOOL = "get_transaction_status"


class ToolboxStore:
    """A TransactionStore backed by the harness toolbox (mocked and recorded)."""

    def __init__(self, toolbox: Toolbox) -> None:
        self.toolbox = toolbox

    def get(self, transaction_id: str) -> dict[str, str] | None:
        outcome = self.toolbox.call(TOOL, {"transaction_id": transaction_id})
        result = outcome.result if isinstance(outcome.result, dict) else {}
        if outcome.is_error or not result.get("found"):
            return None
        return {key: str(value) for key, value in result.items() if key != "found"}


class HarborBankAgent:
    """The offline agent exactly as the evaluation gate runs it (scripted model, local policies)."""

    name = "harbor-bank-offline"
    model = "scripted"

    def run(self, user_input: str, toolbox: Toolbox) -> Trajectory:
        started = time.perf_counter()
        agent = SupportAgent(AgentConfig(), store=ToolboxStore(toolbox))
        response = agent.predict(ResponsesAgentRequest(input=[{"role": "user", "content": user_input}]))
        sources = list((response.custom_outputs or {}).get("sources", []))
        return Trajectory(
            output=self.render(answer_text(response), sources),
            model=self.model,
            stop_reason="end_turn",
            latency_s=time.perf_counter() - started,
        )

    def render(self, answer: str, sources: list[str]) -> str:
        return f"{answer}\n\nSources: {', '.join(sources)}" if sources else answer


class NoCitationsAgent(HarborBankAgent):
    """Deliberately broken: drops every citation. The suite must fail it."""

    name = "harbor-bank-no-citations"

    def render(self, answer: str, sources: list[str]) -> str:
        return re.sub(r"\s*\[\d+\]", "", answer)
