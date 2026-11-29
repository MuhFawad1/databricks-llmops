"""The model behind the agent: a Databricks serving endpoint, or a scripted stand-in."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import mlflow
from mlflow.entities import SpanType

from .guardrails import transaction_ids
from .text import terms


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ChatResult:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)


class ChatModel(Protocol):
    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatResult: ...


class DatabricksChatModel:
    """Any chat endpoint on Databricks Model Serving, through its OpenAI-compatible API.

    The workspace client resolves credentials the same way everywhere: a CLI profile on a
    laptop, OAuth in a job, and automatic credentials inside a serving endpoint.
    """

    def __init__(self, endpoint: str, max_tokens: int, client: Any | None = None) -> None:
        if client is None:
            from databricks.sdk import WorkspaceClient

            client = WorkspaceClient().serving_endpoints.get_open_ai_client()
            mlflow.openai.autolog()  # one LLM span per call, with token usage
        self._client = client
        self._endpoint = endpoint
        self._max_tokens = max_tokens

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatResult:
        response = self._client.chat.completions.create(
            model=self._endpoint,
            messages=messages,
            tools=tools or None,
            max_tokens=self._max_tokens,
        )
        message = response.choices[0].message
        calls = [
            ToolCall(c.id, c.function.name, json.loads(c.function.arguments or "{}"))
            for c in (message.tool_calls or [])
        ]
        return ChatResult(message.content, calls)


class ScriptedChatModel:
    """A deterministic stand-in for tests and offline evaluation.

    It honours the same contract the system prompt gives a real model: answer only from
    the numbered sources, cite them, and ask for the transaction tool when the question
    names a transaction. Offline evaluation therefore exercises retrieval, guardrails, the
    tool loop and citation handling without a model endpoint (docs/adr/0003).
    """

    @mlflow.trace(span_type=SpanType.CHAT_MODEL, name="scripted_model")
    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatResult:
        question = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        tool_outputs = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        ids = transaction_ids(question)
        if tools and ids and not tool_outputs:
            return ChatResult(None, [ToolCall("call_1", "get_transaction_status", {"transaction_id": ids[0]})])

        # Each source line is "[n] Document: Section: text"; titles count towards relevance.
        sources = re.findall(r"^\[(\d+)\] ([^:\n]+: [^:\n]+): (.+)$", messages[0]["content"], re.MULTILINE)
        q = set(terms(question))
        parts: list[str] = []
        for out in tool_outputs:
            if out.get("found"):
                parts.append(
                    f"Transaction {out['transaction_id']} is {out['status']}: "
                    f"{out['amount']} {out['currency']} at {out['merchant']}."
                )
            else:
                parts.append("I could not find that transaction.")
        # Like a model reading every source: quote the relevant sentences of the sources that
        # match the question best (up to two, in retrieval order), citing each one.
        overlaps = [len(q & set(terms(f"{title} {text}"))) for _, title, text in sources]
        best = max(overlaps, default=0)
        chosen = [src for src, n in zip(sources, overlaps, strict=True) if best and n >= max(1, best - 1)][:2]
        for number, _, text in chosen:
            sentences = re.split(r"(?<=\.) ", text)
            relevant = [s for s in sentences if q & set(terms(s))][:3] or sentences[:1]
            parts.append(" ".join(relevant) + f" [{number}]")
        return ChatResult(" ".join(parts) or "I can't help with that from our policies.")
