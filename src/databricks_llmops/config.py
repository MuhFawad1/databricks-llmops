"""Agent configuration, passed as the MLflow model_config when the agent is logged."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AgentConfig(BaseModel):
    """Everything that changes the agent's behaviour, so each version is reproducible."""

    model_config = ConfigDict(extra="forbid")

    prompt_version: str = "v1"
    llm: Literal["databricks", "scripted"] = "scripted"
    llm_endpoint: str = Field(
        default="databricks-meta-llama-3-3-70b-instruct",
        description="Databricks serving endpoint (Foundation Model API or external model).",
    )
    max_tokens: int = Field(default=800, ge=64, le=4096)
    max_tool_rounds: int = Field(default=3, ge=0, le=5)

    retriever: Literal["local", "vector_search"] = "local"
    policies_path: str = "data/policies"
    corpus: list[dict[str, str]] | None = Field(
        default=None,
        description="Policy chunks baked into the logged model, so each version pins its corpus.",
    )
    vector_search_endpoint: str | None = None
    vector_search_index: str | None = None
    top_k: int = Field(default=4, ge=1, le=10)
    min_relevance: float = Field(
        default=0.12,
        ge=0.0,
        le=1.0,
        description="Below this retrieval score the agent refuses instead of calling the model.",
    )

    transactions: Literal["csv", "sql_warehouse"] = "csv"
    transactions_path: str = "data/transactions.csv"
    transactions_table: str | None = None
    sql_warehouse_id: str | None = None
