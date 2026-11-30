"""The one tool the agent may call: read-only transaction status."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Protocol

import mlflow
from mlflow.entities import SpanType

from .config import AgentConfig

TRANSACTION_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_transaction_status",
        "description": "Status, amount and merchant of one card transaction, by its ID (txn_ followed by digits).",
        "parameters": {
            "type": "object",
            # No "pattern": some model APIs (Databricks Foundation Model APIs) reject it.
            # call_tool validates the format before anything is queried.
            "properties": {"transaction_id": {"type": "string", "description": "txn_ followed by 4 to 12 digits"}},
            "required": ["transaction_id"],
            "additionalProperties": False,
        },
    },
}
_ID = re.compile(r"^txn_[0-9]{4,12}$")
_FIELDS = ("transaction_id", "status", "amount", "currency", "merchant", "posted_date")


class TransactionStore(Protocol):
    def get(self, transaction_id: str) -> dict[str, str] | None: ...


class CsvTransactionStore:
    def __init__(self, path: str | Path) -> None:
        with open(path, newline="") as f:
            self._rows = {r["transaction_id"]: r for r in csv.DictReader(f)}

    def get(self, transaction_id: str) -> dict[str, str] | None:
        return self._rows.get(transaction_id)


class SqlWarehouseTransactionStore:
    """A Unity Catalog table, queried through a SQL warehouse with bound parameters."""

    def __init__(self, table: str, warehouse_id: str, client: Any | None = None) -> None:
        if client is None:
            from databricks.sdk import WorkspaceClient

            client = WorkspaceClient()
        self._client, self._table, self._warehouse = client, table, warehouse_id

    def get(self, transaction_id: str) -> dict[str, str] | None:
        from databricks.sdk.service.sql import StatementParameterListItem

        result = self._client.statement_execution.execute_statement(
            warehouse_id=self._warehouse,
            statement=f"SELECT {', '.join(_FIELDS)} FROM IDENTIFIER(:table) WHERE transaction_id = :id",
            parameters=[
                StatementParameterListItem(name="table", value=self._table),
                StatementParameterListItem(name="id", value=transaction_id),
            ],
            wait_timeout="10s",
        )
        rows = (result.result and result.result.data_array) or []
        return dict(zip(_FIELDS, rows[0], strict=True)) if rows else None


def build_store(config: AgentConfig) -> TransactionStore:
    if config.transactions == "sql_warehouse":
        if not (config.transactions_table and config.sql_warehouse_id):
            raise ValueError("sql_warehouse needs transactions_table and sql_warehouse_id")
        return SqlWarehouseTransactionStore(config.transactions_table, config.sql_warehouse_id)
    return CsvTransactionStore(config.transactions_path)


@mlflow.trace(span_type=SpanType.TOOL, name="get_transaction_status")
def call_tool(name: str, arguments: dict[str, Any], store: TransactionStore) -> str:
    """Run a tool call from the model. Unknown tools and malformed IDs never reach the store."""
    if name != "get_transaction_status":
        return json.dumps({"error": f"unknown tool {name}"})
    transaction_id = str(arguments.get("transaction_id", ""))
    if not _ID.match(transaction_id):
        return json.dumps({"error": "transaction_id must look like txn_1234"})
    row = store.get(transaction_id)
    return json.dumps({"found": True, **row} if row else {"found": False, "transaction_id": transaction_id})
