"""Entry points for the bundle's jobs (python_wheel_task) and for local runs."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import asdict
from typing import Any

import mlflow

from .config import AgentConfig
from .corpus import load_chunks
from .evaluation.gate import check, evaluate, load_dataset
from .monitoring import breaches, summarize
from .registry import champion_metrics, deploy, log_agent, promote, register

_TABLE = re.compile(r"^[A-Za-z0-9_]+\.[A-Za-z0-9_]+\.[A-Za-z0-9_]+$")


def _agent_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--prompt-version", default="v1")
    p.add_argument("--llm", choices=["databricks", "scripted"], default="scripted")
    p.add_argument("--llm-endpoint", default=AgentConfig().llm_endpoint)
    p.add_argument("--retriever", choices=["local", "vector_search"], default="local")
    p.add_argument("--policies-path", default="data/policies")
    p.add_argument("--vector-search-endpoint")
    p.add_argument("--vector-search-index")
    p.add_argument("--transactions", choices=["csv", "sql_warehouse"], default="csv")
    p.add_argument("--transactions-path", default="data/transactions.csv")
    p.add_argument("--transactions-table")
    p.add_argument("--sql-warehouse-id")


def _config(a: argparse.Namespace) -> AgentConfig:
    return AgentConfig(
        prompt_version=a.prompt_version,
        llm=a.llm,
        llm_endpoint=a.llm_endpoint,
        retriever=a.retriever,
        policies_path=a.policies_path,
        vector_search_endpoint=a.vector_search_endpoint,
        vector_search_index=a.vector_search_index,
        transactions=a.transactions,
        transactions_path=a.transactions_path,
        transactions_table=a.transactions_table,
        sql_warehouse_id=a.sql_warehouse_id,
    )


def _table(name: str) -> str:
    if not _TABLE.match(name):
        raise SystemExit(f"not a catalog.schema.table name: {name}")
    return name


def evaluate_main(argv: list[str] | None = None) -> None:
    """Log a candidate, evaluate the logged model, gate it, and register it as the challenger."""
    p = argparse.ArgumentParser(prog="llmops-evaluate")
    _agent_args(p)
    p.add_argument("--model-name", default="support_agent")
    p.add_argument("--dataset", default="data/eval/golden.jsonl")
    p.add_argument("--experiment")
    p.add_argument("--registry-uri", help="databricks-uc on Databricks")
    p.add_argument("--judges", action="store_true", help="add the Databricks LLM judges")
    p.add_argument("--no-register", action="store_true")
    a = p.parse_args(argv)

    if a.registry_uri:
        mlflow.set_registry_uri(a.registry_uri)
    if a.experiment:
        mlflow.set_experiment(a.experiment)
    judges: list[Any] = []
    if a.judges:
        from .evaluation.judges import databricks_judges

        judges = databricks_judges()

    config = _config(a)
    with mlflow.start_run(run_name=f"candidate-{config.prompt_version}"):
        info = log_agent(config)
        served = mlflow.pyfunc.load_model(info.model_uri)  # evaluate what would be registered

        def predict_fn(question: str) -> dict[str, Any]:
            response: dict[str, Any] = served.predict({"input": [{"role": "user", "content": question}]})
            return response

        metrics = evaluate(predict_fn, load_dataset(a.dataset), judges)
        gate = check(metrics, champion_metrics(a.model_name))
        mlflow.log_metrics({f"gate.{k}": v for k, v in metrics.items()})
        mlflow.set_tag("gate", "passed" if gate.passed else "failed")

    for name, value in sorted(metrics.items()):
        print(f"{name:28s} {value:.3f}")
    if not gate.passed:
        print("GATE FAILED\n  " + "\n  ".join(gate.failures))
        sys.exit(1)
    print("GATE PASSED")
    if not a.no_register:
        version = register(info.model_uri, a.model_name, metrics)
        print(f"registered {a.model_name} v{version} as challenger")


def promote_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="llmops-promote")
    p.add_argument("--model-name", required=True)
    p.add_argument("--registry-uri")
    p.add_argument("--endpoint")
    p.add_argument("--catalog")
    p.add_argument("--schema")
    a = p.parse_args(argv)
    if a.registry_uri:
        mlflow.set_registry_uri(a.registry_uri)
    version = promote(a.model_name)
    print(f"{a.model_name} v{version} is now champion")
    if a.endpoint:
        deploy(a.endpoint, a.model_name, version, a.catalog, a.schema)
        print(f"serving v{version} on {a.endpoint}")


def build_index_main(argv: list[str] | None = None) -> None:
    """Write policy chunks to a Delta table and (optionally) sync a Vector Search index on it."""
    p = argparse.ArgumentParser(prog="llmops-build-index")
    p.add_argument("--policies-path", required=True)
    p.add_argument("--table", required=True)
    p.add_argument("--vector-search-endpoint")
    p.add_argument("--vector-search-index")
    p.add_argument("--embedding-endpoint", default="databricks-gte-large-en")
    p.add_argument("--transactions-csv", help="demo transactions to load for the tool")
    p.add_argument("--transactions-table")
    a = p.parse_args(argv)
    chunks = load_chunks(a.policies_path)

    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()
    if a.transactions_csv and a.transactions_table:
        import csv

        with open(a.transactions_csv, newline="") as f:
            rows = list(csv.DictReader(f))
        spark.createDataFrame(rows).write.mode("overwrite").saveAsTable(_table(a.transactions_table))
        print(f"wrote {len(rows)} transactions to {a.transactions_table}")
    (
        spark.createDataFrame([asdict(c) for c in chunks])
        .write.mode("overwrite")
        .option("delta.enableChangeDataFeed", "true")
        .saveAsTable(_table(a.table))
    )
    print(f"wrote {len(chunks)} chunks to {a.table}")
    if not a.vector_search_endpoint:
        return
    from databricks.vector_search.client import VectorSearchClient

    vsc = VectorSearchClient(disable_notice=True)
    index = _table(a.vector_search_index)
    if index in {i["name"] for i in vsc.list_indexes(a.vector_search_endpoint).get("vector_indexes", [])}:
        vsc.get_index(a.vector_search_endpoint, index).sync()
    else:
        vsc.create_delta_sync_index(
            endpoint_name=a.vector_search_endpoint,
            index_name=index,
            source_table_name=a.table,
            pipeline_type="TRIGGERED",
            primary_key="chunk_id",
            embedding_source_column="text",
            embedding_model_endpoint_name=a.embedding_endpoint,
        )
    print(f"synced {index}")


def monitor_main(argv: list[str] | None = None) -> None:
    """Summarise the last hours of the inference table; fail the job on a breach."""
    p = argparse.ArgumentParser(prog="llmops-monitor")
    p.add_argument("--inference-table", required=True)
    p.add_argument("--metrics-table", required=True)
    p.add_argument("--hours", type=int, default=24)
    a = p.parse_args(argv)

    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()
    rows = spark.sql(
        f"SELECT status_code, execution_duration_ms, response FROM {_table(a.inference_table)} "
        "WHERE request_time >= current_timestamp() - make_interval(0, 0, 0, 0, :hours)",
        args={"hours": a.hours},
    ).collect()
    metrics = summarize(r.asDict() for r in rows)
    spark.createDataFrame([{**asdict(metrics), "window_hours": a.hours}]).write.mode("append").saveAsTable(
        _table(a.metrics_table)
    )
    print(metrics)
    found = breaches(metrics)
    if found:
        print("QUALITY BREACH\n  " + "\n  ".join(found))
        sys.exit(1)
