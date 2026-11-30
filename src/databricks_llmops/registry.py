"""Log, register and promote agent versions; deploy the champion behind AI Gateway."""

from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models.model import ModelInfo

from .config import AgentConfig
from .corpus import load_chunks

PACKAGE_DIR = Path(__file__).parent
CHALLENGER, CHAMPION = "challenger", "champion"
EVAL_TAG = "eval_"


def _tag_safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)


# AI Gateway writes <catalog>.<schema>.support_agent_payload; each target has its own schema.
INFERENCE_TABLE_PREFIX = "support_agent"
AI_GATEWAY_FEATURES = frozenset({"inference_tables", "usage_tracking", "rate_limits"})
REQUIREMENTS = [
    "mlflow>=3.8",
    "openai>=1.60",
    "scikit-learn>=1.5",
    "pydantic>=2.7",
    "databricks-sdk>=0.40",
    "databricks-vectorsearch>=0.50",
]
INPUT_EXAMPLE = {"input": [{"role": "user", "content": "How long do I have to dispute a card transaction?"}]}


def _resources(config: AgentConfig) -> list[Any]:
    """Databricks resources the endpoint needs credentials for (automatic auth passthrough)."""
    from mlflow.models.resources import (
        DatabricksServingEndpoint,
        DatabricksSQLWarehouse,
        DatabricksTable,
        DatabricksVectorSearchIndex,
    )

    resources: list[Any] = []
    if config.llm == "databricks":
        resources.append(DatabricksServingEndpoint(endpoint_name=config.llm_endpoint))
    if config.retriever == "vector_search" and config.vector_search_index:
        resources.append(DatabricksVectorSearchIndex(index_name=config.vector_search_index))
    if config.transactions == "sql_warehouse" and config.sql_warehouse_id and config.transactions_table:
        resources.append(DatabricksSQLWarehouse(warehouse_id=config.sql_warehouse_id))
        resources.append(DatabricksTable(table_name=config.transactions_table))
    return resources


def log_agent(config: AgentConfig, name: str = "support_agent") -> ModelInfo:
    if config.retriever == "local" and config.corpus is None:
        config = config.model_copy(update={"corpus": [asdict(c) for c in load_chunks(config.policies_path)]})
    return mlflow.pyfunc.log_model(
        name=name,
        python_model=str(PACKAGE_DIR / "serving.py"),
        model_config=config.model_dump(),
        code_paths=[str(PACKAGE_DIR)],
        resources=_resources(config) or None,
        input_example=INPUT_EXAMPLE,
        pip_requirements=REQUIREMENTS,
    )


def register(model_uri: str, name: str, metrics: dict[str, float]) -> str:
    """Register a version that passed the gate and make it the challenger."""
    version = mlflow.register_model(model_uri, name)
    client = MlflowClient()
    for metric, value in metrics.items():
        # Unity Catalog rejects tag keys containing . = > < % & ? or \
        client.set_model_version_tag(name, version.version, f"{EVAL_TAG}{_tag_safe(metric)}", f"{value:.4f}")
    client.set_model_version_tag(name, version.version, "gate", "passed")
    client.set_registered_model_alias(name, CHALLENGER, version.version)
    return str(version.version)


def alias_version(name: str, alias: str) -> str | None:
    try:
        return str(MlflowClient().get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def champion_metrics(name: str) -> dict[str, float] | None:
    version = alias_version(name, CHAMPION)
    if version is None:
        return None
    tags = MlflowClient().get_model_version(name, version).tags
    return {k.removeprefix(EVAL_TAG): float(v) for k, v in tags.items() if k.startswith(EVAL_TAG)}


def promote(name: str) -> str:
    """Move the champion alias to the challenger. Only a gated version can be promoted."""
    client = MlflowClient()
    version = alias_version(name, CHALLENGER)
    if version is None:
        raise RuntimeError(f"{name} has no {CHALLENGER} version")
    if client.get_model_version(name, version).tags.get("gate") != "passed":
        raise RuntimeError(f"{name} v{version} did not pass the evaluation gate")
    client.set_registered_model_alias(name, CHAMPION, version)
    return version


def deploy(
    endpoint: str,
    model_name: str,
    version: str,
    catalog: str,
    schema: str,
    *,
    features: frozenset[str] = frozenset(),
    trace_experiment_id: str | None = None,
    client: Any | None = None,
) -> None:
    """Serve a version behind AI Gateway with the given features (see AI_GATEWAY_FEATURES).

    Databricks Free Edition supports none of them on custom model endpoints (verified on
    a live workspace), so they are switched on per target. With trace_experiment_id, the
    endpoint logs an MLflow trace per request to that experiment, which monitoring reads
    on any workspace.
    """
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.errors import NotFound
    from databricks.sdk.service.serving import (
        AiGatewayConfig,
        AiGatewayInferenceTableConfig,
        AiGatewayRateLimit,
        AiGatewayRateLimitKey,
        AiGatewayRateLimitRenewalPeriod,
        AiGatewayUsageTrackingConfig,
        EndpointCoreConfigInput,
        ServedEntityInput,
    )

    w = client or WorkspaceClient()
    entity = ServedEntityInput(
        entity_name=model_name,
        entity_version=version,
        workload_size="Small",
        scale_to_zero_enabled=True,  # no always-on compute
        environment_vars={"ENABLE_MLFLOW_TRACING": "true", "MLFLOW_EXPERIMENT_ID": trace_experiment_id}
        if trace_experiment_id
        else None,
    )
    unknown = features - AI_GATEWAY_FEATURES
    if unknown:
        raise ValueError(f"unknown AI Gateway features: {sorted(unknown)}")
    gateway = AiGatewayConfig(
        inference_table_config=AiGatewayInferenceTableConfig(
            catalog_name=catalog, schema_name=schema, table_name_prefix=INFERENCE_TABLE_PREFIX, enabled=True
        )
        if "inference_tables" in features
        else None,
        usage_tracking_config=AiGatewayUsageTrackingConfig(enabled=True) if "usage_tracking" in features else None,
        rate_limits=[
            AiGatewayRateLimit(
                calls=60, key=AiGatewayRateLimitKey.USER, renewal_period=AiGatewayRateLimitRenewalPeriod.MINUTE
            )
        ]
        if "rate_limits" in features
        else None,
    )
    try:
        w.serving_endpoints.get(endpoint)
    except NotFound:
        w.serving_endpoints.create_and_wait(
            endpoint,
            config=EndpointCoreConfigInput(name=endpoint, served_entities=[entity]),
            ai_gateway=gateway if features else None,
        )
        return
    w.serving_endpoints.update_config_and_wait(endpoint, served_entities=[entity])
    if features:
        w.serving_endpoints.put_ai_gateway(
            endpoint,
            inference_table_config=gateway.inference_table_config,
            usage_tracking_config=gateway.usage_tracking_config,
            rate_limits=gateway.rate_limits,
        )
