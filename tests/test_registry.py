from __future__ import annotations

import mlflow
import pytest
from mlflow import MlflowClient

from databricks_llmops.config import AgentConfig
from databricks_llmops.registry import alias_version, champion_metrics, log_agent, promote, register


def test_logged_model_is_self_contained_and_serves() -> None:
    with mlflow.start_run():
        info = log_agent(AgentConfig())
    served = mlflow.pyfunc.load_model(info.model_uri)
    response = served.predict({"input": [{"role": "user", "content": "What is the foreign transaction fee?"}]})
    assert "international-fees#foreign-transaction-fee" in response["custom_outputs"]["sources"]
    assert len(served.model_config["corpus"]) == 15  # the corpus is pinned in the version


def test_register_then_promote_moves_aliases() -> None:
    with mlflow.start_run():
        info = log_agent(AgentConfig())
    version = register(info.model_uri, "support_agent", {"correct_refusal": 1.0})
    assert alias_version("support_agent", "challenger") == version
    assert alias_version("support_agent", "champion") is None
    assert promote("support_agent") == version
    assert champion_metrics("support_agent") == {"correct_refusal": 1.0}


def test_an_ungated_version_cannot_be_promoted() -> None:
    with mlflow.start_run():
        info = log_agent(AgentConfig())
    version = mlflow.register_model(info.model_uri, "support_agent").version
    MlflowClient().set_registered_model_alias("support_agent", "challenger", version)
    with pytest.raises(RuntimeError, match="did not pass"):
        promote("support_agent")


def test_tag_keys_meet_unity_catalog_rules() -> None:
    # Found on a live run: Unity Catalog rejects tag keys containing . = > < % & ? or \
    import re

    with mlflow.start_run():
        info = log_agent(AgentConfig())
    version = register(info.model_uri, "support_agent", {"correct_refusal": 1.0, "retrieval_groundedness/mean": 0.9})
    keys = MlflowClient().get_model_version("support_agent", version).tags
    assert keys and all(re.fullmatch(r"[A-Za-z0-9_-]+", k) for k in keys)
