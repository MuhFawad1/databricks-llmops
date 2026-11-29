"""Models-from-code entry point: MLflow runs this file to build the agent it serves."""

import mlflow
from mlflow.models import ModelConfig

from databricks_llmops.agent import SupportAgent
from databricks_llmops.config import AgentConfig

mlflow.models.set_model(SupportAgent(AgentConfig(**ModelConfig(development_config={}).to_dict())))
