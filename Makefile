.DEFAULT_GOAL := help
export MLFLOW_DISABLE_AGENT_HINT := 1

help: ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

test: ## ruff, mypy --strict, pytest
	uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest -q

gate: ## The evaluation gate on the golden set, offline
	MLFLOW_TRACKING_URI=sqlite:///$(CURDIR)/.gate.db uv run llmops-evaluate --no-register

agent-eval: ## The golden set through agent-eval-harness: the offline agent must pass, one without citations must fail
	uv run agent-eval run evals/agent-eval-harness/golden-suite.yaml --agent evals/agent-eval-harness/agents/offline.yaml
	! uv run agent-eval run evals/agent-eval-harness/golden-suite.yaml --agent evals/agent-eval-harness/agents/no-citations.yaml > /dev/null

bundle-schema: ## Validate the bundle against the Databricks CLI's schema (no workspace needed)
	databricks bundle schema > .bundle-schema.json && uvx check-jsonschema --schemafile .bundle-schema.json databricks.yml resources/*.yml

deploy-dev: ## Deploy to dev and run the pipeline (needs `databricks auth login`)
	databricks bundle deploy -t dev
	databricks bundle run build_index -t dev
	databricks bundle run evaluate_and_register -t dev

.PHONY: help test gate bundle-schema deploy-dev agent-eval
