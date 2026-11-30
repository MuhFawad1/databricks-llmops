# ADR 0001: Run on Databricks Free Edition first; paid features are switches

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

This is a public reference implementation. Anyone should be able to deploy it without
a contract or a cloud bill, and the author's own live demos have a small budget.
Databricks Free Edition costs nothing. It is serverless-only, with fixed quotas and a
single workspace whose catalog is named `workspace`. It lacks the account-level
features of a paid account.

## Decision

The defaults need nothing beyond that. Each feature a paid workspace adds is a bundle
variable or a flag, not a separate code path:

| Concern | Default (Free Edition) | Paid workspace |
|---|---|---|
| Compute | serverless jobs (environment version 4) | the same |
| Retrieval | `retriever: local`: stemmed TF-IDF, baked into each model version | `retriever: vector_search` with a Delta Sync index and managed embeddings |
| Model | any chat endpoint listed under Serving (`llm_endpoint`; Free Edition lists no Claude endpoints, so the default is Llama 3.3 70B) | provisioned throughput, or an external model behind AI Gateway |
| Serving | one endpoint, `scale_to_zero_enabled`, no AI Gateway features (`ai_gateway: none`) | `ai_gateway: inference_tables,usage_tracking,rate_limits` |
| CI identity | service-principal OAuth secret (ADR 0004) | GitHub OIDC federation policy, no secret |
| Monitoring | daily serverless job over the endpoint's MLflow traces | the same, or over the inference table, plus Lakehouse Monitoring on it |

## Consequences

- `databricks bundle deploy` works on a new Free Edition workspace with no edits.
  Only the SQL warehouse lookup (`Serverless Starter Warehouse`) may need a different
  name.
- Verified on a live Free Edition workspace on 30 November 2026. Free Edition rejects
  every AI Gateway feature (usage tracking, rate limits, inference tables) for custom
  model endpoints, and offers no Claude endpoints. Both are now settings, and the
  README records everything else the run found.
- Free Edition quotas (serving concurrency, Vector Search, Foundation Model API rate
  limits) are low. The monitor job and the evaluation are sized for that: 19 golden
  questions, one run per change.
