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
| Model | any chat endpoint listed under Serving (`llm_endpoint`) | provisioned throughput, or an external model behind AI Gateway |
| Serving | one endpoint, `scale_to_zero_enabled`, AI Gateway inference tables and rate limit | the same, with higher quotas and route optimisation |
| CI identity | service-principal OAuth secret (ADR 0004) | GitHub OIDC federation policy, no secret |
| Monitoring | daily serverless job over the inference table | the same, plus Lakehouse Monitoring on the table |

## Consequences

- `databricks bundle deploy` works on a new Free Edition workspace with no edits.
  Only the SQL warehouse lookup (`Serverless Starter Warehouse`) may need a different
  name.
- Nothing has run on a live workspace yet. Everything is tested offline (ADR 0003),
  and the bundle is validated against the CLI's schema. The README records what was
  verified live, and when.
- Free Edition quotas (serving concurrency, Vector Search, Foundation Model API rate
  limits) are low. The monitor job and the evaluation are sized for that: 19 golden
  questions, one run per change.
