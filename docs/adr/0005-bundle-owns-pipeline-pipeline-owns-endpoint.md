# ADR 0005: The bundle owns the pipeline; the pipeline owns what is served

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

A serving endpoint has to name a model version. If the bundle declared the endpoint,
the version would be a hand-edited value in YAML. That breaks the promotion story,
where an evaluated challenger becomes the champion and the champion is what users get.

## Decision

- The bundle declares the stable things: the schema, the registered model, the
  experiment, and four jobs (build index, evaluate and register, promote, monitor).
- `promote` moves the `champion` alias to the gated challenger, then creates or updates
  the endpoint to serve that version. It applies the endpoint settings:
  - AI Gateway inference tables at `<catalog>.<schema>.support_agent_payload`
  - usage tracking
  - a per-user rate limit of 60 calls a minute
  - scale to zero, so nothing runs while idle
- `monitor` reads the last 24 hours of the inference table and computes signals that
  need no labels: error rate, p95 latency, refusal rate, uncited answers, leaked card
  numbers. It appends them to `support_agent_quality` and fails the job on a breach,
  which notifies through the job's alerts.

## Consequences

- Rolling back is `promote` after moving the challenger alias back to an older,
  gated version. The registry keeps every version with its evaluation tags.
- The endpoint's served version can drift if someone edits it by hand. The next
  `promote` puts the champion back.
- Development mode prefixes deployed resources per developer. Run
  `databricks bundle summary -t dev` to see the resolved names. To keep two developers
  from sharing tables, give each one a `schema` override.
