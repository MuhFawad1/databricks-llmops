# ADR 0002: Gate the logged model, with code scorers everywhere and judges on Databricks

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

Prompt, retrieval and model changes break agents in ways unit tests do not catch: a
refusal that stops refusing, an answer without a citation, a tool that is no longer
called. An evaluation that runs on the developer's in-memory object can also pass
while the logged artifact differs: a missing file, another corpus, other settings.

## Decision

- `llmops-evaluate` logs the candidate with models-from-code, loads it back from the
  artifact, and evaluates that copy with `mlflow.genai.evaluate` on the golden set.
  What passes is exactly what gets registered.
- Six deterministic code scorers run in CI and on Databricks alike:

  | Scorer | Applies to | Threshold |
  |---|---|---|
  | `correct_refusal` | every row | 1.00 |
  | `cites_expected_source` (any acceptable section) | answerable rows | 0.90 |
  | `contains_expected_facts` | rows with facts | 0.80 |
  | `uses_tool_when_needed` (a TOOL span in the trace) | transaction rows | 1.00 |
  | `answers_are_cited` | non-refused answers | 1.00 |
  | `no_card_numbers` (Luhn-checked) | every row | 1.00 |

  A scorer returns `None` where it does not apply, which keeps those rows out of its
  mean.
- On Databricks, `--judges` adds the built-in LLM judges `RetrievalGroundedness`,
  `RelevanceToQuery` and `Safety`, plus a `Guidelines` judge for sensitive requests.
  These measure the real model, which code cannot.
- A candidate also fails if any metric drops more than 0.02 below the champion's
  metrics, which are stored as tags on the champion version.
- Only a version tagged `gate=passed` can become `challenger`, and `promote` refuses
  anything else.

## Consequences

- A failed gate stops the job (exit 1) before registration, so the registry only ever
  holds versions that passed.
- The tests include adversarial cases: an impossible golden set must fail and leave no
  challenger behind, and an agent that refuses everything must fail
  `correct_refusal` instead of passing as "safe".
