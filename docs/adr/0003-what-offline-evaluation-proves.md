# ADR 0003: Offline evaluation tests the pipeline with a scripted model

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

CI has no model endpoint and no workspace. The agent still has a lot of behaviour that
does not depend on the model: the input guardrail, retrieval and its refusal threshold,
the bounded tool loop, argument validation, citation mapping and card-number redaction.

## Decision

- `ScriptedChatModel` follows the same contract the system prompt gives a real model.
  It answers only from the numbered sources it was given and cites them. It asks for
  the transaction tool when a transaction ID appears, and quotes the relevant sentences
  of the best-matching sources. It is deterministic.
- The offline gate therefore measures retrieval, guardrails and the tool loop. It does
  not measure the real model's wording or reasoning; that is what the LLM judges and
  the champion comparison on Databricks are for (ADR 0002).
- Unit tests drive the agent with recording models that misbehave on purpose. They
  emit a card number, cite a source that does not exist, or ask for tools forever.
  This proves that the guards hold whatever the model does.

## Consequences

- The gate found a real retrieval weakness while it was being built. Plain word TF-IDF
  missed "reject" against "rejecting" and "closing" against "closure"; its top hit was
  wrong for 3 of 12 answerable questions. With light stemming, the answering section is
  in the top two for every question, and out-of-scope questions score exactly 0.00.
  That gives the refusal threshold a clean margin.
- A scripted model can never be the quality bar for answers. The README says which
  results come from it.
