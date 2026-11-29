# ADR 0004: CI deploys as a service principal, through reviewed environments

- **Status:** Accepted
- **Date:** 2026-11-29

## Context

Personal access tokens in CI belong to a person, outlive their job, and carry all of
that person's rights. GitHub OIDC federation removes the secret altogether, but
Databricks configures federation policies at the account level, which Free Edition
does not expose (ADR 0001).

## Decision

- CI authenticates as a workspace service principal with OAuth machine-to-machine
  credentials: `DATABRICKS_CLIENT_ID` as a variable and `DATABRICKS_CLIENT_SECRET` as
  a secret on the GitHub `dev` and `prod` environments. Never a personal token.
- `prod` is a GitHub environment with required reviewers. A tag starts the prod job,
  and a person approves it before anything deploys or a champion changes.
- On a paid workspace, replace the secret with a GitHub OIDC federation policy on the
  same service principal (`DATABRICKS_AUTH_TYPE=github-oidc`). Nothing else changes.
- The deploy workflow is skipped while `DATABRICKS_HOST` is not set, so forks and a
  fresh clone never fail on missing credentials.

## Consequences

- One secret per environment remains on Free Edition. It is scoped to a service
  principal that can only reach this workspace, and it can be rotated without touching
  a person's account.
- Serving endpoints call the chat model, Vector Search and the SQL warehouse with
  automatic credentials. The logged model declares those resources, so no token ships
  inside a model.
