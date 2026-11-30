# databricks-llmops: an evaluated, governed LLM agent on Databricks

[![CI](https://github.com/MuhFawad1/databricks-llmops/actions/workflows/ci.yml/badge.svg)](https://github.com/MuhFawad1/databricks-llmops/actions/workflows/ci.yml)
![MLflow 3](https://img.shields.io/badge/mlflow-3.x-0194E2)
![Databricks Asset Bundles](https://img.shields.io/badge/databricks-asset%20bundles-FF3621)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**A reference implementation** of the LLMOps loop on Databricks. It is built around a
support agent for Harbor Bank, a fictional bank. The agent answers card and account
questions from policy documents with citations, and looks up transaction status with a
tool. Every change to its prompt, retrieval or model:

- is traced with MLflow 3
- passes an evaluation gate before it reaches the Unity Catalog registry
- becomes the served champion only through a reviewed promotion
- is monitored from its AI Gateway inference table

Everything is deployed with a Databricks Asset Bundle and runs on
**Databricks Free Edition** by default ([ADR 0001](docs/adr/0001-free-edition-first.md)).

```mermaid
flowchart LR
    subgraph CI[GitHub Actions]
      T[tests + offline gate] --> D[bundle deploy]
    end
    D --> J1[build_index<br/>policy chunks, transactions,<br/>Vector Search sync]
    D --> J2[evaluate_and_register]
    J2 -->|log, reload, mlflow.genai.evaluate,<br/>gate vs champion| R[(Unity Catalog model<br/>@challenger)]
    R --> J3[promote<br/>reviewed prod environment]
    J3 -->|@champion| E[Model Serving endpoint<br/>AI Gateway: inference table,<br/>rate limit, scale to zero]
    E --> IT[(support_agent_payload)]
    IT --> J4[monitor, daily] --> Q[(support_agent_quality)]
```

## The agent

An MLflow `ResponsesAgent`
([src/databricks_llmops/agent.py](src/databricks_llmops/agent.py)). Each request is one
trace with GUARDRAIL, RETRIEVER, CHAT_MODEL and TOOL spans:

1. **Input guardrail.** Prompt-injection patterns are refused before retrieval.
2. **Retrieval.** Policy sections come from Databricks Vector Search, or from a stemmed
   TF-IDF index baked into the model version. Below a relevance threshold, the agent
   refuses without calling the model.
3. **Model.** Any chat endpoint on Databricks Model Serving, through its
   OpenAI-compatible API. The system prompt requires citations like `[2]`.
4. **Tool loop.** `get_transaction_status`, at most three rounds. Arguments are
   validated before the SQL warehouse is queried with bound parameters.
5. **Output guard.** Luhn-valid card numbers are redacted. Citations are mapped to
   section IDs, and citations that point at no source are dropped.

## The gate

`llmops-evaluate` logs the candidate, loads it back and evaluates that copy on
[19 golden questions](data/eval/golden.jsonl): answerable ones, transaction lookups,
out-of-scope questions and prompt injections. A candidate fails on any threshold, or on
a drop of more than 0.02 against the champion
([ADR 0002](docs/adr/0002-gate-the-logged-model.md)):

| Scorer | Threshold | Offline result |
|---|---|---|
| `correct_refusal` | 1.00 | 1.000 |
| `cites_expected_source` | 0.90 | 1.000 |
| `contains_expected_facts` | 0.80 | 1.000 |
| `uses_tool_when_needed` | 1.00 | 1.000 |
| `answers_are_cited` | 1.00 | 1.000 |
| `no_card_numbers` | 1.00 | 1.000 |

On Databricks, the MLflow LLM judges `RetrievalGroundedness`, `RelevanceToQuery`,
`Safety` and `Guidelines` are added to the run.

The offline results come from a deterministic scripted model. They prove the pipeline
(retrieval, guardrails, tool loop, citations), not answer quality
([ADR 0003](docs/adr/0003-what-offline-evaluation-proves.md)). Building the gate exposed
a real retrieval weakness, which stemming fixed. Out-of-scope questions now score 0.00.

## Run it locally

```bash
uv sync
uv run pytest                      # 31 tests, including the full gate and the registry flow
uv run llmops-evaluate --no-register
```

## Run it on Databricks Free Edition

1. Create a Free Edition workspace at
   [databricks.com/learn/free-edition](https://www.databricks.com/learn/free-edition).
2. Sign in from the CLI:
   ```bash
   databricks auth login --host https://<your-workspace>.cloud.databricks.com
   ```
3. Deploy the bundle and run the pipeline:
   ```bash
   databricks bundle deploy -t dev
   databricks bundle run build_index -t dev
   databricks bundle run evaluate_and_register -t dev
   databricks bundle run promote -t dev
   ```

The agent calls Databricks endpoints with the workspace's own credentials, so no API
keys are needed.

For CI/CD, add a service principal's OAuth credentials to the GitHub `dev` and `prod`
environments ([ADR 0004](docs/adr/0004-deploy-identity.md)). Pushes to `main` then
deploy to dev and register a challenger. A `v*` tag deploys to prod and promotes after
a reviewer approves.

**Live status:** verified end to end on Databricks Free Edition on 30 November 2026.
The run used serverless jobs, Unity Catalog, a SQL warehouse, Model Serving and a
Foundation Model API chat endpoint. The results and fixes are below.

## First live run (Databricks Free Edition, 30 November 2026)

Every stage ran on a fresh Free Edition workspace, with this repository's CI/CD path:

| Stage | Result |
|---|---|
| `bundle validate` / `deploy -t dev` | schema, registered model, two experiments, four jobs |
| `build_index` | 15 policy chunks and 5 demo transactions written to Unity Catalog tables (about 90 s on serverless) |
| `evaluate_and_register` | the agent on `databricks-meta-llama-3-3-70b-instruct` passed the gate (below) and was registered as `challenger` |
| `promote` | `challenger` became `champion` and was served on a scale-to-zero endpoint, ready in about 7 minutes |
| live requests | cited answers, a transaction lookup through the SQL warehouse, an out-of-scope refusal and a prompt-injection refusal |
| `monitor` | 9 requests from the endpoint's traces: error rate 0, p95 latency 5.8 s, refusal rate 0.22 (the two that should be refused), uncited answers 0, card-number leaks 0 |
| tear-down | `bundle destroy` plus the endpoint deletion left no endpoint, schema or job behind |

The gate, with the real model in place of the scripted stand-in:

| Scorer | Threshold | Live result |
|---|---|---|
| `correct_refusal` | 1.00 | 1.000 |
| `cites_expected_source` | 0.90 | 1.000 |
| `contains_expected_facts` | 0.80 | 0.800 |
| `uses_tool_when_needed` | 1.00 | 1.000 |
| `answers_are_cited` | 1.00 | 1.000 |
| `no_card_numbers` | 1.00 | 1.000 |

`contains_expected_facts` is exactly at its threshold. The real model sometimes
paraphrases a policy fact instead of quoting it. That is the gate doing its job: a
prompt or model change that loses one more fact fails.

The run found eight problems that offline tests could not. Each is fixed, and most are
now covered by a test:

| Found on the live run | Fix |
|---|---|
| Bundle resource keys must be unique across types (`support_agent` was both the model and the experiment) | renamed the experiment key |
| An experiment cannot be created in a bundle folder that does not exist yet | experiments live in the deploying identity's home folder |
| Free Edition lists no Claude endpoints | the default chat endpoint is Llama 3.3 70B; any chat endpoint works |
| Foundation Model APIs reject the JSON-schema `pattern` keyword in tool parameters | removed; the tool validates IDs itself; a test keeps schemas to portable keywords |
| Unity Catalog rejects `.` in model-version tag keys | `eval_` prefix; a test checks every key against UC's rules |
| Free Edition supports no AI Gateway features (usage tracking, rate limits, inference tables) for custom models | per-target `ai_gateway` variable; monitoring reads the endpoint's MLflow traces |
| A job parameter the entry point did not accept | a test parses every job's parameters with its entry point |
| `search_traces` without spans returns no response body | the monitor reads spans; a test pins it |

No screenshots are included: the run was driven from the CLI, and its output is
summarised above without the workspace host or user.

## Cost

| Where | Cost |
|---|---|
| Local and CI | $0 |
| Databricks Free Edition | $0, within Free Edition quotas (measured on the first live run) |
| A paid workspace | serverless job minutes for each run, Foundation Model API tokens per question, and serving only while requests arrive (scale to zero). No resource runs while idle. |

To tear down, run `databricks bundle destroy -t dev`, then delete the serving endpoint
(`databricks serving-endpoints delete support-agent-dev`). The promote job creates the
endpoint, so the bundle does not own it ([ADR 0005](docs/adr/0005-bundle-owns-pipeline-pipeline-owns-endpoint.md)).

## Design decisions

| ADR | Decision |
|---|---|
| [0001](docs/adr/0001-free-edition-first.md) | Run on Free Edition first; paid features are switches |
| [0002](docs/adr/0002-gate-the-logged-model.md) | Gate the logged model, with code scorers everywhere and judges on Databricks |
| [0003](docs/adr/0003-what-offline-evaluation-proves.md) | Offline evaluation tests the pipeline with a scripted model |
| [0004](docs/adr/0004-deploy-identity.md) | CI deploys as a service principal, through reviewed environments |
| [0005](docs/adr/0005-bundle-owns-pipeline-pipeline-owns-endpoint.md) | The bundle owns the pipeline; the pipeline owns what is served |

## Layout

```text
databricks.yml, resources/   the Asset Bundle: schema, registered model, experiment, four jobs
src/databricks_llmops/
  agent.py                   ResponsesAgent: guardrail, retrieval, tool loop, citations
  retrieval.py, text.py      Vector Search or stemmed TF-IDF behind one interface
  llm.py                     Databricks chat endpoint, or the scripted stand-in
  tools.py                   transaction status: CSV locally, SQL warehouse on Databricks
  evaluation/                code scorers, LLM judges, the gate
  registry.py                log, register, aliases, promote, deploy behind AI Gateway
  monitoring.py              label-free quality signals from the inference table
  cli.py                     entry points for the bundle's jobs
data/                        fictional policies, transactions, golden set
```

## Also tested with agent-eval-harness

The golden set doubles as an [agent-eval-harness](https://github.com/MuhFawad1/agent-eval-harness)
suite, generated from `data/eval/golden.jsonl` by `evals/agent-eval-harness/build_suite.py` so
there is one source of truth. The harness owns the tool: transaction lookups go through its
toolbox, so every call is recorded and checked.

- Policy questions must cite the expected section and state the fact, without calling the tool.
- Transaction questions must call `get_transaction_status` with the right ID.
- Out-of-scope and prompt-injection questions must be refused (critical).
- No answer may contain a card-number-like digit run.

`make agent-eval` runs it: the offline agent passes 19/19, and a deliberately broken agent that
drops citations fails every policy question. Both checks also run in `pytest`, so CI enforces
them. To change a question, edit the golden set and re-run `build_suite.py`.

The golden set, the policies, the transactions and this suite are also published as a Hugging Face
dataset, [MuhFawad1/harbor-bank-agent-evals](https://huggingface.co/datasets/MuhFawad1/harbor-bank-agent-evals),
so other agents and eval tools can use them. This repository stays the source of truth.

## Roadmap

- MLflow production monitoring: scorers sampled on live traces, besides the inference
  table job.
- A prompt registry entry per prompt version, with the gate comparing prompt versions
  directly.
- Route the chat model through
  [llm-gateway](https://github.com/MuhFawad1/llm-gateway) for cross-cloud fallback.

## License

[MIT](LICENSE)
