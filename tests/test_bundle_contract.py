"""The bundle's job parameters must parse with the entry points they call.

Found on the first live run: a parameter added to a job but not to its entry point only
failed on Databricks, minutes into the job. This test fails in CI instead.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from databricks_llmops import cli

JOBS = yaml.safe_load(Path("resources/jobs.yml").read_text())["resources"]["jobs"]
# Variables resolve to their defaults (the dev target); other references to placeholders.
DEFAULTS = {
    name: str(spec.get("default", "lookup-result"))
    for name, spec in yaml.safe_load(Path("databricks.yml").read_text())["variables"].items()
}
PARSERS = {
    "llmops-evaluate": cli.evaluate_parser,
    "llmops-promote": cli.promote_parser,
    "llmops-build-index": cli.build_index_parser,
    "llmops-monitor": cli.monitor_parser,
}
TASKS = [
    (job, task["python_wheel_task"]["entry_point"], task["python_wheel_task"]["parameters"])
    for job, spec in JOBS.items()
    for task in spec["tasks"]
]


@pytest.mark.parametrize(("job", "entry_point", "parameters"), TASKS, ids=[t[0] for t in TASKS])
def test_job_parameters_parse(job: str, entry_point: str, parameters: list[str]) -> None:
    def resolve(match: re.Match[str]) -> str:
        ref = match.group(1)
        return DEFAULTS[ref.removeprefix("var.")] if ref.startswith("var.") else "placeholder"

    args = [re.sub(r"\$\{([^}]+)\}", resolve, str(p)) for p in parameters]
    PARSERS[entry_point]().parse_args(args)  # SystemExit(2) on any unknown or missing argument


def test_every_job_is_covered() -> None:
    assert {entry for _, entry, _ in TASKS} == set(PARSERS)
