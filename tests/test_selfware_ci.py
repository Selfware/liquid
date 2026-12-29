"""Offline checks of `.selfware/ci.yaml` and of the uv environment its steps install."""

import re
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parent.parent
CONFIG = yaml.safe_load((ROOT / ".selfware/ci.yaml").read_text(encoding="utf-8"))
STEPS = CONFIG["steps"]
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))


def test_rules_and_step_classes():
    assert CONFIG["schema"] == "selfware.ci/v1"
    assert CONFIG["rules"] == [{"paths": ["docs/**", "*.md"], "steps": ["docs"]}]
    assert CONFIG["fallback"] == ["lint", "test"]
    assert {name: (step["class"], step["setup"]) for name, step in STEPS.items()} == {
        "docs": ("light", "uv"),
        "lint": ("light", "uv"),
        "test": ("standard", "uv"),
    }


def test_actions_workflow_is_a_manual_fallback():
    # YAML 1.1 reads the bare key `on` as the boolean True.
    assert WORKFLOW[True] == {"workflow_dispatch": None}


def test_commands_repeat_the_actions_workflow():
    actions = [step["run"] for step in WORKFLOW["jobs"]["test"]["steps"] if step.get("run", "").startswith(".venv/")]
    assert STEPS["lint"]["run"] + STEPS["test"]["run"] == actions


def test_lock_has_every_dev_requirement():
    """`uv sync --frozen` does not compare uv.lock with pyproject.toml, so a missing package would go unnoticed."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    (root,) = [package for package in lock["package"] if package["name"] == "liquid-api"]
    assert project["dependency-groups"]["dev"] == ["liquid-api[dev]"]
    for wanted, locked in (
        (project["project"]["dependencies"], root["dependencies"]),
        (project["project"]["optional-dependencies"]["dev"], root["optional-dependencies"]["dev"]),
    ):
        assert {re.match(r"[\w.-]+", line)[0].lower() for line in wanted} == {item["name"] for item in locked}


@pytest.mark.parametrize(
    ("text", "code"),
    [("# Title\n=======\n", 0), ("<<<<<<< HEAD\n", 1), (">>>>>>> branch\n", 1)],
)
def test_docs_step_finds_conflict_markers(tmp_path, text, code):
    (tmp_path / "page.md").write_text(text, encoding="utf-8")
    command = STEPS["docs"]["run"][0]
    assert subprocess.run(["sh", "-euc", command], cwd=tmp_path, capture_output=True).returncode == code
