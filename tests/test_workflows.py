"""Rules the GitHub workflow files have to follow, so a later edit can't break them."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

FOLDER = Path(__file__).parent.parent / ".github" / "workflows"
FILES = {path.name: path.read_text() for path in FOLDER.glob("*.y*ml")}
WORKFLOWS = {name: yaml.safe_load(text) for name, text in FILES.items()}
CONTEST, TEST_POST = "run_bot_on_tournament.yaml", "test_post.yaml"


def steps(workflow: dict) -> list[dict]:
    return [step for job in workflow["jobs"].values() for step in job["steps"]]


def triggers(name: str) -> dict:
    return WORKFLOWS[name][True]  # YAML reads the word "on" as True


def test_the_expected_workflows_and_no_others():
    assert set(WORKFLOWS) == {
        "check_setup.yaml", "practice_run.yaml", TEST_POST, CONTEST, "review_bot.yaml", "tests.yaml",
    }  # fmt: skip
    assert "cup" not in " ".join(FILES).lower()


def test_only_two_workflows_can_post():
    assert {name for name, text in FILES.items() if "ALLOW_POSTING" in text} == {CONTEST, TEST_POST}


def test_only_the_contest_and_the_review_run_on_a_timer():
    assert {name for name in FILES if "schedule" in triggers(name)} == {CONTEST, "review_bot.yaml"}


def test_the_practice_run_never_gets_the_metaculus_token():
    assert "METACULUS_TOKEN" not in FILES["practice_run.yaml"]


@pytest.mark.parametrize("name", ["practice_run.yaml", TEST_POST])
def test_spending_by_hand_needs_a_typed_yes(name):
    workflow = WORKFLOWS[name]
    assert set(triggers(name)) == {"workflow_dispatch"}
    assert triggers(name)["workflow_dispatch"]["inputs"]["confirm"]["required"]
    first = steps(workflow)[0]
    assert '"$CONFIRM" != "YES"' in first["run"] and "exit 1" in first["run"]
    assert not any("secrets." in str(step) for step in steps(workflow)[:-2])


@pytest.mark.parametrize("name", sorted(FILES))
def test_keys_only_go_to_the_one_step_that_needs_them(name):
    workflow = WORKFLOWS[name]
    assert workflow["permissions"] == {} and "env" not in workflow
    for job in workflow["jobs"].values():
        assert "env" not in job and "timeout-minutes" in job and "permissions" in job
        assert job["permissions"].get("contents") == "read"
        for step in job["steps"]:
            if "secrets." in str(step):
                assert "python main.py" in step["run"], step
            if str(step.get("uses", "")).startswith("actions/checkout"):
                assert step["with"]["persist-credentials"] is False


@pytest.mark.parametrize("name", sorted(FILES))
def test_no_outside_text_ends_up_in_a_command(name):
    assert "pull_request_target" not in FILES[name]
    for step in steps(WORKFLOWS[name]):
        assert "${{" not in str(step.get("run", "")), step


def test_tests_get_no_keys():
    assert "secrets." not in FILES["tests.yaml"] and "vars." not in FILES["tests.yaml"]


def test_only_githubs_own_actions_are_used():
    """These are the versions made for Node 24. GitHub removed Node 20 in September 2026."""
    text = "\n".join(FILES.values()) + (FOLDER.parent / "actions" / "install" / "action.yaml").read_text()
    used = {re.sub(r"\s.*", "", u) for u in re.findall(r"uses: (.+)", text)}
    assert used == {
        "actions/checkout@v6", "actions/setup-python@v6", "actions/upload-artifact@v6",
        "actions/download-artifact@v7", "./.github/actions/install",
    }  # fmt: skip


def test_the_machine_can_not_change_during_the_season():
    """GitHub moves "ubuntu-latest" to a new system whenever it likes."""
    machines = {job["runs-on"] for flow in WORKFLOWS.values() for job in flow["jobs"].values()}
    assert machines == {"ubuntu-24.04"}


def test_the_starter_bot_can_not_be_started():
    assert "main_with_no_framework" not in "\n".join(FILES.values())
