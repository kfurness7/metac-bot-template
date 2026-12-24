"""Alerts reach the owner once each, and still work when everything else is broken."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from bot import alerts
from tests.pretend_github import ago

MISSED = "Missed: https://www.metaculus.com/questions/1/ closed without a forecast."
NO_CREDIT = "The OpenRouter credit has run out."


def test_first_problem_opens_an_issue_that_names_the_owner(github):
    assert alerts.raise_alert([MISSED], "https://run") == "opened"
    assert github.issues[0]["body"].startswith("@sam") and MISSED in github.issues[0]["body"]


def test_the_same_problem_is_only_reported_once(github):
    alerts.raise_alert([MISSED], "u")
    assert alerts.raise_alert([MISSED], "u") == "already reported"
    assert alerts.raise_alert([MISSED, NO_CREDIT], "u") == "added"
    assert alerts.raise_alert([NO_CREDIT], "u") == "already reported"
    assert len(github.issues) == 1 and len(github.comments[1]) == 1
    assert MISSED not in github.comments[1][0]["body"]


def test_after_closing_an_alert_only_what_still_matters_comes_back(github):
    alerts.raise_alert([MISSED, NO_CREDIT], "u")
    github.issues[0] |= {"state": "closed", "closed_at": ago(hours=2)}
    assert alerts.raise_alert([MISSED], "u") == "already reported"
    assert alerts.raise_alert([MISSED, NO_CREDIT], "u") == "opened"
    assert MISSED not in github.issues[0]["body"] and NO_CREDIT in github.issues[0]["body"]


def test_strangers_cannot_hide_an_alert(github):
    fake = {"title": alerts.TITLE, "body": MISSED, "number": 1, "state": "open", "closed_at": None}
    github.issues.append(fake | {"user": {"login": "stranger"}})
    assert alerts.raise_alert([MISSED], "u") == "opened"
    github.comments[2] = [{"body": NO_CREDIT, "user": {"login": "stranger"}}]
    assert alerts.raise_alert([NO_CREDIT], "u") == "added"


def test_text_from_outside_cannot_ping_or_format():
    text = alerts.clean("@everyone [click](http://x)\n## Hi <img src=x> `code`" + "x" * 900)
    assert "@" not in text and "\n" not in text and "[" not in text and "<" not in text
    assert len(text) <= 400


def test_a_job_that_died_silently_is_noticed(tmp_path):
    [text] = alerts.collect(tmp_path, {"forecast": "failure", "first check": "success"})
    assert "forecast job failed" in text
    [text] = alerts.collect(tmp_path, {"forecast": "cancelled"})
    assert "stopped before it finished" in text
    assert alerts.collect(tmp_path, {"forecast": "success", "x": "skipped"}) == []
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "problems.json").write_text('["One", "One", "Two"]')
    assert alerts.collect(tmp_path, {"forecast": "failure"}, ["Zero"]) == ["Zero", "One", "Two"]


def test_with_issues_off_the_run_goes_red_instead(github, tmp_path, monkeypatch, capsys):
    github.issues_off = True
    monkeypatch.setenv("EXTRA_PROBLEMS", f'["{NO_CREDIT}"]')
    monkeypatch.setattr(sys, "argv", ["alerts", "problems", str(tmp_path)])
    assert alerts.main() == 1
    assert NO_CREDIT in capsys.readouterr().out


def test_the_weekly_page_becomes_an_issue(github, tmp_path, monkeypatch):
    page = tmp_path / "summary.md"
    page.write_text("# Weekly review, 1 February 2027\n\nAll fine.\n")
    monkeypatch.setattr(sys, "argv", ["alerts", "page", str(page)])
    assert alerts.main() == 0
    assert github.issues[0]["title"] == "Weekly review, 1 February 2027"
    assert github.issues[0]["body"] == "@sam\n\nAll fine."


@pytest.mark.parametrize("module", ["alerts", "gate", "fetch_logs"])
def test_it_runs_on_plain_python_without_the_bot_installed(module):
    """These run in jobs that install nothing, so they can't need anything."""
    root = Path(alerts.__file__).parent.parent
    code = f"import sys; sys.path.insert(0, {str(root)!r}); import bot.{module}"
    done = subprocess.run([sys.executable, "-I", "-S", "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
