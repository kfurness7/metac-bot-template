"""The gate never blocks a run by mistake, and notices when a timer dies."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from bot import fetch_logs, gate
from tests.pretend_github import zipped

NOON_MONDAY = datetime(2027, 2, 1, 12, 5, tzinfo=timezone.utc)


@pytest.fixture
def on(monkeypatch, github):
    monkeypatch.setenv("ENTER_SEASON", "on")
    monkeypatch.setenv("GITHUB_RUN_ID", "100")
    return github


def now() -> datetime:
    return datetime.now(timezone.utc).replace(hour=10)


def test_nothing_runs_until_a_contest_is_switched_on(github, monkeypatch):
    assert gate.before_forecast(now(), True) == (False, [])
    assert gate.before_review(NOON_MONDAY, True) == (False, [])
    monkeypatch.setenv("ENTER_MINIBENCH", "2027-01-12")  # a Tuesday
    go, problems = gate.before_forecast(now(), True)
    assert not go and "isn't a Monday" in problems[0]


def test_it_leaves_a_busy_run_alone(on):
    on.add_run(100, status="in_progress", minutes=0)
    assert gate.before_forecast(now(), False) == (True, [])
    on.add_run(101, status="in_progress", minutes=0)  # newer than this one, so it steps back itself
    assert gate.before_forecast(now(), False)[0]
    on.add_run(99, status="in_progress", minutes=30)
    assert not gate.before_forecast(now(), False)[0]


def test_a_stuck_run_does_not_block_the_next_ones(on):
    on.add_run(99, status="in_progress", hours=7)
    assert gate.another_run_is_active(datetime.now(timezone.utc)) is False


def test_when_github_is_down_it_runs_anyway(on):
    on.down = True
    assert gate.before_forecast(now(), True) == (True, [])


def test_a_quiet_outside_timer_is_reported(on):
    moment = datetime.now(timezone.utc)
    on.add_run(98, event="workflow_dispatch", hours=1)
    assert gate.timer_problem(moment) is None
    on.runs.clear()
    on.add_run(97, event="workflow_dispatch", hours=8)
    on.add_run(98, event="schedule", hours=1)
    assert "cron-job.org" in gate.timer_problem(moment)
    assert gate.silence_problem(moment) is None
    on.runs.clear()
    on.add_run(90, event="schedule", hours=20)
    assert "stopped looking" in gate.silence_problem(moment)


def test_schedules_are_kept_awake_but_the_owner_has_the_last_word(on):
    on.workflows = [{"id": 1, "state": "active"}, {"id": 2, "state": "disabled_manually"},
                    {"id": 3, "state": "disabled_inactivity"}]  # fmt: skip
    gate.before_forecast(now().replace(hour=4), True)
    assert on.enabled == [1, 3]


def test_one_review_a_week_on_monday_or_soon_after(on):
    assert gate.review_is_due(NOON_MONDAY)
    assert not gate.review_is_due(NOON_MONDAY - timedelta(hours=1))
    assert gate.review_is_due(NOON_MONDAY + timedelta(days=1))
    assert not gate.review_is_due(NOON_MONDAY + timedelta(days=3))
    on.add_artifact("weekly-review", hours=4)
    monday = datetime.now(timezone.utc)
    monday += timedelta(days=(7 - monday.weekday()) % 7)
    on.artifacts[0]["created_at"] = (monday - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert not gate.review_is_due(monday.replace(hour=20))


def test_a_review_never_runs_when_in_doubt(on):
    on.down = True
    assert gate.before_review(NOON_MONDAY, True) == (False, [])


def test_logs_are_fetched_without_showing_our_token_to_anyone(on, tmp_path):
    on.add_artifact("forecast-log", zipped(log_enc=b"too old"), days=40)
    on.add_artifact("season-log", zipped(season_enc=b"everything before"), days=7)
    on.add_artifact("forecast-log", zipped(log_enc=b"new", summary_md=b"not a log"), days=1)
    on.add_artifact("forecast-log", zipped(log_enc=b"planted"), outsider=True, days=1)
    on.add_artifact("forecast-log", b"damaged", days=1)
    assert fetch_logs.fetch(tmp_path / "logs") == (2, 0)
    assert sorted(f.read_bytes() for f in (tmp_path / "logs").iterdir()) == [b"everything before", b"new"]
    assert not on.leaked


def test_a_failed_download_stops_the_review_rather_than_losing_logs(on, tmp_path, monkeypatch):
    on.add_artifact("forecast-log", zipped(log_enc=b"new"), days=1)

    def broken(path):
        raise OSError("connection lost")

    monkeypatch.setattr("bot.github.download", broken)
    monkeypatch.setattr("sys.argv", ["fetch_logs", str(tmp_path)])
    assert fetch_logs.main() == 1
