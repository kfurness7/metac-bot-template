"""
Decides, in a few seconds, whether a run is needed at all. It has none of the bot's keys.

    python3 -m bot.gate forecast   before a forecasting run
    python3 -m bot.gate review     before a weekly review, several times a day

It also watches for the things that could quietly stop the bot: the outside timer dying,
the forecasting workflow being switched off, and GitHub pausing all schedules after 60
days without changes to the repo.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone

from bot import github, settings

FORECASTING = "run_bot_on_tournament.yaml"
LONGEST_RUN = timedelta(hours=5)
TIMER_SILENT = timedelta(hours=3)
BOT_SILENT = timedelta(hours=12)
REVIEW_EVERY = timedelta(days=5)  # a few days' slack, because GitHub's timer runs late
KEEP_AWAKE_HOURS = (4, 16)


def _when(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def _runs(query: str) -> list[dict]:
    return github.call("GET", f"/actions/workflows/{FORECASTING}/runs?{query}")["workflow_runs"]


def another_run_is_active(now: datetime) -> bool:
    """An older run is still going. It keeps looking for new questions, so leave it to it."""
    mine = int(os.environ["GITHUB_RUN_ID"])
    return any(
        run["id"] < mine and now - _when(run["created_at"]) < LONGEST_RUN
        for run in _runs("status=in_progress&per_page=50")
    )


def timer_problem(now: datetime) -> str | None:
    """GitHub's own timer started this run. Has the outside one been doing its job?"""
    runs = _runs("event=workflow_dispatch&per_page=1")
    if runs and now - _when(runs[0]["created_at"]) < TIMER_SILENT:
        return None
    return (
        "The outside timer (cron-job.org) has gone quiet. GitHub's own timer is filling in, but it "
        "skips most of its runs. Sign in to cron-job.org and check that the job is on and what its "
        "last runs say. Error 401 means the GitHub token has run out and needs replacing."
    )


def silence_problem(now: datetime) -> str | None:
    """Checked from the other workflow, because a stopped workflow can't report itself."""
    runs = _runs("per_page=1")
    if runs and now - _when(runs[0]["created_at"]) < BOT_SILENT:
        return None
    return (
        "The bot has stopped looking for questions, although a contest is switched on. On GitHub, "
        "open the Actions tab, click '4. Forecast in contests' and press Enable workflow if that "
        "button is there. Then check the job on cron-job.org."
    )


def keep_awake() -> None:
    """Enabling a workflow again restarts GitHub's 60 days. Ones the owner turned off stay off."""
    for workflow in github.call("GET", "/actions/workflows?per_page=100")["workflows"]:
        if workflow["state"] in {"active", "disabled_inactivity"}:
            github.call("PUT", f"/actions/workflows/{workflow['id']}/enable")


def review_is_due(now: datetime) -> bool:
    """Mondays from noon UTC, or up to Wednesday if GitHub's timer skipped that."""
    if now.weekday() > 2 or (now.weekday() == 0 and now.hour < 12):
        return False
    return not any(
        now - _when(item["created_at"]) < REVIEW_EVERY for item in github.artifacts("weekly-review")
    )


def before_forecast(now: datetime, scheduled: bool) -> tuple[bool, list[str]]:
    switches = settings.read_switches()
    go, problems = switches.anything_on, list(switches.problems)
    try:
        if now.hour in KEEP_AWAKE_HOURS:
            keep_awake()
    except github.TROUBLE as error:
        print(f"Couldn't keep the schedules awake ({type(error).__name__})")
    if not go:
        print("No contest is switched on")
        return go, problems
    try:
        if another_run_is_active(now):
            print("Another run is already looking after things")
            go = False
    except github.TROUBLE as error:  # when in doubt, run
        print(f"Couldn't check for other runs ({type(error).__name__})")
    try:
        if scheduled and (problem := timer_problem(now)):
            problems.append(problem)
    except github.TROUBLE as error:
        print(f"Couldn't check the timer ({type(error).__name__})")
    return go, problems


def before_review(now: datetime, scheduled: bool) -> tuple[bool, list[str]]:
    if not scheduled:
        print("Started by hand")
        return True, []
    if not settings.read_switches().anything_on:
        print("No contest is switched on")
        return False, []
    problems = []
    try:
        if problem := silence_problem(now):
            problems.append(problem)
    except github.TROUBLE as error:
        print(f"Couldn't check on the forecasting runs ({type(error).__name__})")
    try:
        return review_is_due(now), problems
    except github.TROUBLE as error:  # it costs a few cents, so not when in doubt
        print(f"Couldn't tell whether a review is due ({type(error).__name__})")
        return False, problems


def main() -> None:
    now = datetime.now(timezone.utc)
    scheduled = os.environ.get("GITHUB_EVENT_NAME") == "schedule"
    check = before_review if sys.argv[1:] == ["review"] else before_forecast
    go, problems = check(now, scheduled)
    github.write_outputs(
        go=str(go).lower(), problems=json.dumps(problems, ensure_ascii=False) if problems else ""
    )


if __name__ == "__main__":
    main()
