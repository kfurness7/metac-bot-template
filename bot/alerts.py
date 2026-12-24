"""
Tells the owner things by opening an issue on the GitHub repo, which GitHub emails to them.

    python3 -m bot.alerts problems FOLDER          something needs a look
    python3 -m bot.alerts page FILE                the weekly review

It runs in its own job, apart from the forecasting, with none of the bot's keys.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path

from bot import github

TITLE = "The forecasting bot needs a look"
MOST = 25
MYSELF = "github-actions[bot]"  # anyone can write on a public repo, so only trust our own
ONCE_ONLY = "/questions/"  # a problem with one question is never reported twice


class IssuesOff(Exception):
    """The repo has no Issues page to write on."""


def _call(method: str, path: str, body: dict | None = None):
    try:
        return github.call(method, path, body)
    except urllib.error.HTTPError as error:
        if error.code in {404, 410}:
            raise IssuesOff from None
        raise


def clean(text: str) -> str:
    """One harmless line: no mentions, no markup, nothing long."""
    text = re.sub(r"[\r\n`<>\[\]]+", " ", str(text)).replace("@", "(at)")
    return " ".join(text.split())[:400]


def collect(folder: Path, results: dict[str, str], extra: list[str] | None = None) -> list[str]:
    """Problems the jobs wrote down, plus any job that died without saying why."""
    found = [clean(text) for text in extra or []]
    for file in sorted(folder.rglob("problems.json")):
        try:
            found += [clean(text) for text in json.loads(file.read_text())]
        except (json.JSONDecodeError, OSError, TypeError):
            found.append("A run left a report that can't be read.")
    if not any(folder.rglob("problems.json")):
        said = {"failure": "failed before it could say why", "cancelled": "was stopped before it finished"}
        found += [
            f"The {name} job {said[result]}. The run's page has the details."
            for name, result in results.items()
            if result in said
        ]
    return list(dict.fromkeys(text for text in found if text))[:MOST]


def _everything_on(issue: dict) -> str:
    """The text of an alert and of what the bot added to it since."""
    seen = str(issue.get("body") or "")
    for page in range(1, 6):
        comments = _call("GET", f"/issues/{issue['number']}/comments?per_page=100&page={page}")
        seen += "\n".join(str(c.get("body") or "") for c in comments if _is_ours(c))
        if len(comments) < 100:
            break
    return seen


def _is_ours(item: dict) -> bool:
    return (item.get("user") or {}).get("login") == MYSELF


def raise_alert(problems: list[str], run_url: str) -> str:
    """Open an issue, or add to the open one. Never repeats what's already there."""
    owner = github.owner()
    listed = _call("GET", "/issues?state=all&sort=updated&direction=desc&per_page=100")
    alerts = [i for i in listed if i.get("title") == TITLE and _is_ours(i) and "pull_request" not in i]
    known = next((i for i in alerts if i["state"] == "open"), None)
    recently = datetime.now(timezone.utc) - timedelta(days=4)
    for issue in alerts:
        closed_at = issue.get("closed_at")
        if closed_at and datetime.fromisoformat(closed_at.replace("Z", "+00:00")) > recently:
            seen = _everything_on(issue)
            problems = [text for text in problems if ONCE_ONLY not in text or text not in seen]
    if not problems:
        return "already reported"
    if known is None:
        lines = "\n".join(f"- {text}" for text in problems)
        body = (
            f"@{owner}\n\n{lines}\n\n[The run that found this]({run_url})\n\n"
            "Not sure what to do? Show this page to Claude. Close the issue once it's sorted, "
            "and a new one will open if anything else comes up."
        )
        _call("POST", "/issues", {"title": TITLE, "body": body})
        return "opened"
    seen = _everything_on(known)
    new = [text for text in problems if text not in seen]
    if not new:
        return "already reported"
    lines = "\n".join(f"- {text}" for text in new)
    _call(
        "POST",
        f"/issues/{known['number']}/comments",
        {"body": f"@{owner}\n\n{lines}\n\n[The run that found this]({run_url})"},
    )
    return "added"


def post_page(text: str) -> str:
    """Post a finished page. Its first line, a heading, becomes the title."""
    title, _, body = text.partition("\n")
    title = clean(title.lstrip("# "))
    _call("POST", "/issues", {"title": title, "body": f"@{github.owner()}\n\n{body.strip()}"[:60_000]})
    return f"posted '{title}'"


def main() -> int:
    kind, place = sys.argv[1], Path(sys.argv[2])
    if kind == "page":
        try:
            print(post_page(place.read_text()))
        except IssuesOff:
            print("Issues are turned off, so the review is only on this run's page.")
        return 0

    results = json.loads(os.environ.get("JOB_RESULTS") or "{}")
    problems = collect(place, results, json.loads(os.environ.get("EXTRA_PROBLEMS") or "[]"))
    if not problems:
        print("Nothing to report")
        return 0
    try:
        print("Alert", raise_alert(problems, os.environ.get("RUN_URL", "")))
        return 0
    except IssuesOff:
        print("Issues are turned off, so this run fails instead. GitHub emails you about that.")
    if page := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(page, "a") as file:
            file.write("## Needs a look\n\n" + "\n".join(f"- {text}" for text in problems) + "\n")
    print("\n".join(problems))
    return 1


if __name__ == "__main__":
    sys.exit(main())
