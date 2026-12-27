"""The practice run: every type, a valid answer for each, and no way to post."""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone

import pytest

import main
from bot import settings
from bot.logbook import Logbook
from bot.practice.run import PracticeRun, load_questions
from tests.pretend import call, careful_model, flex_busy


def any_question_model(request: dict, number: int):
    first = request["input"][0]["content"][0]["text"]
    question = next(q for q in load_questions() if q.title in first)
    return careful_model(question)(request, number)


def test_ten_closed_questions_of_every_type():
    questions = load_questions()
    assert len(questions) == 10
    assert Counter(q.kind for q in questions).keys() == {
        "binary", "multiple_choice", "numeric", "discrete", "date",
    }  # fmt: skip
    now = datetime.now(timezone.utc)
    for question in questions:
        assert question.resolve_time < now, "never practice on open or upcoming questions"
        assert question.pretend_now < question.resolve_time
    assert sum(question.resolution is not None for question in questions) >= 7


@pytest.mark.parametrize("setup", ["D", "C"])
async def test_the_whole_run_passes_and_reports(stage, tmp_path, setup):
    async with stage(any_question_model) as s:
        trial = PracticeRun(s.router, s.services, Logbook(tmp_path / "l.enc", {}), setup, 2.5)
        await trial.go()
        page = trial.report()
        assert trial.passed, page
        assert "10 of 10 answers are valid" in page and "**Passed" in page
        assert page.count("| valid |") == 10
        assert "Replies cut off for length: 0 of " in page
        assert "Why research ended: it had enough (10)" in page
        assert "Tool calls refused at a limit: none" in page
        assert re.search(r"took \d\.\d replies and \d\.\d tool calls\. The model read [\d,]{5,} tokens, "
                         r"\d+% of them cheaply from the cache, and wrote [\d,]+, \d+% of them", page)  # fmt: skip


@pytest.mark.parametrize(
    ("each_reply", "questions", "verdict"),
    [
        (0.025, 10, "money to spare.** 7.5 cents is under 9, so part of the budget would go unused"),
        (0.025, 1, "**Passed.**"),  # one question says too little to change the limits
        (0.033, 10, "**Passed.**"),
        (0.040, 10, "too expensive.** 12.0 cents is over the 11-cent limit"),
    ],
)
async def test_the_average_cost_decides_what_comes_next(stage, tmp_path, each_reply, questions, verdict):
    async with stage(any_question_model) as s:
        real = s.router._read_reply

        def priced(lane, body, seconds):
            body["usage"]["cost"] = each_reply
            return real(lane, body, seconds)

        s.router._read_reply = priced
        trial = PracticeRun(s.router, s.services, Logbook(tmp_path / "l.enc", {}), "D", 2.5, only=questions)
        await trial.go()
        assert trial.average_cost == pytest.approx(3 * each_reply)
        assert verdict in trial.report()


async def test_cut_off_replies_show_up_in_the_report(stage, tmp_path):
    async with stage(any_question_model) as s:
        s.openrouter.truncate = {1, 2}
        trial = PracticeRun(s.router, s.services, Logbook(tmp_path / "l.enc", {}), "D", 2.5, only=1)
        await trial.go()
        assert trial.passed
        assert "**Replies cut off for length: 2 of 5 (question 1)**" in trial.report()


async def test_the_report_shows_which_limits_were_reached(stage, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MAX_MODEL_CALLS", 12)  # so the money doesn't run out first

    def script(request, number):
        if request["tool_choice"] != "auto":
            return any_question_model(request, number)
        return [
            call("web_search", {"query": f"more {number}", "days_back": 0, "site": ""}, number * 10 + n)
            for n in range(3)
        ]

    async with stage(script) as s:
        trial = PracticeRun(s.router, s.services, Logbook(tmp_path / "l.enc", {}), "D", 2.5, only=1)
        await trial.go()
        page = trial.report()
        assert "Why research ended: limit on steps (1)" in page
        asked = 3 * (len(s.openrouter.requests) - 1)
        refused = asked - settings.MAX_SEARCHES
        assert f"Tool calls refused at a limit: {refused} (search {refused})" in page


async def test_the_spending_limit_stops_it(stage, tmp_path):
    async with stage(any_question_model) as s:
        trial = PracticeRun(s.router, s.services, Logbook(tmp_path / "l.enc", {}), "D", 0.0)
        await trial.go()
        assert not s.openrouter.requests and not trial.passed
        assert "Not ready" in trial.report()


async def test_even_dear_questions_side_by_side_stay_under_the_limit(stage, tmp_path):
    async with stage(any_question_model) as s:
        real = s.router._read_reply

        def pricey(lane, body, seconds):
            body["usage"]["cost"] = 0.07
            return real(lane, body, seconds)

        s.router._read_reply = pricey
        trial = PracticeRun(s.router, s.services, Logbook(tmp_path / "l.enc", {}), "D", 1.0)
        await trial.go()
        done = [row for row in trial.rows if row.outcome]
        assert 0.6 < s.router.usage.cost <= 1.0 and 0 < len(done) < 10
        assert "skipped, to stay under" in trial.report() and not trial.passed


async def test_busy_flex_shows_up_in_the_report(stage, tmp_path):
    steady = any_question_model

    def script(request, number):
        return flex_busy() if number <= 3 else steady(request, number)

    async with stage(script) as s:
        trial = PracticeRun(s.router, s.services, Logbook(tmp_path / "l.enc", {}), "D", 2.5, only=1)
        await trial.go()
        assert trial.passed and "Flex was busy 3 time(s)" in trial.report()


async def test_it_refuses_to_run_with_a_metaculus_token(monkeypatch):
    monkeypatch.setenv("METACULUS_TOKEN", "x")
    with pytest.raises(main.CantStart, match="must not be given"):
        await main.practice("D", None, 1.0)
