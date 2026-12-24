"""The practice run: every type, a valid answer for each, and no way to post."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone

import pytest

import main
from bot.logbook import Logbook
from bot.practice.run import PracticeRun, load_questions
from tests.pretend import careful_model, flex_busy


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
        assert question.resolve_time < now, "never practise on open or upcoming questions"
        assert question.pretend_now < question.resolve_time
    assert sum(question.resolution is not None for question in questions) >= 7


@pytest.mark.parametrize("setup", ["D", "C"])
async def test_the_whole_run_passes_and_reports(stage, tmp_path, setup):
    async with stage(any_question_model) as s:
        trial = PracticeRun(s.router, s.services, Logbook(tmp_path / "l.enc", {}), setup, 2.5)
        await trial.go()
        page = trial.report()
        assert trial.passed, page
        assert "10 of 10 answers are valid" in page and "**Passed.**" in page
        assert page.count("| valid |") == 10


async def test_a_dear_run_recommends_the_backup_setup(stage, tmp_path):
    async with stage(any_question_model) as s:
        real = s.router._read_reply

        def pricey(lane, body, seconds):
            body["usage"]["cost"] = 0.04
            return real(lane, body, seconds)

        s.router._read_reply = pricey
        trial = PracticeRun(s.router, s.services, Logbook(tmp_path / "l.enc", {}), "D", 2.5)
        await trial.go()
        assert trial.average_cost > 0.11 and "switch to setup C" in trial.report()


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
