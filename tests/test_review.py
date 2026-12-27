"""The weekly review: right numbers, one capped model call, and honest about confidence."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import pytest
from aiohttp.test_utils import TestServer
from metaculus_bot_review.client import ReviewClient

from bot.logbook import Logbook, read_log
from bot.review import WeeklyReview, confidence, in_range, stretch
from tests.pretend import Failure, PretendMetaculus, call

SECRETS = {"METACULUS_TOKEN": "pretend-token"}


def record(number: int, chance: float, **more) -> dict:
    when = datetime.now(timezone.utc) - timedelta(days=2)
    return {
        "type": "forecast", "time": when.strftime("%Y-%m-%dT%H:%M:%SZ"), "question_id": number + 5000,
        "headline": f"Probability of Yes: {chance:.1%}", "probability": chance, "cost": 0.09,
        "setup": "D", "reasoning": "It looked likely.", "criteria": "Resolves Yes if so.",
        "tools": [{"tool": "web_search"}], "turns": [{"cost": 0.05, "tier": "flex"}], **more,
    }  # fmt: skip


def reviewer(request: dict, _: int) -> list[dict]:
    text = request["input"][0]["content"][0]["text"]
    return [
        call(
            "write_review",
            {
                "misses": [
                    {"number": n, "cause": "treated_as_settled", "what_went_wrong": "It trusted a plan.",
                     "what_would_have_helped": "Checking the official source."}
                    for n in range(1, text.count("MISS ") + 1)
                ],
                "fixes": ["Ask for the official source before going above 90%."],
            },
        )
    ]  # fmt: skip


@pytest.fixture
def desk(stage, tmp_path, monkeypatch):
    monkeypatch.setenv("METACULUS_TOKEN", "pretend-token")
    monkeypatch.setattr("forecasting_tools.util.misc.time.sleep", lambda _: None)

    @asynccontextmanager
    async def build(script=reviewer, spend=True):
        metaculus = PretendMetaculus()
        async with stage(script) as s, TestServer(metaculus.app()) as server:
            client = ReviewClient(str(server.make_url("/api")), token="t",
                                  sleep_seconds_between_requests=0, sleep_jitter_seconds=0)  # fmt: skip

            def review() -> WeeklyReview:
                return WeeklyReview(s.router, None, tmp_path / "logs", spend, client, tmp_path / "out")

            yield metaculus, s, review, tmp_path

    return build


async def test_a_normal_week(desk):
    async with desk() as (metaculus, s, review, folder):
        log = Logbook(folder / "logs" / "a.enc", SECRETS)
        for number, (chance, result, score) in enumerate(
            [(0.95, "no", -120.0), (0.3, "no", 25.0), (0.6, "yes", 12.0)], start=1
        ):
            metaculus.add(number, "x")
            metaculus.resolve(number, result, score)
            log.add(record(number, chance))
        metaculus.add(4, "x")
        metaculus.resolve(4, "yes", 40.0, days_ago=20)  # already in an earlier review
        log.add({"type": "review", "time": "2026-12-01T00:00:00Z", "causes": [], "question_ids": [5004]})
        weekly = review()
        page = await weekly.go()
        assert "3 questions scored, -83 points (-27.7 each)" in page
        assert "4 questions scored, -43 points (-10.8 each)" in page
        assert "Place 2 of 3" in page
        assert "95.0%" in page and "It trusted a plan." in page
        assert "Ask for the official source" in page
        assert "Too early to tell. 4 of the 100" in page
        assert "Flex is still offered at $1 in and $5 out" in page
        assert "at 9.0 cents each" in page
        assert not weekly.problems
        assert len(s.openrouter.requests) == 1
        assert s.openrouter.requests[0]["max_output_tokens"] <= 6000
        saved = list(read_log(folder / "out" / "season-log.enc", SECRETS))
        reviews = [r for r in saved if r["type"] == "review"]
        assert len(saved) == 5 and sorted(reviews[1]["question_ids"]) == [5001, 5002, 5003]


async def test_a_second_try_doesnt_count_as_a_second_question(desk):
    """Its cost already includes the first try's."""
    async with desk() as (metaculus, s, review, folder):
        log = Logbook(folder / "logs" / "a.enc", SECRETS)
        earlier = datetime.now(timezone.utc) - timedelta(days=2, minutes=6)
        log.add(record(1, 0.3, headline=None, cost=0.03, time=earlier.strftime("%Y-%m-%dT%H:%M:%SZ")))
        log.add(record(1, 0.3))
        assert "last 7 days: 1, at 9.0 cents each" in await review().go()


async def test_causes_add_up_over_the_weeks(desk):
    async with desk() as (metaculus, s, review, folder):
        metaculus.add(1, "x")
        metaculus.resolve(1, "no", -50.0)
        log = Logbook(folder / "logs" / "season-log.enc", SECRETS)
        log.add({"type": "review", "time": "2026-01-01T00:00:00Z", "causes": ["treated_as_settled"] * 2,
                 "question_ids": []})  # fmt: skip
        page = await review().go()
        assert "treated an open question as settled (3)" in page
        assert "Seen 3 times or more" in page


async def test_a_quiet_week_costs_nothing(desk):
    async with desk() as (metaculus, s, review, folder):
        page = await review().go()
        assert "nothing to review" in page and not s.openrouter.requests
        metaculus.add(1, "x")
        metaculus.resolve(1, "yes", 30.0)
        page = await review().go()
        assert "None of the new questions scored below average" in page and not s.openrouter.requests


async def test_nothing_is_reviewed_twice(desk):
    async with desk() as (metaculus, s, review, folder):
        metaculus.add(1, "x")
        metaculus.resolve(1, "no", -50.0)
        await review().go()
        (folder / "logs").mkdir(exist_ok=True)
        (folder / "out" / "season-log.enc").rename(folder / "logs" / "season-log.enc")
        page = await review().go()
        assert "**New since the last review:** no questions scored" in page
        assert "**All together:** 1 questions scored, -50 points" in page
        assert len(s.openrouter.requests) == 1


async def test_without_the_model_the_numbers_still_come(desk):
    broken = Failure(400, {"error": {"code": 400, "message": "nope"}})
    async with desk(lambda *_: broken) as (metaculus, s, review, folder):
        metaculus.add(1, "x")
        metaculus.resolve(1, "no", -50.0)
        weekly = review()
        page = await weekly.go()
        assert "1 questions scored, -50 points" in page and "Not looked into" in page
        assert weekly.problems


async def test_flex_disappearing_is_reported(desk):
    async with desk() as (metaculus, s, review, folder):
        s.openrouter.listing = []
        weekly = review()
        page = await weekly.go()
        assert "no longer offered" in page and "BOT_SETUP" in weekly.problems[0]


def test_stretch_finds_overconfidence_and_timidity():
    bold = [(0.9, n % 10 < 7) for n in range(300)] + [(0.1, n % 10 < 3) for n in range(300)]
    timid = [(0.6, n % 10 < 9) for n in range(300)]
    fair = [(0.8, n % 10 < 8) for n in range(300)]
    assert stretch(bold)[2] < 1 and stretch(timid)[1] > 1
    low, high = stretch(fair)[1:]
    assert low < 1 < high


def test_ranges_are_checked_on_the_right_scale():
    class Outcome:
        resolution = "100"
        scores = None

    class Item:
        outcome = Outcome
        record = {"curve": [n / 200 for n in range(201)], "range": [1, 10_000], "zero_point": 0}

    assert in_range(Item) is True  # halfway up a log scale, though only 1% of the way in numbers
    Item.record = Item.record | {"zero_point": None}
    assert in_range(Item) is False


def test_no_verdict_before_a_hundred():
    assert "Too early" in confidence([None] * 99)  # type: ignore[list-item]
