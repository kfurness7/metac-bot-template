"""Live runs against a pretend Metaculus. Nothing here touches the real one."""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from datetime import date, timedelta

import pytest
from aiohttp.test_utils import TestServer

from bot import clock, settings
from bot.logbook import Logbook, read_log
from bot.metaculus import Metaculus, PostingIsOff
from bot.openrouter import OpenRouter
from bot.runner import LiveRun, TestPost, public_summary
from bot.settings import Switches
from tests.pretend import Failure, PretendMetaculus, answer_for, call, flex_busy, thinking

SEASON = str(settings.SEASON_ID)
SECRETS = {"METACULUS_TOKEN": "pretend-token"}
SEASON_ONLY = Switches(season_on=True, minibench_round=None, setup="D", credit=47)


def quick_model(request: dict, number: int) -> list[dict]:
    """Answers 30% straight away."""
    form = {
        "reasoning": "The base rate is modest and nothing in the news [S1] moves it far from there.",
        "status": "undecided",
        "confirmation_url": "",
        "confirmation_quote": "",
        "probability_percent": 30,
    }
    return [thinking(number), call("submit_forecast", form, number)]


@pytest.fixture
def live(stage, tmp_path, monkeypatch, fake_clock):
    monkeypatch.setenv("ALLOW_POSTING", "on")
    monkeypatch.setattr("forecasting_tools.util.misc.time.sleep", lambda _: None)

    @asynccontextmanager
    async def build(script=quick_model, switches=SEASON_ONLY):
        metaculus = PretendMetaculus()
        async with stage(script) as s, TestServer(metaculus.app()) as server:

            async def nap(seconds: float) -> None:
                """Real waiting while questions are being worked on, fake waiting otherwise."""
                import asyncio

                if any(not t.done() for t in run._running.values()):
                    await asyncio.sleep(0.02)
                else:
                    await fake_clock.sleep(seconds)

            def new_run(kind: type[LiveRun] = LiveRun) -> LiveRun:
                nonlocal run
                router = OpenRouter("k", s.session, s.router._base, sleep=fake_clock.sleep)
                client = Metaculus("pretend-token", str(server.make_url("/api")), pause=0)
                log = Logbook(tmp_path / f"{len(runs)}.log", SECRETS)
                run = kind(switches, router, client, s.services, log, sleep=nap)
                runs.append(run)
                return run

            runs: list[LiveRun] = []
            run: LiveRun = None  # type: ignore[assignment]
            yield metaculus, s, new_run

    return build


async def test_a_batch_is_answered_posted_and_commented(live, tmp_path):
    async with live() as (metaculus, s, new_run):
        for number in range(1, 9):
            metaculus.add(number, SEASON)
        metaculus.add(50, "someone-elses-contest")
        metaculus.add(51, settings.MINIBENCH_ID)
        run = new_run()
        report = await run.go()
        assert sorted(report.answered) == list(range(5001, 5009))
        assert not report.problems and not report.serious
        assert {f["question"] for f in metaculus.forecasts} == set(range(5001, 5009))
        assert all(f["probability_yes"] == pytest.approx(0.3) for f in metaculus.forecasts)
        assert len(metaculus.comments) == 8
        for comment in metaculus.comments:
            assert comment["is_private"] and "30.0%" in comment["text"]
        page = public_summary(report, run.router, 3)
        assert "30" not in page.replace("300", "")  # no forecasts on the public page
        records = list(read_log(tmp_path / "0.log", SECRETS))
        assert sum(r["type"] == "forecast" for r in records) == 8
        assert all(r["cost"] > 0 and r["reasoning"] and r["tools"] for r in records if r["type"] == "forecast")


async def test_a_second_run_changes_nothing(live):
    async with live() as (metaculus, s, new_run):
        metaculus.add(1, SEASON)
        await new_run().go()
        paid = len(s.openrouter.requests)
        report = await new_run().go()
        assert not report.answered and len(metaculus.forecasts) == 1
        assert len(s.openrouter.requests) == paid


@pytest.mark.parametrize("busy", [False, True])
async def test_a_question_that_is_open_for_weeks_is_answered_once(live, busy):
    """The first Spring 2027 question was open for a month. Most are open for 3 hours."""

    def script(request, number):
        if busy and request.get("service_tier") == "flex":
            return flex_busy()
        return quick_model(request, number)

    async with live(script) as (metaculus, s, new_run):
        metaculus.add(1, SEASON, opened=240, hours=24 * 31)
        report = await new_run().go()
        assert report.answered == [5001] and not report.problems
        asked = len(s.openrouter.requests)
        assert not (await new_run().go()).answered
        assert len(metaculus.forecasts) == 1 and len(s.openrouter.requests) == asked


async def test_everything_is_off_by_default(live):
    async with live(switches=settings.read_switches()) as (metaculus, s, new_run):
        metaculus.add(1, SEASON)
        metaculus.add(2, settings.MINIBENCH_ID)
        await new_run().go()
        assert not s.openrouter.requests and not metaculus.forecasts


async def test_without_permission_to_post_nothing_is_even_bought(live, monkeypatch):
    monkeypatch.delenv("ALLOW_POSTING")
    async with live() as (metaculus, s, new_run):
        metaculus.add(1, SEASON)
        run = new_run()
        report = await run.go()
        assert report.serious and not s.openrouter.requests and not metaculus.gets
        with pytest.raises(PostingIsOff):
            await run.metaculus.post_comment(None, "x")  # type: ignore[arg-type]


async def test_only_the_chosen_minibench_round_is_entered(live):
    monday = date.today() - timedelta(days=date.today().weekday())
    switches = Switches(season_on=False, minibench_round=monday, setup="D", credit=47)
    async with live(switches=switches) as (metaculus, s, new_run):
        metaculus.add(1, settings.MINIBENCH_ID, opened=0.2)
        metaculus.add(2, settings.MINIBENCH_ID, opened=24 * 15, hours=5)  # last round's
        metaculus.add(3, SEASON)
        report = await new_run().go()
        assert report.answered == [5001]


async def test_a_forecast_that_vanishes_is_posted_again(live):
    async with live() as (metaculus, s, new_run):
        metaculus.add(1, SEASON)
        metaculus.drop_forecasts = 1
        report = await new_run().go()
        assert report.answered == [5001] and len(metaculus.forecasts) == 2
        assert metaculus.forecasts[0] == metaculus.forecasts[1]


async def test_a_forecast_metaculus_refuses_is_kept_not_bought_again(live):
    async with live() as (metaculus, s, new_run):
        metaculus.add(1, SEASON)
        metaculus.fail_next["forecast"] = 10
        report = await new_run().go()
        assert report.answered == [5001] and not report.serious
        assert len(s.openrouter.requests) == 1  # paid once


async def test_a_failed_comment_is_tried_until_it_works(live):
    async with live() as (metaculus, s, new_run):
        metaculus.add(1, SEASON)
        metaculus.fail_next["comment"] = 3
        report = await new_run().go()
        assert len(metaculus.comments) == 1 and len(metaculus.forecasts) == 1
        assert not report.problems


async def test_a_comment_that_never_works_raises_the_alarm(live):
    async with live() as (metaculus, s, new_run):
        metaculus.add(1, SEASON)
        metaculus.fail_next["comment"] = 10_000
        report = await new_run().go()
        assert report.serious and "private comment" in report.problems[0]
        assert len(metaculus.forecasts) == 1


async def test_an_answered_question_is_never_paid_for_twice(live):
    """Even if Metaculus stops showing our forecasts, our own comment gives it away."""
    async with live() as (metaculus, s, new_run):
        metaculus.add(1, SEASON)
        await new_run().go()
        metaculus.posts[1]["question"]["my_forecasts"] = {"history": [], "latest": None}
        paid = len(s.openrouter.requests)
        report = await new_run().go()
        assert len(s.openrouter.requests) == paid and len(metaculus.forecasts) == 1
        assert report.serious and "wasn't answered a second time" in report.problems[0]


async def test_a_hopeless_question_costs_a_limited_amount(live, fake_clock):
    """The run stays until the question closes, so later runs can't start over."""
    broken = Failure(400, {"error": {"code": 400, "message": "nope"}})
    async with live(lambda *_: broken) as (metaculus, s, new_run):
        metaculus.add(1, SEASON, hours=3)
        metaculus.add(2, SEASON, hours=3)
        closes = clock.utc_now() + timedelta(hours=3)
        report = await new_run().go()
        assert report.serious and len([p for p in report.problems if "No forecast on" in p]) == 2
        assert clock.utc_now() > closes - timedelta(minutes=5)
        assert not metaculus.forecasts


async def test_a_second_try_goes_on_from_the_first(live, fake_clock, tmp_path):
    """With what that one found, and only the money it left. The maximum is per question."""

    def script(request, number):
        if fake_clock.ahead > timedelta(minutes=5):  # by then the trouble is over
            return quick_model(request, number)
        if number > 1:
            return Failure(400, {"error": {"code": 400, "message": "nope"}})
        return [call("read_page", {"url": "https://figures.example.com/", "find": ""}, number)]

    async with live(script) as (metaculus, s, new_run):
        metaculus.add(1, SEASON)
        report = await new_run().go()
        assert report.answered == [5001]
        first, second = [r for r in read_log(tmp_path / "0.log", SECRETS) if r["type"] == "forecast"]
        assert first["headline"] is None and second["headline"]
        assert first["cost"] > 0
        assert second["cost"] == pytest.approx(first["cost"] + second["turns"][0]["cost"], abs=1e-5)
        shown = s.openrouter.requests[-1]["input"][0]["content"][0]["text"]
        assert "https://figures.example.com/" in shown
        assert sum(tool["tool"] == "head_start" for tool in second["tools"]) == 1


async def test_out_of_credit_stops_at_once_and_says_so(live, fake_clock):
    async with live() as (metaculus, s, new_run):
        metaculus.add(1, SEASON)
        s.openrouter.usage = 47.0
        report = await new_run().go()
        assert report.serious and "run out" in report.problems[0]
        assert not s.openrouter.requests
        assert fake_clock.ahead < timedelta(minutes=5)


async def test_a_bad_key_stops_at_once_and_says_so(live):
    async with live() as (metaculus, s, new_run):
        metaculus.add(1, SEASON)
        s.openrouter.key_status = 401
        report = await new_run().go()
        assert report.serious and "OPENROUTER_API_KEY" in report.problems[0]


async def test_metaculus_hiccups_are_ridden_out(live):
    async with live() as (metaculus, s, new_run):
        metaculus.add(1, SEASON)
        metaculus.fail_next["list"] = 6
        report = await new_run().go()
        assert report.answered == [5001] and not report.serious


async def test_a_metaculus_outage_raises_the_alarm(live):
    async with live() as (metaculus, s, new_run):
        metaculus.fail_next["list"] = 10_000
        report = await new_run().go()
        assert report.serious and "didn't answer" in report.problems[0]


async def test_questions_that_open_mid_run_are_picked_up(live):
    async with live() as (metaculus, s, new_run):
        metaculus.add(1, SEASON)

        def script(request, number):
            if number == 1:
                metaculus.add(2, SEASON)
            return quick_model(request, number)

        s.openrouter.script = script
        report = await new_run().go()
        assert sorted(report.answered) == [5001, 5002]


async def test_a_question_nobody_can_parse_raises_the_alarm(live):
    async with live() as (metaculus, s, new_run):
        metaculus.add(1, SEASON)
        metaculus.add(2, SEASON, kind="telepathic")
        report = await new_run().go()
        assert report.answered == [5001]
        assert report.serious and "couldn't be read" in " ".join(report.problems)


async def test_the_test_post_answers_one_unscored_question(live):
    async with live() as (metaculus, s, new_run):
        metaculus.add(1, SEASON)  # switched on, but a test post must never touch it
        metaculus.add(2, settings.TEST_AREA_ID)
        metaculus.add(3, settings.TEST_AREA_ID)
        report = await new_run(TestPost).go()
        assert report.answered == [5002] and not report.serious
        assert [c["on_post"] for c in metaculus.comments] == [2]


async def test_a_missed_question_is_reported(live):
    async with live() as (metaculus, s, new_run):
        metaculus.add(1, SEASON, hours=-2, opened=5, status="closed")
        metaculus.add(2, SEASON, hours=-60, opened=70, status="closed")  # old news
        report = await new_run().go()
        assert len(report.problems) == 1 and "Missed" in report.problems[0]
        assert "/1" in report.problems[0]


async def test_every_type_can_be_posted(live, questions):
    async with live() as (metaculus, s, new_run):
        shapes = {
            "multiple_choice": dict(options=["A", "B", "C"], group_variable=""),
            "numeric": dict(scaling={"range_min": 0, "range_max": 100, "zero_point": None},
                            open_lower_bound=False, open_upper_bound=True, unit="cases"),
            "discrete": dict(scaling={"range_min": -0.5, "range_max": 10.5, "zero_point": None,
                                      "inbound_outcome_count": 11},
                             open_lower_bound=False, open_upper_bound=True),
            "date": dict(scaling={"range_min": 1790000000, "range_max": 1800000000, "zero_point": None},
                         open_lower_bound=True, open_upper_bound=True),
        }  # fmt: skip
        metaculus.add(1, SEASON)
        for number, (kind, more) in enumerate(shapes.items(), start=2):
            metaculus.add(number, SEASON, kind=kind, **more)
        run = new_run()

        def script(request, number):
            now = next(q for q in found if q.title in str(request["input"][0]))
            return [thinking(number), call("submit_forecast", answer_for(now), number)]

        found = await run.metaculus.open_questions(settings.SEASON_ID)
        s.openrouter.script = script
        report = await run.go()
        assert len(report.answered) == 5, report.problems
        by_number = {f["question"]: f for f in metaculus.forecasts}
        assert set(by_number[5002]["probability_yes_per_category"]) == {"A", "B", "C"}
        assert len(by_number[5003]["continuous_cdf"]) == 201
        assert len(by_number[5004]["continuous_cdf"]) == 12
        assert len(by_number[5005]["continuous_cdf"]) == 201


async def test_the_owner_hears_when_search_or_python_stops_working(live):
    async with live() as (metaculus, s, new_run):
        s.exa.status = 402
        s.box.broken = True
        metaculus.add(1, SEASON)
        report = await new_run().go()
        assert len(report.answered) == 1  # the forecast still goes out
        told = " ".join(report.problems)
        assert "free search credit at Exa is used up" in told and "Python box couldn't be started" in told
        assert not report.serious


async def test_a_forecast_that_arrived_despite_an_error_still_gets_its_comment(live):
    async with live() as (metaculus, s, new_run):
        metaculus.add(1, SEASON)
        metaculus.save_but_fail = 4  # every try the client makes
        report = await new_run().go()
        assert report.answered == [5001] and not report.problems
        assert len(metaculus.comments) == 1 and len(s.openrouter.requests) == 1


async def test_a_request_that_freezes_costs_minutes_not_the_question(live, monkeypatch):
    async with live() as (metaculus, s, new_run):
        metaculus.add(1, SEASON)
        run = new_run()
        monkeypatch.setattr("bot.metaculus.LONGEST_CALL", 0.3)
        monkeypatch.setattr(run.metaculus._client, "get_current_user_id", lambda: threading.Event().wait(3))
        report = await run.go()
        assert report.answered == [5001] and len(metaculus.comments) == 1
