"""The agent on real (closed) questions, with a pretend model."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest

from bot import clock, curves, settings
from bot.agent import BACKUP_COST, Forecaster, Outcome, Shared
from bot.budget import make_plan
from bot.openrouter import OutOfCredit
from bot.practice.run import load_questions
from bot.question import BINARY, CHOICE, Question
from bot.toolbox import ToolBox
from tests.pretend import (
    FLEX_LISTING,
    Failure,
    answer_for,
    call,
    careful_model,
    flex_busy,
    thinking,
    tool_names,
)


async def forecast(stage, question: Question, setup: str = "D", allowance: float = 0.12,
                   shared: Shared | None = None) -> tuple[Outcome, ToolBox]:  # fmt: skip
    box = ToolBox(question, stage.services)
    shared = shared or Shared(stage.router)
    outcome = await Forecaster(question, shared, box, make_plan(allowance, setup)).run()
    return outcome, box


def use_all_the_room(stage, which: set[int] | None = None) -> None:
    """Makes replies as long, and as dear, as each request allows. All of them, or just some."""
    real = stage.router._read_reply

    def read(lane, body, seconds):
        if which is None or len(stage.openrouter.requests) in which:
            room = stage.openrouter.requests[-1]["max_output_tokens"]
            body["usage"]["cost"] = 0.012 * lane.input_price + room * lane.output_price / 1e6
        return real(lane, body, seconds)

    stage.router._read_reply = read


def last_words(request: dict) -> str:
    return request["input"][-1]["content"][0]["text"]


def check_valid(question: Question, outcome: Outcome) -> None:
    answer = outcome.forecast
    assert answer is not None, outcome.problems
    if question.kind == BINARY:
        assert 0.01 <= answer.probability <= 0.99
    elif question.kind == CHOICE:
        assert set(answer.options) == set(question.options)
        assert sum(answer.options.values()) == pytest.approx(1)
    else:
        assert len(answer.curve) == question.cdf_size
        curves.check(question, answer.curve)


@pytest.mark.parametrize("setup", ["D", "C", "LEAN"])
@pytest.mark.parametrize("number", range(10))
async def test_every_practice_question_gets_a_valid_forecast(stage, fake_clock, number, setup):
    question = load_questions()[number]
    async with stage(careful_model(question)) as s:
        outcome, box = await forecast(s, question, setup, 0.12 if setup != "LEAN" else 0.02)
        check_valid(question, outcome)
        assert not outcome.problems
        assert 0 < outcome.cost < settings.HARD_STOP_COST
        assert sum(box.used.values()) <= settings.MAX_TOOL_CALLS
        assert outcome.cost == pytest.approx(s.openrouter.usage)


async def test_setup_d_uses_sol_on_flex_with_a_price_ceiling(stage, questions):
    question = questions[BINARY]
    async with stage(careful_model(question)) as s:
        outcome, _ = await forecast(s, question)
        assert outcome.how == "setup D"
        for request in s.openrouter.requests:
            assert request["model"] == "openai/gpt-6.1-sol"
            assert request["service_tier"] == "flex"
            assert request["provider"]["max_price"] == {"prompt": 1.2, "completion": 6.0}
            assert request["provider"]["only"] == ["openai"]


async def test_thinking_is_sent_back_unchanged(stage, questions):
    question = questions[BINARY]
    async with stage(careful_model(question)) as s:
        await forecast(s, question)
        last = s.openrouter.requests[-1]["input"]
        assert thinking(1) in last
        asked = [i["call_id"] for i in last if i["type"] == "function_call"]
        answered = [i["call_id"] for i in last if i["type"] == "function_call_output"]
        assert asked == answered


async def test_the_community_prediction_never_reaches_the_model(stage, questions):
    question = questions[BINARY]
    async with stage(careful_model(question)) as s:
        await forecast(s, question)
        everything = str(s.openrouter.requests)
        assert "63%" not in everything  # the pretend search returns a Metaculus page with this
        assert "metaculus.com" not in everything


async def test_flex_gone_switches_to_the_backup_setup(stage, questions):
    question = questions[BINARY]
    steady = careful_model(question)

    def script(request, number):
        return flex_busy() if request.get("service_tier") == "flex" else steady(request, number)

    async with stage(script) as s:
        s.openrouter.listing = [{**FLEX_LISTING, "service_tier": "default"}]
        shared = Shared(s.router)
        outcome, _ = await forecast(s, question, shared=shared)
        check_valid(question, outcome)
        assert outcome.how == "setup C"
        assert shared.flex_gone
        models = [r["model"] for r in s.openrouter.requests]
        assert models[0] == "openai/gpt-6.1-sol" and "openai/gpt-6.2-sol" in models


async def test_a_model_that_never_stops_researching_is_stopped(stage, questions):
    question = questions[BINARY]

    def script(request, number):
        if isinstance(request.get("tool_choice"), dict):
            return [call("submit_forecast", answer_for(question), number)]
        return [
            call("web_search", {"query": f"more {number} {n}", "days_back": 0, "site": ""}, number * 10 + n)
            for n in range(3)
        ]

    async with stage(script) as s:
        outcome, box = await forecast(s, question)
        check_valid(question, outcome)
        assert box.used["web_search"] <= settings.MAX_SEARCHES
        assert outcome.cost < settings.HARD_STOP_COST


@pytest.mark.parametrize("setup", ["D", "C"])
@pytest.mark.parametrize("minutes_left", [180, 50])  # on flex, then at the normal price
@pytest.mark.parametrize("cut_off", [False, True])
async def test_cost_cap_holds_when_every_reply_is_as_long_as_allowed(
    stage, questions, setup, minutes_left, cut_off
):
    question = replace(
        questions[BINARY], close_time=clock.utc_now() + timedelta(minutes=minutes_left)
    )

    def script(request, number):
        return [call("run_python", {"code": f"print({number})"}, number)]  # never answers

    async with stage(script) as s:
        use_all_the_room(s)
        if cut_off:
            s.openrouter.truncate = set(range(1, 100))
        outcome, _ = await forecast(s, question, setup)
        assert outcome.forecast is None
        assert settings.HARD_STOP_COST < outcome.cost < settings.MOST_ONE_QUESTION_CAN_COST


async def test_a_cut_off_reply_doesnt_end_the_research(stage, questions):
    question = questions[BINARY]
    async with stage(careful_model(question)) as s:
        s.openrouter.truncate = {1}
        outcome, box = await forecast(s, question)
        check_valid(question, outcome)
        assert outcome.how == "setup D" and outcome.cut_off == 1
        assert s.openrouter.requests[1]["tool_choice"] == "auto"
        assert "Carry on" in last_words(s.openrouter.requests[1])
        assert box.used["web_search"] == box.used["run_python"] == 1
        assert outcome.research_ended == "it had enough"


async def test_not_even_when_that_reply_cost_more_than_research_may(stage, questions):
    question = questions[BINARY]
    async with stage(careful_model(question)) as s:
        s.openrouter.truncate = {1}
        use_all_the_room(s, {1})
        outcome, box = await forecast(s, question)
        assert s.openrouter.requests[0]["max_output_tokens"] == 24_000
        assert outcome.turns[0]["cost"] > settings.RESEARCH_STOP_COST
        assert box.used["web_search"] == box.used["run_python"] == 1
        assert outcome.how == "setup D" and outcome.research_ended == "it had enough"


async def test_the_answer_gets_room_after_long_replies_used_up_the_money(stage, questions):
    question = questions[BINARY]
    async with stage(careful_model(question)) as s:
        s.openrouter.truncate = {1, 2}
        use_all_the_room(s, {1, 2})
        outcome, _ = await forecast(s, question)
        check_valid(question, outcome)
        assert sum(turn["cost"] for turn in outcome.turns[:2]) > settings.HARD_STOP_COST
        assert outcome.how == "setup D" and outcome.research_ended == "cost limit"
        assert s.openrouter.requests[2]["tool_choice"]["name"] == "submit_forecast"
        assert s.openrouter.requests[2]["max_output_tokens"] > settings.MIN_OUTPUT_TOKENS


async def test_a_cut_off_answer_is_asked_for_again(stage, questions):
    question = questions[BINARY]

    def script(request, number):
        if request["tool_choice"] == "auto":
            return [call("read_page", {"url": f"https://site{number}.example.com", "find": ""}, number)]
        if not s.openrouter.truncate:
            s.openrouter.truncate = {number}
        return [call("submit_forecast", answer_for(question), number)]

    async with stage(script) as s:
        outcome, _ = await forecast(s, question)
        check_valid(question, outcome)
        assert outcome.how == "setup D" and outcome.cut_off == 1
        assert s.openrouter.requests[-1]["tool_choice"]["name"] == "submit_forecast"
        assert "hand in your answer now" in last_words(s.openrouter.requests[-1])


async def test_replies_that_are_always_cut_off_dont_go_on_for_ever(stage, questions):
    question = questions[BINARY]
    steady = careful_model(question)

    async with stage(steady) as s:
        s.openrouter.truncate = set(range(1, 7))  # cheap ones, so money doesn't stop them
        outcome, _ = await forecast(s, question)
        check_valid(question, outcome)
        assert outcome.research_ended == "too many cut-off replies"
        assert "Gemini" in outcome.how and len(s.openrouter.requests) == 7


async def test_the_last_backup_always_gets_room_to_answer(stage, questions):
    """However much the others spent. A missed question scores zero."""
    question = questions[BINARY]
    steady = careful_model(question)
    prices = {settings.SOL_FLEX.model: 0.07, settings.GEMINI_BACKUP.model: 0.05}

    def script(request, number):
        if request["model"] in prices:
            return [call("run_python", {"code": f"print({number})"}, number)]  # never answers
        return steady(request, number)

    async with stage(script) as s:
        real = s.router._read_reply

        def pricey(lane, body, seconds):
            body["usage"]["cost"] = prices.get(lane.model, body["usage"]["cost"])
            return real(lane, body, seconds)

        s.router._read_reply = pricey
        outcome, _ = await forecast(s, question)
        check_valid(question, outcome)
        assert "Luna" in outcome.how
        assert outcome.cost > settings.ABSOLUTE_STOP_COST + 0.02
        assert s.openrouter.requests[-1]["max_output_tokens"] == settings.MAX_OUTPUT_TOKENS


async def test_backup_models_take_over_when_openai_is_down(stage, questions):
    question = questions[BINARY]
    steady = careful_model(question)
    down = Failure(503, {"error": {"code": 503, "message": "down",
                                   "metadata": {"error_type": "provider_overloaded"}}})  # fmt: skip

    def script(request, number):
        return down if request["model"].startswith("openai/") else steady(request, number)

    async with stage(script) as s:
        outcome, _ = await forecast(s, question)
        check_valid(question, outcome)
        assert "Gemini" in outcome.how
        assert question.time_left() > timedelta(minutes=40)  # it kept time in hand
        most = 1e6 * BACKUP_COST / settings.GEMINI_BACKUP.output_price
        assert s.openrouter.requests[-1]["max_output_tokens"] == pytest.approx(most, abs=1)


async def test_no_guess_is_made_up_when_everything_fails(stage, questions):
    question = questions[BINARY]
    async with stage(lambda *_: Failure(500, {"error": {"code": 500, "message": "broken"}})) as s:
        outcome, _ = await forecast(s, question)
        assert outcome.forecast is None
        assert outcome.how == "no forecast"


async def test_running_out_of_credit_is_not_hidden(stage, questions):
    broke = Failure(402, {"error": {"code": 402, "message": "Insufficient credits",
                                    "metadata": {"error_type": "payment_required"}}})  # fmt: skip
    async with stage(lambda *_: broke) as s:
        with pytest.raises(OutOfCredit):
            await forecast(s, questions[BINARY])


async def test_almost_closed_questions_get_a_quick_answer(stage, questions):
    question = replace(questions[BINARY], close_time=clock.utc_now() + timedelta(minutes=6))
    async with stage(careful_model(question)) as s:
        outcome, box = await forecast(s, question)
        check_valid(question, outcome)
        assert len(s.openrouter.requests) == 1
        assert "service_tier" not in s.openrouter.requests[0]
        assert not box.used


async def test_broken_tools_never_stop_a_forecast(stage, questions):
    question = questions["numeric"]
    async with stage(careful_model(question), pages={}) as s:
        s.exa.status = 500
        outcome, box = await forecast(s, question)
        check_valid(question, outcome)
        assert box.failed["web_search"] == 1


async def test_an_overconfident_answer_is_questioned_once_then_capped(stage, questions):
    question = questions[BINARY]
    async with stage(careful_model(question, probability_percent=99.9, status="officially_confirmed",
                                   confirmation_quote="It definitely happened already, trust me.",
                                   confirmation_url="https://example.com")) as s:  # fmt: skip
        outcome, _ = await forecast(s, question)
        assert outcome.checks == ["settled"]
        assert outcome.forecast.probability == 0.98  # the quote isn't on any page it read


async def test_nonsense_answers_get_sent_back(stage, questions):
    question = questions["numeric"]
    good = careful_model(question)

    def script(request, number):
        answer = good(request, number)
        if answer[-1]["name"] == "submit_forecast" and number < 5:
            return [thinking(number), call("submit_forecast", '{"reasoning": "cut o', number)]
        return answer

    async with stage(script) as s:
        outcome, _ = await forecast(s, question)
        check_valid(question, outcome)
        assert "write_memo" not in tool_names(s.openrouter.requests[0])
