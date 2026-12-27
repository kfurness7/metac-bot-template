"""Switches are off by default, and money settings can't go past the owner's limit."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from bot import prompts, settings
from bot.budget import Budget, make_plan
from bot.logbook import LogLocked, Logbook, read_log


def test_everything_starts_off():
    switches = settings.read_switches()
    assert not switches.anything_on and not settings.posting_allowed()
    assert switches.setup == "D" and switches.credit == 47


@pytest.mark.parametrize(
    ("value", "expected"),
    [("2027-01-11", date(2027, 1, 11)), ("2027-01-12", None), ("on", None), ("off", None), ("", None)],
)
def test_minibench_takes_one_monday_at_a_time(monkeypatch, value, expected):
    monkeypatch.setenv("ENTER_MINIBENCH", value)
    switches = settings.read_switches()
    assert switches.minibench_round == expected
    assert bool(switches.problems) == (value not in ("2027-01-11", "off", ""))
    if expected:
        start, end = switches.minibench_window()
        assert start < datetime(2027, 1, 11, 15, tzinfo=timezone.utc) < end
        assert not start < datetime(2027, 1, 25, 15, tzinfo=timezone.utc) < end


@pytest.mark.parametrize("value", ["500", "-1", "0", "lots"])
def test_credit_never_goes_past_the_limit(monkeypatch, value):
    monkeypatch.setenv("AI_CREDIT_USD", value)
    switches = settings.read_switches()
    assert switches.credit == 47 and switches.problems


def test_every_lane_has_a_ceiling_and_flex_is_the_cheap_one():
    lanes = [getattr(settings, name) for name in dir(settings) if isinstance(getattr(settings, name), settings.Lane)]
    assert len(lanes) == 5
    for lane in lanes:
        assert 0 < lane.max_input_price < 3 and 0 < lane.max_output_price <= 12
    assert settings.SOL_FLEX.max_output_price < settings.SOL_NORMAL.output_price


def test_the_bot_is_told_how_much_its_plan_lets_it_research():
    """What it's told decides how much it researches, so the two have to go up together."""
    full = prompts.instructions(make_plan(0.108, "D").max_tool_calls)
    assert f"Most questions need {settings.USUAL_TOOL_CALLS} tool calls" in full
    least, most = (int(number) for number in settings.USUAL_TOOL_CALLS.split(" to "))
    assert least < most < settings.MAX_TOOL_CALLS
    steps = settings.MAX_MODEL_CALLS - 4
    assert most / steps < 2  # in the first practice run it made about 2 calls a step

    small = prompts.instructions(make_plan(0.06, "D").max_tool_calls)
    assert "only 8 tool calls" in small and settings.USUAL_TOOL_CALLS not in small
    assert "How much to look up" not in prompts.instructions()  # for models with nothing to look up


def test_the_longest_reply_has_time_to_arrive():
    """Even at 30 tokens a second. OpenRouter listed 34 to 47 for GPT-6.1 Sol."""
    assert settings.MAX_OUTPUT_TOKENS / 30 < settings.FLEX_REQUEST_TIMEOUT
    affordable = settings.HARD_STOP_COST / settings.SOL_NORMAL.output_price * 1e6
    assert min(affordable, settings.MAX_OUTPUT_TOKENS) / 30 < settings.NORMAL_REQUEST_TIMEOUT


@pytest.mark.parametrize("each", [0.08, 0.11, 0.15, 0.25])
@pytest.mark.parametrize("count", [335, 400, 500])
def test_no_season_can_break_the_budget(each, count):
    """Even if questions cost far more than planned, and there are far more of them."""
    budget, spent = Budget(47, "D"), 9.0  # after practice and the rehearsal
    for number in range(count):
        budget.update({"usage": spent, "limit_remaining": 47 - spent}, 0)
        plan = budget.plan("season", run_cost=0, season_seen=number, minibench_seen=0, season_on=True)
        assert budget.left(0) > settings.LUNA_NORMAL.output_price * settings.MIN_OUTPUT_TOKENS / 1e6
        most = (1 + settings.ANSWER_EXTRA) * plan.hard_stop
        spent += min({"high": each, "medium": 0.6 * each}[plan.effort], most)
    assert spent < 47.8


def test_the_rehearsal_gets_the_same_plan_as_the_season():
    budget = Budget(47, "D")
    budget.update({"usage": 2.5, "limit_remaining": 44.5}, 0)
    rehearsal = budget.plan("minibench", run_cost=0, season_seen=0, minibench_seen=0, season_on=False)
    assert (rehearsal.setup, rehearsal.effort) == ("D", "high")
    assert rehearsal.hard_stop == settings.HARD_STOP_COST


def test_money_promised_to_running_questions_is_set_aside():
    budget = Budget(10, "D")
    budget.update({"usage": 4, "limit_remaining": 6}, 0)
    budget.promise(1, make_plan(0.12, "D"))
    assert budget.left(0.5) == pytest.approx(6 - 0.5 - 0.12)
    budget.release(1)
    assert budget.left(0.5) == pytest.approx(5.5)


def test_logs_open_with_either_secret_and_nothing_else(tmp_path):
    both = {"METACULUS_TOKEN": "one", "OPENROUTER_API_KEY": "two"}
    path = tmp_path / "log.enc"
    book = Logbook(path, both)
    book.add({"forecast": "very private"})
    assert "private" not in path.read_text() and "one" not in path.read_text()
    for name, secret in both.items():
        assert list(read_log(path, {name: secret})) == [{"forecast": "very private"}]
    with pytest.raises(LogLocked):
        list(read_log(path, {"METACULUS_TOKEN": "guess"}))


def test_no_secret_means_no_log(tmp_path):
    Logbook(tmp_path / "log.enc", {}).add({"forecast": "x"})
    assert not (tmp_path / "log.enc").exists()
