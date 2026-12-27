"""The free setup check: spots real mistakes and never spends or posts."""

from __future__ import annotations

import pytest
from aiohttp.test_utils import TestServer

from bot import settings
from bot.metaculus import Metaculus
from bot.setup_check import FIX, LOOK, OK, SetupCheck, as_page
from bot.tools.python_box import BoxResult
from tests.pretend import PretendMetaculus


@pytest.fixture
def checked(stage, monkeypatch):
    monkeypatch.setattr("forecasting_tools.util.misc.time.sleep", lambda _: None)

    async def go(change=lambda s: None, box="LOCKED", season=None, tavily=False) -> dict:
        metaculus = PretendMetaculus()
        if season:
            metaculus.add(1, settings.SEASON_ID, **season)
        async with stage(lambda *_: [], tavily=tavily) as s, TestServer(metaculus.app()) as server:
            async def run(code):
                return BoxResult(box)

            s.box.run = run
            change(s)
            lines = await SetupCheck(
                s.router, Metaculus("t", str(server.make_url("/api")), pause=0), s.services,
                settings.read_switches(),
            ).go()  # fmt: skip
            assert not s.openrouter.requests and not metaculus.forecasts and not metaculus.comments
            assert "| What | Result |" in as_page(lines)
            return {line.what: line for line in lines}

    return go


async def test_a_good_setup(checked, monkeypatch):
    for name in ("METACULUS_TOKEN", "OPENROUTER_API_KEY", "EXA_API_KEY"):
        monkeypatch.setenv(name, "x")
    lines = await checked()
    wrong = {name: l.detail for name, l in lines.items() if l.result == FIX}
    assert not wrong
    assert lines["OpenRouter key and limit"].detail.startswith("Limit $47.00")
    assert lines["Half-price flex tier"].result == OK
    assert "up 98.5% of the last day" in lines["Half-price flex tier"].detail
    assert "nothing will be posted" in lines["Contest switches"].detail


async def test_missing_secrets_are_named(checked):
    assert "EXA_API_KEY" in (await checked())["Secrets"].detail


async def test_each_search_service_is_checked_by_itself(checked):
    exa, tavily = "Web search (Exa)", "Backup search (Tavily)"
    lines = await checked()
    assert lines[exa].result == OK
    assert lines[tavily].result == LOOK and "README.md" in lines[tavily].detail

    lines = await checked(tavily=True)
    assert lines[exa].result == lines[tavily].result == OK

    # A backup that works mustn't hide that the main one doesn't, or the other way round.
    lines = await checked(lambda s: setattr(s.exa, "status", 401), tavily=True)
    assert lines[exa].result == FIX and "the key wasn't accepted" in lines[exa].detail
    assert lines[tavily].result == OK
    lines = await checked(lambda s: setattr(s.tavily, "status", 401), tavily=True)
    assert lines[exa].result == OK and lines[tavily].result == FIX


LATER = {"status": "upcoming", "opened": -48, "hours": 51}
OPEN = {"status": "open", "opened": 1, "hours": 2}
OVER = {"status": "closed", "opened": 5, "hours": -2}


@pytest.mark.parametrize(("season", "switch", "result", "words"), [
    (LATER, "", OK, "1 question(s) visible, 0 open now. The next one opens "),
    (OPEN, "", LOOK, "1 open now. The first of those closes "),
    (OPEN, "on", OK, "1 open now. The first of those closes "),
    (OVER, "", OK, "1 question(s) visible, 0 open now."),
])  # fmt: skip
async def test_it_says_whether_the_season_has_open_questions(checked, monkeypatch, season, switch, result, words):
    monkeypatch.setenv("ENTER_SEASON", switch)
    line = (await checked(season=season))["Season page"]
    assert line.result == result and words in line.detail
    assert ("isn't answering" in line.detail) == (result == LOOK)


@pytest.mark.parametrize("limit", [None, 100.0])
async def test_a_missing_or_high_key_limit_must_be_fixed(checked, limit):
    lines = await checked(lambda s: setattr(s.openrouter, "limit", limit))
    assert lines["OpenRouter key and limit"].result == FIX


async def test_a_limit_is_not_mistaken_for_credit(checked):
    line = (await checked(lambda s: setattr(s.openrouter, "never_paid", True)))["OpenRouter key and limit"]
    assert line.result == LOOK and "No credit has been bought yet" in line.detail


async def test_a_leaky_box_must_be_fixed(checked):
    lines = await checked(box="OPEN: reached 1.1.1.1")
    assert lines["Locked Python box"].result == FIX


@pytest.mark.parametrize(("state", "result"), [("active", OK), ("disabled_fork", FIX), ("disabled_manually", FIX)])
async def test_workflows_that_github_switched_off_are_named(checked, github, state, result):
    github.workflows = [
        {"id": 1, "name": "4. Forecast in contests", "state": state,
         "path": ".github/workflows/run_bot_on_tournament.yaml"},
        {"id": 2, "name": "5. Weekly review", "state": "active", "path": ".github/workflows/review_bot.yaml"},
    ]  # fmt: skip
    line = (await checked())["Automatic runs"]
    assert line.result == result and ("4. Forecast in contests" in line.detail) == (result == FIX)
    assert "5. Weekly review" not in line.detail


async def test_flex_gone_is_worth_a_look_not_a_failure(checked):
    lines = await checked(lambda s: setattr(s.openrouter, "listing", []))
    assert lines["Half-price flex tier"].result == LOOK
