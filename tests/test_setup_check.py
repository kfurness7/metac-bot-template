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

    async def go(change=lambda s: None, box="LOCKED") -> dict:
        metaculus = PretendMetaculus()
        async with stage(lambda *_: []) as s, TestServer(metaculus.app()) as server:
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
    assert "nothing will be posted" in lines["Contest switches"].detail


async def test_missing_secrets_are_named(checked):
    assert "EXA_API_KEY" in (await checked())["Secrets"].detail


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
