"""The commands the workflows call: what they print, save and return."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager

import pytest
from aiohttp.test_utils import TestServer

import main
from bot.metaculus import Metaculus
from tests.pretend import PretendMetaculus, careful_model


@pytest.fixture(autouse=True)
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "OUT", tmp_path / "out")
    return tmp_path / "out"


def start(monkeypatch, *words: str) -> int:
    monkeypatch.setattr("sys.argv", ["main.py", *words])
    with pytest.raises(SystemExit) as stop:
        main.main()
    return int(stop.value.code or 0)


def problems(out) -> list[str]:
    return json.loads((out / "problems.json").read_text())


def test_with_everything_off_nothing_happens(monkeypatch, out, tmp_path):
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "outputs"))
    assert start(monkeypatch, "run") == 0
    assert problems(out) == [] and "No contest is switched on" in (out / "summary.md").read_text()
    assert (tmp_path / "outputs").read_text() == "problems=\n"


def test_a_missing_secret_is_explained_not_shouted(monkeypatch, out, tmp_path):
    monkeypatch.setenv("ENTER_SEASON", "on")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "outputs"))
    assert start(monkeypatch, "run") == 0  # the alert job reports it, once
    assert "METACULUS_TOKEN, OPENROUTER_API_KEY, EXA_API_KEY" in problems(out)[0]
    assert (tmp_path / "outputs").read_text() == "problems=yes\n"
    assert start(monkeypatch, "practice") == 1


@pytest.fixture
def wired(stage, monkeypatch, questions):
    """The real commands with pretend services behind them."""
    monkeypatch.setattr("forecasting_tools.util.misc.time.sleep", lambda _: None)
    for name in ("METACULUS_TOKEN", "OPENROUTER_API_KEY", "EXA_API_KEY"):
        monkeypatch.setenv(name, "pretend")

    @asynccontextmanager
    async def build(script=None):
        metaculus = PretendMetaculus()
        async with stage(script or careful_model(questions["binary"])) as s:
            async with TestServer(metaculus.app()) as server:

                @asynccontextmanager
                async def parts():
                    yield main.Parts(s.router, s.services, s.session)

                monkeypatch.setattr(main, "open_parts", parts)
                real = Metaculus
                monkeypatch.setattr(
                    main, "Metaculus", lambda token: real(token, str(server.make_url("/api")), pause=0)
                )
                yield metaculus, s

    return build


async def test_a_run_writes_its_report_and_an_encrypted_log(wired, monkeypatch, out):
    monkeypatch.setenv("ENTER_SEASON", "on")
    monkeypatch.setenv("ALLOW_POSTING", "on")
    async with wired() as (metaculus, s):
        metaculus.add(1, main.settings.SEASON_ID)
        assert await main.run(main.LiveRun)
        assert len(metaculus.forecasts) == 1 and len(metaculus.comments) == 1
    summary = (out / "summary.md").read_text()
    assert "Questions answered: **1**" in summary and problems(out) == []
    log = (out / "log.enc").read_text()
    assert log.count("\n") == 3 and "forecast" not in log.split("\n", 1)[1]


async def test_a_run_without_posting_permission_spends_nothing(wired, monkeypatch, out):
    monkeypatch.setenv("ENTER_SEASON", "on")
    async with wired() as (metaculus, s):
        metaculus.add(1, main.settings.SEASON_ID)
        assert not await main.run(main.LiveRun)
        assert not metaculus.forecasts and not s.openrouter.requests
    assert "isn't allowed to post" in problems(out)[0]


@pytest.mark.parametrize("command", ["practice", "test-post"])
async def test_practice_cannot_eat_into_the_season(wired, monkeypatch, command):
    monkeypatch.setenv("ALLOW_POSTING", "on")
    async with wired() as (metaculus, s):
        s.openrouter.usage = 12.5
        with pytest.raises(main.CantStart, match="to keep the rest for the season"):
            if command == "practice":
                monkeypatch.delenv("METACULUS_TOKEN")
                await main.practice("D", None, 2.5)
            else:
                await main.run(main.TestPost)
        assert not s.openrouter.requests and not metaculus.forecasts
