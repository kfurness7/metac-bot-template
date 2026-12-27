from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

from bot import clock
from bot.openrouter import OpenRouter
from bot.practice.run import load_questions
from bot.question import Question
from bot.toolbox import Services
from bot.tools.data import DataTool
from bot.tools.markets import MarketTool
from bot.tools.pages import PageReader
from bot.tools.search import Searcher
from tests.pretend import (
    PretendBox,
    PretendBrowser,
    PretendExa,
    PretendOpenRouter,
    PretendTavily,
)
from tests.pretend_github import PretendGitHub

DAILY = "observation_date,X\n" + "\n".join(
    f"{(datetime(2024, 1, 1) + timedelta(days=n)).date()},{100 + (n % 23) - (n % 7) * 1.5:.2f}"
    for n in range(1000)
)


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    """Tests must never be able to spend money or post, even on a machine with keys."""
    for name in ("OPENROUTER_API_KEY", "METACULUS_TOKEN", "EXA_API_KEY", "TAVILY_API_KEY",
                 "ALLOW_POSTING", "ENTER_SEASON", "ENTER_MINIBENCH", "BOT_SETUP",
                 "AI_CREDIT_USD", "GITHUB_TOKEN", "GITHUB_REPOSITORY", "GITHUB_EVENT_NAME",
                 "GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY"):  # fmt: skip
        monkeypatch.delenv(name, raising=False)
    for name in ("NO_PROXY", "no_proxy"):  # the pretend services all run on this machine
        monkeypatch.setenv(name, "127.0.0.1,localhost")


@pytest.fixture(autouse=True)
def no_watchdog(monkeypatch):
    """The real one would end the whole test run."""
    monkeypatch.setattr("bot.watchdog.limit", lambda seconds: None)


@pytest.fixture(autouse=True)
def no_real_yahoo(monkeypatch):
    """The Yahoo package goes to the internet by itself, so it gets a stand-in."""

    def closes(name: str, as_of: datetime | None) -> list:
        if name == "NOPE":
            return []
        end = (as_of or datetime.now(timezone.utc)).date()
        return [(end - timedelta(days=n), 5000.0 + (n % 17) * 9) for n in range(600, -1, -1)]

    monkeypatch.setattr("bot.tools.data._yahoo_closes", closes)


@pytest.fixture
def github(monkeypatch) -> Iterator[PretendGitHub]:
    fake = PretendGitHub()
    monkeypatch.setenv("GITHUB_API_URL", f"http://127.0.0.1:{fake.api.server_port}")
    monkeypatch.setenv("GITHUB_REPOSITORY", "sam/forecast-bot")
    monkeypatch.setenv("GITHUB_TOKEN", "pretend")
    yield fake
    fake.close()


class FakeClock:
    """Time that jumps forward when the bot waits, so hour-long waits take no time."""

    def __init__(self) -> None:
        self.ahead = timedelta(0)
        self.waits: list[float] = []

    def now(self) -> datetime:
        return datetime.now(timezone.utc) + self.ahead

    async def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.ahead += timedelta(seconds=seconds)
        await asyncio.sleep(0)


@pytest.fixture
def fake_clock(monkeypatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr(clock, "utc_now", fake.now)
    return fake


@pytest.fixture
def questions(fake_clock) -> dict[str, Question]:
    """One practice question of each kind, plus all of them under 'all'."""
    return {q.kind: q for q in reversed(load_questions())}


@dataclass
class Stage:
    """The bot's working parts, wired to pretend services."""

    openrouter: PretendOpenRouter
    router: OpenRouter
    exa: PretendExa
    tavily: PretendTavily
    browser: PretendBrowser
    box: PretendBox
    services: Services
    session: aiohttp.ClientSession


@pytest.fixture
def stage(tmp_path, fake_clock) -> Callable:
    @asynccontextmanager
    async def build(script: Callable, pages: dict | None = None, exa: bool = True,
                    tavily: bool = False) -> AsyncIterator[Stage]:  # fmt: skip
        fake_openrouter, fake_exa, fake_tavily = PretendOpenRouter(script), PretendExa(), PretendTavily()
        page = "<html><title>Official page</title><body><p>" + "Plain facts here. " * 60 + "</p></body></html>"
        browser = PretendBrowser(
            pages if pages is not None else {"https://fred.stlouisfed.org/graph/": DAILY, "https://": page}
        )
        box = PretendBox()
        async with (
            TestServer(fake_openrouter.app()) as model_server,
            TestServer(fake_exa.app()) as exa_server,
            TestServer(fake_tavily.app()) as tavily_server,
            aiohttp.ClientSession() as session,
        ):
            router = OpenRouter(
                "test-key", session, str(model_server.make_url("/api/v1")), sleep=fake_clock.sleep
            )
            searcher = Searcher(
                session, "exa-key" if exa else None, "tavily-key" if tavily else None,
                str(exa_server.make_url("")), str(tavily_server.make_url("")),
            )  # fmt: skip
            searcher.retry_waits = (0, 0)
            services = Services(
                searcher=searcher,
                reader=PageReader(browser, searcher),  # type: ignore[arg-type]
                data=DataTool(browser),  # type: ignore[arg-type]
                markets=MarketTool(browser),  # type: ignore[arg-type]
                python=box,  # type: ignore[arg-type]
                work_dir=tmp_path / "work",
            )
            yield Stage(fake_openrouter, router, fake_exa, fake_tavily, browser, box, services, session)

    return build

