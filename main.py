"""
Starts the bot. GitHub's workflows call this; nobody needs to run it by hand.

    python main.py run        forecast open questions in the contests that are switched on
    python main.py practice   ten closed questions, posts nothing, costs a little
    python main.py check      free check of keys, limits, tools and switches
    python main.py test-post  one real forecast in Metaculus's unscored testing area
    python main.py review     the weekly one-page review

Everything a run writes goes in the folder "out":
    problems.json  what the owner should hear about (safe to show in public)
    summary.md     what the run did (safe to show in public)
    log.enc        every forecast with its research and reasoning (encrypted)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Awaitable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import aiohttp

from bot import github, settings, watchdog
from bot.logbook import Logbook
from bot.metaculus import Metaculus
from bot.openrouter import OpenRouter
from bot.practice.run import PracticeRun
from bot.review import WeeklyReview
from bot.runner import LiveRun, Report, TestPost, public_summary
from bot.setup_check import FIX, SetupCheck, as_page
from bot.toolbox import Services
from bot.tools.data import DataTool
from bot.tools.markets import MarketTool
from bot.tools.pages import PageReader
from bot.tools.python_box import PythonBox
from bot.tools.search import Searcher
from bot.tools.web import Browser

OUT = Path(os.getenv("BOT_OUT", "out"))
MOST_A_PRACTICE_RUN_MAY_SPEND = 2.50


@dataclass
class Parts:
    router: OpenRouter
    services: Services
    session: aiohttp.ClientSession


@asynccontextmanager
async def open_parts() -> AsyncIterator[Parts]:
    """
    Two separate web clients. The one that opens pages from the internet never sees a
    key, and the one that carries keys only ever talks to OpenRouter and Exa.
    """
    with tempfile.TemporaryDirectory(prefix="bot-") as folder:
        async with aiohttp.ClientSession(trust_env=True) as session, Browser() as browser:
            searcher = Searcher(
                session, os.getenv("EXA_API_KEY") or None, os.getenv("TAVILY_API_KEY") or None
            )
            services = Services(
                searcher=searcher,
                reader=PageReader(browser, searcher),
                data=DataTool(browser),
                markets=MarketTool(browser),
                python=PythonBox(),
                work_dir=Path(folder),
            )
            yield Parts(OpenRouter(_key(), session), services, session)


def _key() -> str:
    return os.getenv("OPENROUTER_API_KEY", "").strip()


def _token() -> str | None:
    return os.getenv("METACULUS_TOKEN", "").strip() or None


def write_out(summary: str, problems: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.md").write_text(summary)
    (OUT / "problems.json").write_text(json.dumps(problems, ensure_ascii=False))
    print(summary)
    if page := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(page, "a") as file:
            file.write(summary + "\n")
    github.write_outputs(problems="yes" if problems else "")


class CantStart(Exception):
    """Something the owner has to fix first. The text says what."""


def need(*names: str) -> None:
    missing = [name for name in names if not os.getenv(name, "").strip()]
    if missing:
        raise CantStart(
            f"Missing secret(s): {', '.join(missing)}. Add them on GitHub under Settings > "
            "Secrets and variables > Actions > Secrets."
        )


async def money_for_practice(router: OpenRouter) -> None:
    """Practice belongs before the season. Later on it would eat into the season's money."""
    try:
        used = float((await router.key_info()).get("usage") or 0)
    except Exception as error:
        raise CantStart(
            f"OpenRouter didn't accept the key or didn't answer ({type(error).__name__}). "
            "Nothing was spent."
        ) from None
    if used >= settings.PRACTICE_STOPS_AT:
        raise CantStart(
            f"${used:.2f} of the credit is used already. Practice runs and test posts stop at "
            f"${settings.PRACTICE_STOPS_AT:.0f}, to keep the rest for the season. Nothing was spent."
        )


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


async def run(kind: type[LiveRun]) -> bool:
    switches = settings.read_switches()
    if kind is LiveRun and not switches.anything_on:
        write_out("## Nothing to do\n\nNo contest is switched on.\n", list(switches.problems))
        return not switches.problems
    need("METACULUS_TOKEN", "OPENROUTER_API_KEY", "EXA_API_KEY")
    started = time.monotonic()
    report = Report()
    async with open_parts() as parts:
        if kind is TestPost:
            await money_for_practice(parts.router)
        live = kind(
            switches, parts.router, Metaculus(_token()), parts.services, Logbook(OUT / "log.enc")
        )
        try:
            report = await live.go()
        except Exception as error:
            logging.exception("The run broke")
            report = live.report
            report.problem(f"The run broke off early ({type(error).__name__}).", serious=True)
        minutes = (time.monotonic() - started) / 60
        write_out(public_summary(report, parts.router, minutes), report.problems)
    return not report.serious


async def practice(setup: str, count: int | None, spending_limit: float) -> bool:
    if _token():
        raise CantStart("The practice run must not be given a Metaculus token.")
    need("OPENROUTER_API_KEY", "EXA_API_KEY")
    limit = min(spending_limit, MOST_A_PRACTICE_RUN_MAY_SPEND)
    async with open_parts() as parts:
        await money_for_practice(parts.router)
        trial = PracticeRun(
            parts.router, parts.services, Logbook(OUT / "log.enc"), setup, limit, count
        )
        await trial.go()
        write_out(trial.report(), [])
    return trial.passed


async def check() -> bool:
    async with open_parts() as parts:
        lines = await SetupCheck(
            parts.router, Metaculus(_token()), parts.services, settings.read_switches()
        ).go()
    write_out(as_page(lines), [])
    return all(line.result != FIX for line in lines)


async def review(spend: bool) -> bool:
    need("METACULUS_TOKEN")
    async with aiohttp.ClientSession(trust_env=True) as session:
        weekly = WeeklyReview(
            OpenRouter(_key(), session), _token(), Path(os.getenv("BOT_LOGS", "logs")), spend, out=OUT
        )
        page = await weekly.go()
    write_out(page, weekly.problems)
    return True


async def finish(job: Awaitable[bool]) -> bool:
    """
    Do the job, then leave. Python waits for every thread before it ends, so one stuck on a
    strange page would keep the run alive, and new runs would wait behind it.
    """
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(32))
    try:
        return await job
    finally:
        watchdog.limit(watchdog.LAST_STEPS)


def main() -> None:
    parser = argparse.ArgumentParser(description="The forecasting bot")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run")
    trial = commands.add_parser("practice")
    trial.add_argument("--setup", choices=["C", "D"], default="D")
    trial.add_argument("--questions", type=int, default=None)
    trial.add_argument("--spend", type=float, default=MOST_A_PRACTICE_RUN_MAY_SPEND)
    commands.add_parser("check")
    commands.add_parser("test-post")
    weekly = commands.add_parser("review")
    weekly.add_argument("--no-ai", action="store_true", help="numbers only, costs nothing")
    given = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    for name in ("forecasting_tools", "httpx", "urllib3", "yfinance", "trafilatura"):
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.getLogger("pypdf").setLevel(logging.ERROR)  # it warns about every unusual font

    if given.command == "run":
        job = run(LiveRun)
    elif given.command == "test-post":
        job = run(TestPost)
    elif given.command == "practice":
        job = practice(given.setup, given.questions, given.spend)
    elif given.command == "check":
        job = check()
    else:
        job = review(not given.no_ai)
    try:
        good = asyncio.run(finish(job))
    except CantStart as reason:
        write_out(f"## Didn't start\n\n{reason}\n", [str(reason)])
        good = False
    # A contest run passes its problems to the alert job, which tells the owner once. If it
    # failed as well, GitHub would send another email every 15 minutes.
    sys.exit(0 if good or given.command == "run" else 1)


if __name__ == "__main__":
    main()
