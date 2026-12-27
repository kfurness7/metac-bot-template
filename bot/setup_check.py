"""
A free check of the whole setup. It asks no AI model anything and posts nothing.

Every line says whether something works and, if not, what to do about it.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import timedelta

from bot import clock, github, settings
from bot.metaculus import Metaculus
from bot.openrouter import BadKey, OpenRouter
from bot.settings import Switches
from bot.toolbox import Services

OK, LOOK, FIX = "OK", "Worth a look", "**Fix this**"
AUTOMATIC = ("run_bot_on_tournament.yaml", "review_bot.yaml")  # these start by themselves

ANY_NEWS = "Federal Reserve interest rate decision"
BREAK_OUT = """
import os, socket
found = []
for host in ("1.1.1.1", "169.254.169.254", "168.63.129.16", "172.17.0.1"):
    try:
        socket.create_connection((host, 80), timeout=2); found.append("reached " + host)
    except OSError:
        pass
try:
    socket.gethostbyname("example.com"); found.append("looked up a name")
except OSError:
    pass
words = ("KEY", "TOKEN", "SECRET", "PASS")
if any(value and any(w in name.upper() for w in words) for name, value in os.environ.items()):
    found.append("saw a key")
if os.getuid() == 0: found.append("is an administrator")
try:
    open("/escape", "w"); found.append("wrote to the disk")
except OSError:
    pass
print("LOCKED" if not found else "OPEN: " + ", ".join(found))
"""


@dataclass
class Line:
    what: str
    result: str
    detail: str


class SetupCheck:
    def __init__(
        self, router: OpenRouter, metaculus: Metaculus, services: Services, switches: Switches
    ):
        self.router = router
        self.metaculus = metaculus
        self.services = services
        self.switches = switches

    async def go(self) -> list[Line]:
        checks: list[tuple[str, Callable[[], Awaitable[Line]]]] = [
            ("Secrets", self._secrets),
            ("Metaculus token", self._metaculus),
            ("Season page", self._season),
            ("OpenRouter key and limit", self._key),
            ("Half-price flex tier", self._flex),
            ("Web search (Exa)", self._search),
            ("Backup search (Tavily)", self._backup_search),
            ("Reading a web page", self._page),
            ("FRED data", self._fred),
            ("Yahoo Finance data", self._yahoo),
            ("Prediction markets", self._markets),
            ("Locked Python box", self._box),
            ("Alerts (GitHub Issues)", self._issues),
            ("Automatic runs", self._workflows),
            ("Contest switches", self._switches),
        ]

        async def one(name: str, check: Callable[[], Awaitable[Line]]) -> Line:
            try:
                async with asyncio.timeout(400):
                    return await check()
            except Exception as error:
                return Line(name, FIX, f"{type(error).__name__}: {str(error)[:200]}")

        return list(await asyncio.gather(*(one(name, check) for name, check in checks)))

    # ------------------------------------------------------------------

    async def _secrets(self) -> Line:
        needed = ("METACULUS_TOKEN", "OPENROUTER_API_KEY", "EXA_API_KEY")
        missing = [name for name in needed if not os.getenv(name)]
        if missing:
            return Line("Secrets", FIX, f"Missing: {', '.join(missing)}. Add them under Settings > "
                        "Secrets and variables > Actions > Secrets.")  # fmt: skip
        return Line("Secrets", OK, "All three are there")

    async def _metaculus(self) -> Line:
        await self.metaculus.our_id()
        return Line("Metaculus token", OK, "Metaculus accepts it")

    async def _season(self) -> Line:
        """The first questions could come early, and a missed question scores zero."""
        found = await self.metaculus.questions(settings.SEASON_ID, [])
        now, when = clock.utc_now(), "%B %-d at %H:%M UTC"
        ahead = [q.open_time for q in found if q.open_time and q.open_time > now]
        open_now = [
            q for q in found
            if q.is_open and q.open_time not in ahead and q.time_left() > timedelta(0)
        ]  # fmt: skip
        text = f"{settings.SEASON_NAME}: {len(found)} question(s) visible, {len(open_now)} open now."
        if closing := [q.close_time for q in open_now if q.close_time]:
            text += f" The first of those closes {min(closing):{when}}."
        if ahead:
            text += f" The next one opens {min(ahead):{when}}."
        if open_now and not self.switches.season_on:
            text += " The season is switched off, so the bot isn't answering."
            return Line("Season page", LOOK, text)
        return Line("Season page", OK, text)

    async def _key(self) -> Line:
        name = "OpenRouter key and limit"
        try:
            info = await self.router.key_info()
        except BadKey:
            return Line(name, FIX, "OpenRouter doesn't accept the key. Make a new one and "
                        "update the OPENROUTER_API_KEY secret.")  # fmt: skip
        limit, spent = info.get("limit"), float(info.get("usage") or 0)
        if limit is None:
            return Line(name, FIX, "The key has no spending limit. On OpenRouter, edit the key and "
                        "set its credit limit to $47, with no reset.")  # fmt: skip
        if info.get("limit_reset"):
            return Line(name, FIX, f"The limit starts over {info['limit_reset']}. Edit the key and "
                        "choose no reset, so the limit covers the whole season.")  # fmt: skip
        if float(limit) > settings.HARD_LIMIT:
            return Line(name, FIX, f"The limit is ${float(limit):.2f}. Lower it to $47.")
        if info.get("is_free_tier"):  # true until the account has paid for credit once
            return Line(name, LOOK, "The key and its limit are fine. No credit has been bought yet, "
                        "and the practice run will need some.")  # fmt: skip
        left = float(info.get("limit_remaining") or 0)
        return Line(name, OK, f"Limit ${float(limit):.2f}, spent ${spent:.2f}, left ${left:.2f}")

    async def _flex(self) -> Line:
        found = await self.router.flex_listing()
        if found is None:
            return Line("Half-price flex tier", LOOK, "Not offered at the agreed price right now. "
                        "The bot will use its backup setup (C).")  # fmt: skip
        return Line("Half-price flex tier", OK, f"${found['input']:g} in and ${found['output']:g} "
                    f"out per million tokens, up {found['uptime_1d']} of the last day")  # fmt: skip

    async def _search(self) -> Line:
        name, searcher = "Web search (Exa)", self.services.searcher
        found = await searcher.search(ANY_NEWS, days_back=30)
        if searcher.usage.backup_answers:
            return Line(name, FIX, f"Only the backup answered. {', '.join(searcher.usage.problems)}")
        return Line(name, OK if found else LOOK, f"{len(found)} results, using "
                    f"${searcher.usage.free_credit_used:.3f} of the free credit")  # fmt: skip

    async def _backup_search(self) -> Line:
        name = "Backup search (Tavily)"
        if not self.services.searcher.has_backup:
            return Line(name, LOOK, "Not set up. It's free, needs no card, and takes over if Exa's "
                        "free credit runs out in a busy month. Step 2 in README.md says how.")  # fmt: skip
        found = await self.services.searcher.backup_search(ANY_NEWS)
        return Line(name, OK if found else LOOK, f"{len(found)} results")

    async def _page(self) -> Line:
        page = await self.services.reader.read("https://www.federalreserve.gov/newsevents.htm")
        return Line("Reading a web page", OK, f"Read {len(page.text):,} characters ({page.via})")

    async def _fred(self) -> Line:
        history = await self.services.data.fetch("fred", "DGS10")
        return Line("FRED data", OK, f"Latest 10-year Treasury yield is from {history.dates[-1]}")

    async def _yahoo(self) -> Line:
        try:
            history = await self.services.data.fetch("yahoo", "^GSPC")
        except Exception as error:
            return Line("Yahoo Finance data", LOOK, f"{error}. The bot works without it.")
        return Line("Yahoo Finance data", OK, f"Latest S&P 500 close is from {history.dates[-1]}")

    async def _markets(self) -> Line:
        text = await self.services.markets.find("Federal Reserve interest rate")
        silent = text.rsplit("(No answer from:", 1)[1].strip(" .)") if "(No answer from:" in text else ""
        if silent:
            return Line("Prediction markets", LOOK, f"No answer from {silent}. The bot works without them.")
        return Line("Prediction markets", OK, "All three sites answered")

    async def _box(self) -> Line:
        result = await self.services.python.run(BREAK_OUT)
        if result.text.strip() == "LOCKED":
            return Line("Locked Python box", OK, "It works. No internet, no keys, no disk access")
        if not result.ok:
            return Line("Locked Python box", FIX, f"It didn't run: {result.text[:200]}")
        return Line("Locked Python box", FIX, f"It isn't locked properly: {result.text[:200]}")

    async def _issues(self) -> Line:
        name = "Alerts (GitHub Issues)"
        if not os.getenv("GITHUB_REPOSITORY") or not os.getenv("GITHUB_TOKEN"):
            return Line(name, LOOK, "Can only be checked on GitHub")
        info = await asyncio.to_thread(github.call, "GET", "")
        if info.get("has_issues"):
            return Line(name, OK, "Issues are on, so alerts will reach you by email")
        return Line(name, FIX, "Issues are off. Turn them on under Settings > General > Features.")

    async def _workflows(self) -> Line:
        """GitHub switches timed workflows off in every fork until the owner turns them on."""
        name = "Automatic runs"
        if not os.getenv("GITHUB_REPOSITORY") or not os.getenv("GITHUB_TOKEN"):
            return Line(name, LOOK, "Can only be checked on GitHub")
        found = await asyncio.to_thread(github.call, "GET", "/actions/workflows?per_page=100")
        ours = {w["path"].rsplit("/", 1)[-1]: w for w in found["workflows"]}
        off = [ours[file]["name"] for file in AUTOMATIC if ours[file]["state"] != "active"]
        if off:
            return Line(name, FIX, f"Switched off: {' and '.join(off)}. Open the Actions tab, click "
                        "the name on the left and press Enable workflow.")  # fmt: skip
        return Line(name, OK, "Forecasting and the weekly review can start by themselves")

    async def _switches(self) -> Line:
        on = []
        if self.switches.season_on:
            on.append(settings.SEASON_NAME)
        if self.switches.minibench_window():
            on.append(f"the MiniBench round starting {self.switches.minibench_round}")
        text = f"On: {' and '.join(on)}." if on else "Everything is off, so nothing will be posted."
        text += f" Setup {self.switches.setup}."
        if self.switches.problems:
            return Line("Contest switches", FIX, " ".join(self.switches.problems))
        return Line("Contest switches", OK, text)


def as_page(lines: list[Line]) -> str:
    bad = sum(line.result == FIX for line in lines)
    verdict = "Everything that matters works." if not bad else f"{bad} thing(s) to fix."
    table = "\n".join(f"| {l.what} | {l.result} | {l.detail.replace('|', '/')} |" for l in lines)
    return (
        f"# Setup check\n\n**{verdict}** This check is free. It asked no AI model anything and "
        f"posted nothing.\n\n| What | Result | Detail |\n|---|---|---|\n{table}\n"
    )
