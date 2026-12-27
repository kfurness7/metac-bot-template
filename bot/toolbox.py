"""
The tools the model can use on one question, and the limits on them.

Nothing here can raise into the main loop. A tool that breaks tells the model so, and
the forecast goes ahead without it.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bot import curves, settings
from bot.answers import Evidence
from bot.question import Question
from bot.tools.data import DataError, DataTool
from bot.tools.markets import MarketTool
from bot.tools.pages import PageReader
from bot.tools.python_box import PythonBox
from bot.tools.search import Result, SearchError, Searcher
from bot.tools.web import WebError

logger = logging.getLogger(__name__)

SEARCH, READ, DATA, MARKETS, PYTHON = (
    "web_search", "read_page", "get_data", "market_prices", "run_python",
)  # fmt: skip
RESEARCH_TOOLS = (SEARCH, READ, DATA, MARKETS)

LIMITS = {
    SEARCH: settings.MAX_SEARCHES,
    READ: settings.MAX_PAGES,
    DATA: settings.MAX_DATA_LOOKUPS,
    MARKETS: settings.MAX_MARKET_LOOKUPS,
    PYTHON: settings.MAX_PYTHON_RUNS,
}


@dataclass
class Services:
    """Shared by every question in a run."""

    searcher: Searcher
    reader: PageReader
    data: DataTool
    markets: MarketTool
    python: PythonBox
    work_dir: Path


def _function(name: str, description: str, fields: dict[str, dict]) -> dict:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        },
    }


def tool_forms(question: Question) -> dict[str, dict]:
    number_help = (
        " Your question's range is in Q. After building a distribution, finish with "
        "save_samples(array), save_cdf(f) or save_percentiles({5: a, 50: b, 95: c}); mix([(0.8, "
        "a), (0.2, b)]) blends several."
        if question.is_number
        else ""
    )
    return {
        SEARCH: _function(
            SEARCH,
            "Search the web. Returns short excerpts marked [S1], [S2]...",
            {
                "query": {"type": "string", "description": "What to look for, in plain words."},
                "days_back": {
                    "type": "integer",
                    "description": "Only results from the last N days. 0 for any time.",
                },
                "site": {
                    "type": "string",
                    "description": "Only this website, like bls.gov. Empty for all.",
                },
            },
        ),
        READ: _function(
            READ,
            "Read a web page or PDF. The original source beats any summary of it.",
            {
                "url": {"type": "string", "description": "A web address, or a marker like S3."},
                "find": {
                    "type": "string",
                    "description": (
                        "Words to jump to on a long page, separated by |. Empty for the start."
                    ),
                },
            },
        ),
        DATA: _function(
            DATA,
            "History of an economic series (FRED) or a market price (Yahoo Finance), with how "
            "far it usually moves over the time left. Also saves it for run_python.",
            {
                "source": {"type": "string", "enum": ["fred", "yahoo"]},
                "id": {
                    "type": "string",
                    "description": "FRED series ID like DGS10, or Yahoo ticker like ^GSPC.",
                },
            },
        ),
        MARKETS: _function(
            MARKETS,
            "Current prices on Polymarket, Kalshi and Manifold for matching markets.",
            {"query": {"type": "string", "description": "A few key words."}},
        ),
        PYTHON: _function(
            PYTHON,
            "Run Python 3 with numpy (np), pandas (pd), scipy.stats (stats) and math. No internet. "
            "Nothing carries over between runs. load(name) gives a saved data series, and "
            "changes(series, days) its past moves." + number_help + " Print what you need.",
            {"code": {"type": "string"}},
        ),
    }


@dataclass
class ToolBox:
    """What one question may use, and has used and found so far. All its tries share one."""

    question: Question
    services: Services
    limits: dict[str, int] = field(default_factory=lambda: dict(LIMITS))
    max_calls: int = settings.MAX_TOOL_CALLS
    cost: float = 0.0  # of the model's replies, in dollars

    def __post_init__(self) -> None:
        self.evidence = Evidence()
        self.used: Counter = Counter()
        self.failed: Counter = Counter()
        self.refused: Counter = Counter()  # asked for, but past a limit
        self.sources: list[Result] = []
        self.record: list[dict] = []  # every call and its answer, for the log
        self._data_dir: Path | None = None
        self._lock = asyncio.Lock()

    @property
    def calls_left(self) -> int:
        return max(0, self.max_calls - sum(self.used.values()))

    async def use(self, name: str, arguments: str | dict) -> str:
        """Run one tool call and return the text the model sees."""
        try:
            given = json.loads(arguments) if isinstance(arguments, str) else arguments
            assert isinstance(given, dict)
        except (json.JSONDecodeError, AssertionError):
            return "Error: the request was cut off or isn't valid. Send it again."
        runners: dict[str, Callable[[dict], Any]] = {
            SEARCH: self._search,
            READ: self._read,
            DATA: self._data,
            MARKETS: self._markets,
            PYTHON: self._python,
        }
        runner = runners.get(name)
        if runner is None:
            return f"Error: there's no tool called {name}."
        if self.calls_left <= 0:
            self.refused[name] += 1
            return "No tool calls left. Hand in your forecast now."
        if self.used[name] >= self.limits.get(name, 0):
            self.refused[name] += 1
            return f"You've used {name} as often as allowed. Work with what you have."
        self.used[name] += 1
        try:
            answer = await runner(given)
        except (SearchError, WebError, DataError) as error:
            self.failed[name] += 1
            answer = f"Didn't work: {error}."
        except Exception as error:  # an add-on must never stop the forecast
            logger.exception("Tool %s broke", name)
            self.failed[name] += 1
            answer = f"Didn't work: {type(error).__name__}. Carry on without it."
        self.record.append({"tool": name, "input": given, "output": answer})
        return answer

    # ------------------------------------------------------------------

    def _mark(self, result: Result) -> str:
        for number, known in enumerate(self.sources, start=1):
            if known.url == result.url:
                return f"S{number}"
        self.sources.append(result)
        return f"S{len(self.sources)}"

    async def _search(self, given: dict) -> str:
        days = int(given.get("days_back") or 0)
        found = await self.services.searcher.search(
            str(given.get("query") or ""),
            days_back=days if days > 0 else None,
            site=str(given.get("site") or "").strip().removeprefix("https://").strip("/") or None,
            as_of=self.question.pretend_now,
        )
        if not found:
            return "No results. Try other words, a longer time window or no site filter."
        return "\n\n".join(
            f"[{self._mark(r)}] {r.title or 'Untitled'} ({r.published or 'no date'}) {r.url}\n"
            f"{r.text.strip()}"
            for r in found
        )

    async def head_start_search(self) -> str:
        """One search made before the model starts. Doesn't count against its limit."""
        words = f"{self.question.title} {self.question.group_option}".strip()
        return await self._search({"query": words, "days_back": 30})

    async def _read(self, given: dict) -> str:
        target = str(given.get("url") or "").strip().strip("[]")
        if target[:1] in "Ss" and target[1:].isdigit():
            number = int(target[1:])
            if not 1 <= number <= len(self.sources):
                return f"Error: there's no source {target}."
            target = self.sources[number - 1].url
        return await self.read(target, str(given.get("find") or "") or None)

    async def read(self, url: str, find: str | None = None, limit: int | None = None) -> str:
        page = await self.services.reader.read(url)
        if all(known.url != page.url for known in self.evidence.pages):
            self.evidence.pages.append(page)
        mark = self._mark(Result(page.title, page.url, "", page.published))
        shown = page.shown(find, limit) if limit else page.shown(find)
        about = ", ".join(p for p in (page.published, page.via) if p and p != "direct")
        return f"[{mark}] {page.title or 'Untitled'}{f' ({about})' if about else ''} {page.url}\n{shown}"

    async def _data(self, given: dict) -> str:
        history = await self.services.data.fetch(
            str(given.get("source") or ""), str(given.get("id") or ""), self.question.pretend_now
        )
        async with self._lock:
            if self._data_dir is None:
                self._data_dir = self.services.work_dir / f"data-{self.question.question_id}"
            await asyncio.to_thread(history.save, self._data_dir)
        self.evidence.histories.append(history)
        return history.summary(self.question.days_to_resolution())

    async def _markets(self, given: dict) -> str:
        if self.question.pretend_now is not None:
            return "Market prices are off in practice, because they'd be from after the question."
        return await self.services.markets.find(str(given.get("query") or ""))

    async def _python(self, given: dict) -> str:
        question = self.question
        about: dict[str, Any] = {"kind": question.kind}
        if question.is_number:
            about |= {
                "grid": curves.grid(question),
                "lower": question.lower,
                "upper": question.upper,
                "units": question.unit,
                "zero_point": question.zero_point,
            }
        if (days := question.days_to_resolution()) is not None:
            about["days_left"] = round(days, 2)
        result = await self.services.python.run(
            str(given.get("code") or ""), about, self._data_dir
        )
        if not result.ok:
            self.failed[PYTHON] += 1
        text = result.text or "(nothing printed)"
        if result.cdf is not None:
            if len(result.cdf) != question.cdf_size or not question.is_number:
                return text + "\nThe saved curve doesn't fit this question, so it wasn't kept."
            self.evidence.saved_curve = result.cdf
            text = text if result.text else ""
            text += f"\nCurve saved. {curves.describe(question, result.cdf)}"
        return text.strip()
