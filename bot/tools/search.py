"""
Web search, and copies of pages that refuse the bot. Exa's free monthly credit pays for it.

Tavily's free plan is the backup for both. It needs a TAVILY_API_KEY secret, and it's only
asked when Exa can't answer. Neither service has a payment card, so neither can ever
charge money.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import aiohttp

from bot import settings
from bot.tools.web import on_blocked_site, refuse_blocked_site

logger = logging.getLogger(__name__)

EXA_URL = "https://api.exa.ai"
TAVILY_URL = "https://api.tavily.com"
RESULTS = 7
EXCERPT_CHARACTERS = 800
PAGE_CHARACTERS = 60_000
SITES = {"Exa": "exa.ai", "Tavily": "tavily.com"}


class SearchError(Exception):
    """Search didn't work. The message is safe to show the model."""


class SearchSpent(SearchError):
    """The free credit is used up, or the key isn't accepted."""


class NoCopy(SearchError):
    """The service works, but it has no copy of this page."""


@dataclass
class Result:
    title: str
    url: str
    text: str
    published: str | None = None


@dataclass
class SearchUsage:
    searches: int = 0
    pages: int = 0
    free_credit_used: float = 0.0  # Exa's, in dollars
    backup_answers: int = 0  # searches and pages that came from Tavily
    problems: Counter = field(default_factory=Counter)


class Searcher:
    retry_waits = (1.5, 4.0)

    def __init__(
        self,
        session: aiohttp.ClientSession,
        exa_key: str | None,
        tavily_key: str | None = None,
        exa_url: str = EXA_URL,
        tavily_url: str = TAVILY_URL,
    ):
        self._session = session
        self._exa_key = exa_key
        self._tavily_key = tavily_key
        self._exa_url = exa_url.rstrip("/")
        self._tavily_url = tavily_url.rstrip("/")
        self._spent: dict[str, str] = {}  # services that are no use for the rest of this run
        self._at_once = asyncio.Semaphore(4)
        self.usage = SearchUsage()

    @property
    def has_backup(self) -> bool:
        return bool(self._tavily_key)

    @property
    def trouble(self) -> str | None:
        """What the owner should know, or None if search is fine."""
        have = {"Exa": self._exa_key, "Tavily": self._tavily_key}
        names = [name for name, key in have.items() if key]
        works = any(name not in self._spent for name in names)
        without = "forecasts go out without web search"
        for name in names:
            if "accepted" in self._spent.get(name, ""):
                return (
                    f"{name} doesn't accept the {name.upper()}_API_KEY secret, so "
                    f"{'there is less free search to go round' if works else without}. Copy the "
                    f"key from {SITES[name]} again and update the secret."
                )
        if works or not names:
            return None
        advice = "" if self._tavily_key else (
            " A free Tavily key, saved as the TAVILY_API_KEY secret, fills the gap."
        )  # fmt: skip
        return (
            f"The free search credit at {' and '.join(names)} is used up, so {without} until it "
            f"refills next month.{advice}"
        )

    async def search(
        self,
        query: str,
        *,
        days_back: int | None = None,
        site: str | None = None,
        as_of: datetime | None = None,
    ) -> list[Result]:
        """
        `as_of` is for practice on closed questions: it hides anything published later,
        so the practice run can't simply look up the answer.
        """
        query = " ".join(query.split())[:400]
        if not query:
            raise SearchError("the search was empty")
        return await self._either(
            lambda: self._exa(query, days_back, site, as_of),
            lambda: self._tavily(query, days_back, site, as_of),
        )

    async def saved_copy(self, url: str) -> Result:
        """A search service's copy of a page, for sites that refuse us."""
        copy = await self._either(lambda: self._exa_page(url), lambda: self._tavily_page(url))
        refuse_blocked_site(copy.url)  # they follow redirects by themselves
        return copy

    async def backup_search(self, query: str) -> list[Result]:
        """Only Tavily, so the setup check can test it while Exa works."""
        return await self._tavily(query, None, None, None)

    async def _either(self, exa: Callable[[], Awaitable], tavily: Callable[[], Awaitable]):
        """Ask Exa, then Tavily if the owner added its key."""
        problem = "search isn't set up"
        services = (("Exa", self._exa_key, exa), ("Tavily", self._tavily_key, tavily))
        for name, key, ask in services:
            if not key:
                continue
            if name in self._spent:
                problem = self._spent[name]
                continue
            try:
                found = await ask()
            except NoCopy as error:
                problem = str(error)
                continue
            except SearchError as error:
                problem = str(error)
                if isinstance(error, SearchSpent):
                    self._spent[name] = problem
                self.usage.problems[f"{name}: {problem}"] += 1
                logger.warning("%s failed: %s", name, problem)
                continue
            self.usage.backup_answers += name == "Tavily"
            return found
        raise SearchError(problem)

    async def _exa_page(self, url: str) -> Result:
        body = await self._post(
            f"{self._exa_url}/contents",
            {"urls": [url], "text": {"maxCharacters": PAGE_CHARACTERS}},
            {"x-api-key": self._exa_key},
        )
        self._count(body, pages=1)
        for item in body.get("results") or []:
            if item.get("text"):
                return Result(
                    title=item.get("title") or "",
                    url=item.get("url") or url,
                    text=item["text"],
                    published=(item.get("publishedDate") or "")[:10] or None,
                )
        raise NoCopy("there's no saved copy")

    async def _tavily_page(self, url: str) -> Result:
        body = await self._post(
            f"{self._tavily_url}/extract",
            {"urls": [url], "extract_depth": "basic", "format": "text"},
            {"Authorization": f"Bearer {self._tavily_key}"},
        )
        for item in body.get("results") or []:
            if item.get("raw_content"):
                self.usage.pages += 1
                return Result(
                    title=item.get("title") or "",
                    url=item.get("url") or url,
                    text=item["raw_content"][:PAGE_CHARACTERS],
                )
        raise NoCopy("there's no saved copy")

    async def _exa(self, query, days_back, site, as_of) -> list[Result]:
        request: dict = {
            "query": query,
            "type": "auto",
            "numResults": RESULTS,
            "contents": {"highlights": {"maxCharacters": EXCERPT_CHARACTERS}},
        }
        if site:
            request["includeDomains"] = [site]
        else:
            request["excludeDomains"] = list(settings.BLOCKED_SITES)
        now = as_of or datetime.now().astimezone()
        if days_back:
            request["startPublishedDate"] = (now - timedelta(days=days_back)).strftime(
                "%Y-%m-%dT00:00:00.000Z"
            )
        if as_of:
            request["endPublishedDate"] = as_of.strftime("%Y-%m-%dT00:00:00.000Z")
        body = await self._post(
            f"{self._exa_url}/search", request, {"x-api-key": self._exa_key}
        )
        self._count(body, searches=1)
        found = []
        for item in body.get("results") or []:
            url = item.get("url") or ""
            if not url or on_blocked_site(url):
                continue
            excerpt = " [...] ".join(h.strip() for h in item.get("highlights") or [] if h)
            found.append(
                Result(
                    title=(item.get("title") or "").strip(),
                    url=url,
                    text=(excerpt or item.get("text") or "")[: EXCERPT_CHARACTERS + 100],
                    published=(item.get("publishedDate") or "")[:10] or None,
                )
            )
        return found

    async def _tavily(self, query, days_back, site, as_of) -> list[Result]:
        request: dict = {
            "query": query,
            "search_depth": "basic",
            "max_results": RESULTS,
            "exclude_domains": list(settings.BLOCKED_SITES),
        }
        if site:
            request["include_domains"] = [site]
        now = as_of or datetime.now().astimezone()
        if days_back:
            request["start_date"] = (now - timedelta(days=days_back)).strftime("%Y-%m-%d")
        if as_of:
            request["end_date"] = as_of.strftime("%Y-%m-%d")
        body = await self._post(
            f"{self._tavily_url}/search",
            request,
            {"Authorization": f"Bearer {self._tavily_key}"},
        )
        self.usage.searches += 1
        return [
            Result(
                title=(item.get("title") or "").strip(),
                url=item["url"],
                text=(item.get("content") or "")[:EXCERPT_CHARACTERS],
                published=(item.get("published_date") or "")[:10] or None,
            )
            for item in body.get("results") or []
            if item.get("url") and not on_blocked_site(item["url"])
        ]

    def _count(self, body: dict, searches: int = 0, pages: int = 0) -> None:
        self.usage.searches += searches
        self.usage.pages += pages
        try:
            self.usage.free_credit_used += float((body.get("costDollars") or {}).get("total") or 0)
        except (TypeError, ValueError):
            pass

    async def _post(self, url: str, request: dict, headers: dict) -> dict:
        waits = self.retry_waits
        for attempt in range(len(waits) + 1):
            problem = ""
            try:
                async with (
                    self._at_once,
                    self._session.post(
                        url,
                        json=request,
                        headers=headers,
                        timeout=aiohttp.ClientTimeout(total=40),
                    ) as response,
                ):
                    if response.status == 200:
                        body = await response.json(content_type=None)
                        if isinstance(body, dict):
                            return body
                        problem = "unexpected answer"
                    elif response.status in {401, 402, 432, 433}:
                        raise SearchSpent(
                            "the key wasn't accepted"
                            if response.status == 401
                            else "the free credit is used up"
                        )
                    elif response.status in {400, 403, 404, 422}:
                        raise SearchError(f"the search was refused (error {response.status})")
                    else:
                        problem = f"error {response.status}"
            except (aiohttp.ClientError, TimeoutError, OSError, json.JSONDecodeError) as error:
                problem = f"connection problem ({type(error).__name__})"
            if attempt < len(waits):
                await asyncio.sleep(waits[attempt])
        raise SearchError(problem)
