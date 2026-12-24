"""
Web search. Exa's free monthly credit pays for it.

Tavily's free plan is built in but asleep: it's only used if the owner adds a
TAVILY_API_KEY secret, and then only when Exa can't answer. Neither service has a
payment card, so neither can ever charge money.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import aiohttp

from bot import settings
from bot.tools.web import on_blocked_site

logger = logging.getLogger(__name__)

EXA_URL = "https://api.exa.ai"
TAVILY_URL = "https://api.tavily.com"
RESULTS = 7
EXCERPT_CHARACTERS = 800


class SearchError(Exception):
    """Search didn't work. The message is safe to show the model."""


class SearchSpent(SearchError):
    """The free credit is used up, or the key isn't accepted."""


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
    free_credit_used: float = 0.0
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
        self._exa_spent = False
        self._exa_problem = ""
        self._at_once = asyncio.Semaphore(4)
        self.usage = SearchUsage()

    @property
    def trouble(self) -> str | None:
        """What the owner should know, or None if search is fine."""
        if not self._exa_spent or self._tavily_key:
            return None
        if "accepted" in self._exa_problem:
            return (
                "Exa doesn't accept the EXA_API_KEY secret, so forecasts go out without web "
                "search. Copy the key from exa.ai again and update the secret."
            )
        return (
            "Exa's free search credit is used up, so forecasts go out without web search until it "
            "refills next month. A free Tavily key, saved as the TAVILY_API_KEY secret, fills the "
            "gap."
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
        problem = "search isn't set up"
        if self._exa_key and not self._exa_spent:
            try:
                return await self._exa(query, days_back, site, as_of)
            except SearchSpent as error:
                self._exa_spent = True
                problem = self._exa_problem = str(error)
            except SearchError as error:
                problem = str(error)
            self.usage.problems[f"Exa: {problem}"] += 1
            logger.warning("Exa search failed: %s", problem)
        if self._tavily_key:
            try:
                return await self._tavily(query, days_back, site, as_of)
            except SearchError as error:
                problem = str(error)
                self.usage.problems[f"Tavily: {problem}"] += 1
        raise SearchError(problem)

    async def saved_copy(self, url: str) -> Result:
        """Exa's saved copy of a page, for sites that refuse us."""
        if not self._exa_key or self._exa_spent:
            raise SearchError("saved copies aren't available")
        body = await self._post(
            f"{self._exa_url}/contents",
            {"urls": [url], "text": {"maxCharacters": 60_000}},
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
        raise SearchError("there's no saved copy")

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
