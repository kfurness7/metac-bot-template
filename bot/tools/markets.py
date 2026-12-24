"""
Free prediction-market prices from Polymarket, Kalshi and Manifold (play money).

Which fields to trust, and the traps (an untraded Polymarket outcome shows as exactly
50%), were learned from No-Stream's MIT-licensed nostreambot-metaculus-bot.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone

from bot.tools.web import Browser, WebError

logger = logging.getLogger(__name__)

POLYMARKET_URL = "https://gamma-api.polymarket.com/public-search"
KALSHI_URL = "https://api.elections.kalshi.com/trade-api/v2/events"
MANIFOLD_URL = "https://api.manifold.markets/v0"

EVENTS_PER_SITE = 3
OUTCOMES_PER_EVENT = 8
KALSHI_PAGES = 40
WIDE_SPREAD = 0.15

_COMMON = set(
    "the a an of in on at to for by will be is are was were and or before after between "
    "from with than more less least most what which who how many much when does do did "
    "any this that its it as not no yes end begin start 2026 2027 january february march "
    "april may june july august september october november december".split()
)


@dataclass
class Outcome:
    name: str
    price: float | None
    note: str = ""


@dataclass
class Market:
    site: str
    title: str
    closes: str
    outcomes: list[Outcome]
    volume: float | None = None

    def line(self) -> str:
        priced = [o for o in self.outcomes if o.price is not None]
        shown = "; ".join(
            f"{o.name}: {o.price:.1%}{f' ({o.note})' if o.note else ''}"
            for o in sorted(priced, key=lambda o: -(o.price or 0))[:OUTCOMES_PER_EVENT]
        )
        extra = f", volume {self.volume:,.0f}" if self.volume else ""
        return f"- {self.site}: {self.title} (closes {self.closes or 'unknown'}{extra}). {shown}"


def words(text: str) -> set[str]:
    found = re.findall(r"[a-z0-9][a-z0-9.$%-]*", text.lower())
    return {w.strip(".-") for w in found} - _COMMON - {""}


def _number(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _day(value: object) -> str:
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(value / 1000, timezone.utc).date().isoformat()
        except (OverflowError, OSError, ValueError):
            return ""
    return str(value or "")[:10]


class MarketTool:
    def __init__(self, browser: Browser):
        self._browser = browser
        self._kalshi_events: asyncio.Task[list[dict]] | None = None

    async def _json(self, url: str, params: dict, timeout: float = 20) -> dict | list:
        page = await self._browser.get(url, params=params, timeout=timeout)
        return json.loads(page.body)

    async def find(self, query: str) -> str:
        """Matching markets from every site that answers, as text for the model."""
        query = " ".join(query.split())[:200]
        sites = {
            "Polymarket": self._polymarket(query),
            "Kalshi": self._kalshi(query),
            "Manifold (play money)": self._manifold(query),
        }
        answers = await asyncio.gather(
            *(asyncio.wait_for(job, 60) for job in sites.values()), return_exceptions=True
        )
        lines, silent = [], []
        for site, answer in zip(sites, answers):
            if isinstance(answer, BaseException):
                logger.info("%s didn't answer: %s", site, type(answer).__name__)
                silent.append(site)
                continue
            lines += [m.line() for m in answer if any(o.price is not None for o in m.outcomes)]
        if not lines:
            text = "No matching markets found."
        else:
            text = (
                "Possible matches. Use a price only if the market's event, threshold and date "
                "really match this question.\n" + "\n".join(lines)
            )
        if silent:
            text += f"\n(No answer from: {', '.join(silent)}.)"
        return text[:3500]

    # ------------------------------------------------------------------

    async def _polymarket(self, query: str) -> list[Market]:
        body = await self._json(
            POLYMARKET_URL,
            {"q": query, "limit_per_type": 8, "events_status": "active"},
        )
        events = body.get("events") if isinstance(body, dict) else None
        wanted, found = words(query), []
        for event in events or []:
            if event.get("closed"):
                continue
            outcomes = []
            for market in event.get("markets") or []:
                if market.get("closed"):
                    continue
                name = market.get("groupItemTitle") or market.get("question") or "Yes"
                outcomes.append(Outcome(str(name)[:90], self._polymarket_price(market)))
            title = str(event.get("title") or "")
            found.append(
                (
                    len(wanted & words(title)),
                    Market(
                        "Polymarket", title[:160], _day(event.get("endDate")), outcomes,
                        _number(event.get("volume")),
                    ),
                )
            )  # fmt: skip
        found.sort(key=lambda pair: -pair[0])
        return [market for score, market in found if score][:EVENTS_PER_SITE]

    @staticmethod
    def _polymarket_price(market: dict) -> float | None:
        try:
            price = _number(json.loads(market.get("outcomePrices") or "[]")[0])
        except (ValueError, IndexError, TypeError):
            return None
        if price is None:
            return None
        traded = _number(market.get("volumeNum")) or _number(market.get("volume")) or 0
        if traded > 0:
            return price
        bid, ask = _number(market.get("bestBid")), _number(market.get("bestAsk"))
        if price == 0.5 or bid is None or ask is None or ask - bid > WIDE_SPREAD:
            return None  # nobody has traded it, so this isn't a real price
        return price

    # ------------------------------------------------------------------

    async def _kalshi(self, query: str) -> list[Market]:
        if self._kalshi_events is None or (
            self._kalshi_events.done() and self._kalshi_events.exception()
        ):
            self._kalshi_events = asyncio.create_task(self._list_kalshi())
        events = await asyncio.shield(self._kalshi_events)
        wanted = words(query)
        titles = [words(f"{e.get('title', '')} {e.get('sub_title', '')}") for e in events]
        rarity = Counter(word for title in titles for word in title)
        scores = []
        for event, title in zip(events, titles):
            shared = wanted & title
            if len(shared) >= 2 or (shared and len(wanted) <= 2):
                scores.append((sum(math.log(len(events) / rarity[w] + 1) for w in shared), event))
        scores.sort(key=lambda pair: -pair[0])
        best = [event for _, event in scores[:EVENTS_PER_SITE]]
        details = await asyncio.gather(
            *(
                self._json(f"{KALSHI_URL}/{e['event_ticker']}", {"with_nested_markets": "true"})
                for e in best
            ),
            return_exceptions=True,
        )
        return [self._kalshi_market(d) for d in details if isinstance(d, dict)]

    async def _list_kalshi(self) -> list[dict]:
        """Kalshi has no text search, so list every open event once per run."""
        events: list[dict] = []
        cursor = ""
        for _ in range(KALSHI_PAGES):
            params = {"status": "open", "limit": 200}
            if cursor:
                params["cursor"] = cursor
            try:
                body = await self._json(KALSHI_URL, params)
            except (WebError, json.JSONDecodeError):
                if events:
                    break
                raise
            assert isinstance(body, dict)
            events += [e for e in body.get("events") or [] if e.get("event_ticker")]
            cursor = body.get("cursor") or ""
            if not cursor:
                break
            await asyncio.sleep(0.1)
        return events

    @staticmethod
    def _kalshi_market(body: dict) -> Market:
        event = body.get("event") or {}
        markets = [
            market
            for market in event.get("markets") or body.get("markets") or []
            if str(market.get("status")).lower() in {"active", "open"}
        ]
        days = sorted({_day(market.get("close_time")) for market in markets} - {""})
        outcomes = []
        for market in markets:
            bid = _number(market.get("yes_bid_dollars"))
            ask = _number(market.get("yes_ask_dollars"))
            last = _number(market.get("last_price_dollars"))
            volume = _number(market.get("volume_fp")) or 0
            price, note = None, ""
            if bid is not None and ask is not None and 0 < ask - bid <= WIDE_SPREAD and ask < 1.01:
                price = (bid + ask) / 2
            elif last and volume > 0:
                price, note = last, "last trade, wide spread"
            if len(days) > 1:  # outcomes like "before March" and "before June" close apart
                note = ", ".join(p for p in (note, f"closes {_day(market.get('close_time'))}") if p)
            name = market.get("yes_sub_title") or market.get("ticker") or "Yes"
            outcomes.append(Outcome(str(name)[:90], price, note))
        title = f"{event.get('title') or ''} {event.get('sub_title') or ''}".strip()
        closes = days[0] if len(days) == 1 else "on different dates" if days else ""
        return Market("Kalshi", title[:160], closes, outcomes)

    # ------------------------------------------------------------------

    async def _manifold(self, query: str) -> list[Market]:
        body = await self._json(
            f"{MANIFOLD_URL}/search-markets",
            {"term": query, "filter": "open", "contractType": "ALL", "limit": 8},
        )
        wanted, found = words(query), []
        for market in body if isinstance(body, list) else []:
            score = len(wanted & words(str(market.get("question") or "")))
            if score and not market.get("isResolved"):
                found.append((score, market))
        found.sort(key=lambda pair: -pair[0])
        return list(
            await asyncio.gather(*(self._manifold_market(m) for _, m in found[:EVENTS_PER_SITE]))
        )

    async def _manifold_market(self, market: dict) -> Market:
        outcomes = []
        if market.get("outcomeType") == "BINARY":
            outcomes = [Outcome("Yes", _number(market.get("probability")))]
        elif market.get("id"):
            try:
                detail = await self._json(f"{MANIFOLD_URL}/market/{market['id']}", {})
            except (WebError, json.JSONDecodeError):
                detail = {}
            for answer in (detail.get("answers") if isinstance(detail, dict) else None) or []:
                if not answer.get("resolution"):
                    outcomes.append(
                        Outcome(str(answer.get("text"))[:90], _number(answer.get("probability")))
                    )
        people = _number(market.get("uniqueBettorCount"))
        title = str(market.get("question") or "")[:160]
        if people:
            title += f" [{people:.0f} traders]"
        return Market("Manifold (play money)", title, _day(market.get("closeTime")), outcomes)
