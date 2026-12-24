"""Market prices: the layouts of all three sites, and the prices that aren't real prices."""

from __future__ import annotations

import json

from bot.tools.markets import MarketTool
from bot.tools.web import Page, WebError


def kalshi(name: str, closes: str, bid: str, ask: str, last: str = "0.0000", volume: str = "0.00",
           status: str = "active") -> dict:  # fmt: skip
    return {"ticker": name, "yes_sub_title": name, "status": status, "close_time": f"{closes}T15:00:00Z",
            "yes_bid_dollars": bid, "yes_ask_dollars": ask, "last_price_dollars": last,
            "volume_fp": volume}  # fmt: skip


KALSHI = [
    {"event_ticker": "RATE", "title": "Fed rate decision in March", "sub_title": "",
     "markets": [kalshi("Hold", "2027-03-17", "0.6000", "0.6400"),
                 kalshi("Cut", "2027-03-17", "0.0500", "0.9000", "0.3300", "500.00"),
                 kalshi("Hike", "2027-03-17", "0.0100", "0.9900"),
                 kalshi("Old", "2027-03-17", "0.5000", "0.5200", status="settled")]},
    {"event_ticker": "LAUNCH", "title": "Rocket launch date", "sub_title": "",
     "markets": [kalshi("Before March", "2027-03-01", "0.2000", "0.2200"),
                 kalshi("Before June", "2027-06-01", "0.7000", "0.7200")]},
]  # fmt: skip
POLYMARKET = [
    {"title": "Fed rate decision in March?", "endDate": "2027-03-17T00:00:00Z", "volume": 90000, "markets": [
        {"groupItemTitle": "No change", "outcomePrices": '["0.62", "0.38"]', "volumeNum": 80000},
        {"groupItemTitle": "50 bps cut", "outcomePrices": '["0.5", "0.5"]', "volumeNum": 0,
         "bestBid": 0.001, "bestAsk": 0.999},
        {"groupItemTitle": "Closed one", "outcomePrices": '["0.9", "0.1"]', "volumeNum": 9, "closed": True}]},
    {"title": "Fed rate in 2020", "closed": True, "markets": []},
]  # fmt: skip
MANIFOLD = [
    {"id": "yes", "question": "Will the Fed cut its rate in March?", "outcomeType": "BINARY",
     "probability": 0.31, "closeTime": 1805241600000, "uniqueBettorCount": 12},
    {"id": "scale", "question": "What will the Fed rate be in March?", "outcomeType": "PSEUDO_NUMERIC",
     "probability": 0.77, "closeTime": 1805241600000},
    {"id": "many", "question": "Fed rate decision in March", "outcomeType": "MULTIPLE_CHOICE",
     "closeTime": 1805241600000},
]  # fmt: skip


class Sites:
    def __init__(self, down: str = "") -> None:
        self.down = down

    async def get(self, url: str, params=None, timeout: float = 0) -> Page:
        if self.down and self.down in url:
            raise WebError("the site answered with error 503")
        if "polymarket" in url:
            body: object = {"events": POLYMARKET}
        elif "kalshi" in url:
            chosen = [e for e in KALSHI if url.endswith("/" + e["event_ticker"])]
            body = {"event": chosen[0]} if chosen else {"events": KALSHI, "cursor": ""}
        elif "/market/" in url:
            answers = [{"text": "Hold", "probability": 0.6}, {"text": "Done", "probability": 1, "resolution": "YES"}]
            body = {"answers": answers if url.endswith("many") else []}
        else:
            body = MANIFOLD
        return Page(url, "application/json", json.dumps(body).encode(), None)


async def test_prices_from_all_three_sites():
    text = await MarketTool(Sites()).find("Fed rate decision March")  # type: ignore[arg-type]
    assert "Polymarket: Fed rate decision in March? (closes 2027-03-17, volume 90,000). No change: 62.0%" in text
    assert "Hold: 62.0%; Cut: 33.0% (last trade, wide spread)" in text
    assert "Yes: 31.0%" in text and "Hold: 60.0%" in text and "[12 traders]" in text


async def test_numbers_that_are_not_real_prices_are_left_out():
    text = await MarketTool(Sites()).find("Fed rate decision March")  # type: ignore[arg-type]
    assert "50 bps cut" not in text  # nobody has traded it, so it only looks like 50%
    assert "Hike" not in text  # a gap from 1% to 99% says nothing
    assert "77.0%" not in text  # a position on a scale, not a chance
    assert "Old" not in text and "Closed one" not in text and "Done" not in text and "2020" not in text


async def test_outcomes_that_close_on_different_dates_say_so():
    text = await MarketTool(Sites()).find("rocket launch date")  # type: ignore[arg-type]
    assert "Before June: 71.0% (closes 2027-06-01); Before March: 21.0% (closes 2027-03-01)" in text


async def test_one_site_down_does_not_hide_the_others():
    text = await MarketTool(Sites(down="kalshi")).find("Fed rate decision March")  # type: ignore[arg-type]
    assert "Polymarket" in text and "(No answer from: Kalshi.)" in text


async def test_nothing_close_means_no_prices():
    text = await MarketTool(Sites()).find("volcano eruption Iceland")  # type: ignore[arg-type]
    assert text == "No matching markets found."
