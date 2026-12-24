"""Search, web pages, data and market prices, including everything that should be refused."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from bot.question import BINARY
from bot.toolbox import ToolBox
from bot.tools.data import DataError
from bot.tools.pages import ReadPage
from bot.tools.search import SearchError
from bot.tools.web import Browser, WebError, check_url, is_public


@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254/latest/meta-data",
        "http://168.63.129.16/machine",
        "http://127.0.0.1:8080/",
        "http://localhost/",
        "http://10.0.0.5/",
        "http://[::1]/",
        "http://[::ffff:10.0.0.1]/",
        "http://2130706433/",
        "http://0x7f000001/",
        "http://internal/",
        "https://user:pass@example.com/",
        "https://example.com:22/",
        "file:///etc/passwd",
        "ftp://example.com/x",
        "https://www.metaculus.com/questions/1/",
        "https://metaculus.com",
        "",
    ],
)
def test_unsafe_addresses_are_refused(url):
    with pytest.raises(WebError):
        check_url(url)


@pytest.mark.parametrize("url", ["https://www.bls.gov/cpi", "example.com/page", "http://93.184.216.34/"])
def test_normal_addresses_are_allowed(url):
    assert check_url(url).startswith("http")


def test_private_addresses_are_recognised():
    assert is_public("93.184.216.34") and not is_public("::ffff:192.168.0.1") and not is_public("fe80::1%eth0")


async def test_a_name_that_points_inside_is_refused():
    async with Browser() as browser:
        with pytest.raises(WebError):
            await browser.get("http://localhost.localdomain/")


async def test_redirects_are_checked_too():
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    async def bounce(_):
        raise web.HTTPFound("https://www.metaculus.com/questions/1/")

    app = web.Application()
    app.router.add_get("/", bounce)
    async with TestServer(app) as server, Browser(allow_private=True) as browser:
        with pytest.raises(WebError, match="Metaculus"):
            await browser.get(str(server.make_url("/")))


async def test_search_hides_metaculus_and_later_news(stage, questions):
    async with stage(lambda *_: []) as s:
        when = datetime(2026, 9, 1, tzinfo=timezone.utc)
        found = await s.services.searcher.search("storm", days_back=30, as_of=when)
        assert found and all("metaculus" not in r.url for r in found)
        sent = s.exa.requests[0][1]
        assert sent["endPublishedDate"].startswith("2026-09-01")
        assert sent["excludeDomains"] == ["metaculus.com"]


async def test_spent_search_credit_is_noticed_and_not_retried(stage):
    async with stage(lambda *_: []) as s:
        s.exa.status = 402
        for _ in range(2):
            with pytest.raises(SearchError, match="used up|isn't set up"):
                await s.services.searcher.search("storm")
        assert len(s.exa.requests) == 1
        assert "credit is used up" in s.services.searcher.trouble


async def test_tools_have_limits_and_never_raise(stage, questions):
    async with stage(lambda *_: []) as s:
        box = ToolBox(questions[BINARY], s.services)
        assert "no tool called" in await box.use("rm_rf", "{}")
        assert "isn't valid" in await box.use("web_search", '{"query": "cut o')
        assert "there's no source" in await box.use("read_page", {"url": "S99", "find": ""})
        for _ in range(8):
            await box.use("web_search", {"query": "x", "days_back": 0, "site": ""})
        assert "as often as allowed" in await box.use("web_search", {"query": "x"})
        assert box.used["web_search"] == 5
        while box.calls_left:
            await box.use(["run_python", "read_page", "get_data", "market_prices"][box.calls_left % 4],
                          {"code": "1", "url": "https://a.gov/", "source": "fred", "id": "X", "query": "q"})  # fmt: skip
            if sum(box.used.values()) >= 13:
                break
        s.services.python.run = None  # broken on purpose
        assert "Didn't work" in await box.use("run_python", {"code": "1"})


async def test_fred_history_and_moves(stage, questions):
    async with stage(lambda *_: []) as s:
        history = await s.services.data.fetch("fred", "x")
        assert len(history.values) == 1000
        text = history.summary(30)
        assert "Past changes over 30 days" in text and 'load("X")' in text
        assert "Yahoo ^GSPC: 601 values" in (await s.services.data.fetch("yahoo", "^gspc")).summary(7)
        for source, name in (("bloomberg", "x"), ("yahoo", "nope"), ("fred", "")):
            with pytest.raises(DataError):
                await s.services.data.fetch(source, name)


def test_find_jumps_to_the_right_part():
    page = ReadPage("https://a.gov", "A", "filler " * 3000 + "The final count was 4,812 cases." + " more" * 3000)
    assert "4,812" in page.shown("final count")
    assert "4,812" not in page.shown()
    assert "No match" in page.shown("zebra")


POLYMARKET = {
    "events": [
        {
            "title": "Will the storm Alberto make landfall?",
            "endDate": "2026-09-30T00:00:00Z",
            "volume": 120000,
            "markets": [
                {"question": "Traded", "outcomePrices": '["0.31", "0.69"]', "volumeNum": 5000},
                {"question": "Never traded", "outcomePrices": '["0.5", "0.5"]', "volumeNum": 0},
            ],
        },
        {"title": "Unrelated thing", "markets": [{"outcomePrices": '["0.9","0.1"]', "volumeNum": 9}]},
    ]
}


async def test_market_prices_skip_untraded_and_unrelated_ones(stage):
    pages = {"https://gamma-api.polymarket.com/": json.dumps(POLYMARKET)}
    async with stage(lambda *_: [], pages=pages) as s:
        text = await s.services.markets.find("storm Alberto landfall")
        assert "31.0%" in text and "Never traded" not in text and "Unrelated" not in text
        assert "No answer from: Kalshi, Manifold" in text


async def test_markets_are_off_in_practice(stage, questions):
    async with stage(lambda *_: []) as s:
        box = ToolBox(questions[BINARY], s.services)
        assert "off in practice" in await box.use("market_prices", {"query": "storm"})
