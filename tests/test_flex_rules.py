"""The owner's flex rules: wait and retry, then pay the normal price in the last hour."""

from __future__ import annotations

from datetime import timedelta

import pytest

from bot import clock, settings
from bot.openrouter import (
    BadKey,
    BadRequest,
    Blocked,
    Busy,
    FlexGone,
    OutOfCredit,
    to_error,
)
from tests.pretend import FLEX_LISTING, Failure, flex_busy

PARTS = dict(
    instructions="Be brief.",
    items=[{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}]}],
    tools=[],
    tool_choice="auto",
    max_output_tokens=100,
    session_id="test",
)
ANSWER = [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]


def closes_in(**time):
    end = clock.utc_now() + timedelta(**time)
    return lambda: end - clock.utc_now()


async def test_busy_flex_is_retried_and_stays_at_half_price(stage, fake_clock):
    async with stage(lambda _, n: flex_busy() if n < 4 else ANSWER) as s:
        reply = await s.router.ask(settings.SOL_FLEX, settings.SOL_NORMAL, closes_in(hours=3), **PARTS)
        assert reply.tier == "flex" and reply.text == "ok"
        assert s.router.usage.flex_refused == 3
        assert s.router.usage.normal_calls == 0
        assert len(fake_clock.waits) == 3 and fake_clock.waits == sorted(fake_clock.waits)


async def test_normal_price_only_in_the_last_hour(stage, fake_clock):
    left = closes_in(hours=3)
    paid_at = []

    def script(request, _):
        if request.get("service_tier") == "flex":
            assert left() > timedelta(hours=1)
            return flex_busy()
        paid_at.append(left())
        return ANSWER

    async with stage(script) as s:
        reply = await s.router.ask(settings.SOL_FLEX, settings.SOL_NORMAL, left, **PARTS)
        assert reply.tier == "default"
        assert timedelta(minutes=55) < paid_at[0] <= timedelta(hours=1)
        assert s.openrouter.requests[-1]["provider"]["max_price"] == {"prompt": 2.4, "completion": 12.0}


async def test_under_an_hour_goes_straight_to_the_normal_price(stage):
    async with stage(lambda *_: ANSWER) as s:
        reply = await s.router.ask(settings.SOL_FLEX, settings.SOL_NORMAL, closes_in(minutes=50), **PARTS)
        assert reply.tier == "default"
        assert len(s.openrouter.requests) == 1


async def test_flex_gone_needs_the_price_list_to_agree(stage):
    async with stage(lambda *_: Failure(404, {"error": {"code": 404, "message": "No endpoints"}})) as s:
        s.openrouter.listing = []
        with pytest.raises(FlexGone):
            await s.router.ask(settings.SOL_FLEX, settings.SOL_NORMAL, closes_in(hours=3), **PARTS)


async def test_a_dearer_flex_counts_as_gone(stage):
    dear = {**FLEX_LISTING, "pricing": {"prompt": "0.0000015", "completion": "0.0000075"}}
    async with stage(lambda *_: ANSWER) as s:
        assert (await s.router.flex_listing())["output"] == 5
        s.openrouter.listing = [dear]
        assert await s.router.flex_listing() is None


@pytest.mark.parametrize(
    "trouble",
    [
        Failure(200, {"error": {"code": "server_error", "message": "x"}, "error_type": "server"}, midway=True),
        Failure(hang_up=True),
        Failure(502, {"error": {"code": 502, "message": "bad gateway"}}),
        Failure(429, {"error": {"code": 429, "message": "slow down"}}, headers={"Retry-After": "7"}),
    ],
)
async def test_every_kind_of_hiccup_is_retried(stage, trouble):
    async with stage(lambda _, n: trouble if n == 1 else ANSWER) as s:
        reply = await s.router.ask(settings.SOL_62_NORMAL, None, closes_in(hours=3), **PARTS)
        assert reply.text == "ok"


async def test_the_normal_price_buys_a_shorter_reply(stage):
    """The length is worked out again when the price changes halfway through the waiting."""
    async with stage(lambda r, _: flex_busy() if r.get("service_tier") == "flex" else ANSWER) as s:
        parts = {**PARTS, "max_output_tokens": lambda lane: 900 if lane.is_flex else 450}
        await s.router.ask(settings.SOL_FLEX, settings.SOL_NORMAL, closes_in(hours=2), **parts)
        lengths = [request["max_output_tokens"] for request in s.openrouter.requests]
        assert set(lengths[:-1]) == {900} and lengths[-1] == 450


@pytest.mark.parametrize(
    ("trouble", "costs"),
    [
        (flex_busy(), 0),  # refusals are free
        (Failure(hang_up=True), pytest.approx(1.25 * 10_000 / 1e6, rel=0.02)),  # it had 10,000 tokens
        (Failure(midway=True, body={"status": "failed", "usage": {"cost": 0.004},
                                    "error": {"code": "server_error", "message": "x"}}), 0.004),
    ],
)  # fmt: skip
async def test_requests_that_die_halfway_are_paid_for(stage, trouble, costs):
    charged = []
    text = [{"type": "input_text", "text": "word " * 8_000}]
    parts = {**PARTS, "items": [{"type": "message", "role": "user", "content": text}]}
    async with stage(lambda _, n: trouble if n == 1 else ANSWER) as s:
        reply = await s.router.ask(
            settings.SOL_FLEX, settings.SOL_NORMAL, closes_in(hours=3), charge=charged.append, **parts
        )
        assert charged == [costs]
        assert s.router.usage.cost == pytest.approx(charged[0] + reply.cost)


async def test_an_option_openrouter_rejects_is_dropped(stage):
    """If an optional setting stops being accepted, the forecast must still go out."""

    def script(request, _):
        if "context" in request["reasoning"] or "prompt_cache_key" in request:
            return Failure(400, {"error": {"code": 400, "message": "Unknown parameter"}})
        return ANSWER

    async with stage(script) as s:
        reply = await s.router.ask(settings.SOL_FLEX, settings.SOL_NORMAL, closes_in(hours=3), **PARTS)
        assert reply.tier == "flex"
        assert "max_price" in s.openrouter.requests[-1]["provider"]


async def test_the_key_never_appears_in_errors(stage):
    async with stage(lambda *_: Failure(400, {"error": {"code": 400, "message": "bad"}})) as s:
        with pytest.raises(BadRequest) as caught:
            await s.router.ask(settings.SOL_62_NORMAL, None, closes_in(hours=3), **PARTS)
        assert "test-key" not in str(caught.value)
        assert s.openrouter.headers[0]["Authorization"] == "Bearer test-key"


@pytest.mark.parametrize(
    ("status", "error", "kind"),
    [
        (402, {"code": 402, "metadata": {"error_type": "payment_required"}}, OutOfCredit),
        (402, {"code": 402, "metadata": {"limit_source": "openrouter_in_flight_budget"}}, Busy),
        (403, {"code": 403, "message": "Key limit exceeded (total limit)"}, OutOfCredit),
        (403, {"code": 403, "metadata": {"error_type": "refusal"}}, Blocked),
        (401, {"code": 401, "message": "No auth credentials found"}, BadKey),
        (400, {"code": 400, "metadata": {"error_type": "context_length_exceeded"}}, BadRequest),
        (429, {"code": 429, "metadata": {"provider_code": "flex_unavailable"}}, Busy),
        (503, {"code": 503}, Busy),
    ],
)
def test_errors_are_told_apart(status, error, kind):
    assert type(to_error(status, {"error": error})) is kind
