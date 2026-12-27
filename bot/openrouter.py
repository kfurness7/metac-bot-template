"""
Talks to OpenRouter: sends one request at a time, tracks what it cost, and applies
the owner's flex rules.

The flex rules:
  1. Ask for the half-price flex tier first.
  2. If flex is busy, wait and ask again. Refused requests aren't charged.
  3. With under an hour until the question closes, pay the normal price.
  4. Every request carries a price ceiling, so OpenRouter refuses it rather than
     charging more. If flex disappears, we find out instead of paying double.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import aiohttp

from bot import settings
from bot.settings import Lane

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
# OpenRouter sends keep-alive lines once a request is accepted, so long silence means a
# dead connection. Flex can queue for a while before it's accepted, so it gets longer.
FLEX_IDLE_TIMEOUT = 420
NORMAL_IDLE_TIMEOUT = 180


class ModelError(Exception):
    """Anything that stopped a model call from giving us an answer."""

    cost = 0.0  # what the failed request may have been billed. Refusals are free.


class Busy(ModelError):
    """Refused, overloaded, timed out or disconnected. Worth trying again."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class FlexGone(ModelError):
    """The half-price tier is no longer listed at the price we agreed to."""


class OutOfCredit(ModelError):
    """The credit or the key's spending limit has run out."""


class BadKey(ModelError):
    """OpenRouter doesn't accept the key."""


class Blocked(ModelError):
    """The provider's safety filter refused this topic. Retrying won't help."""


class BadRequest(ModelError):
    """The request itself is wrong. Retrying won't help."""


@dataclass
class Reply:
    output: list[dict]
    text: str
    calls: list[dict]
    cost: float
    cost_is_estimate: bool
    tokens: dict[str, int]
    tier: str | None
    model: str
    lane: str
    complete: bool
    seconds: float
    request_id: str = ""


@dataclass
class Usage:
    """Running totals, shared by every question in a run."""

    cost: float = 0.0
    calls: int = 0
    flex_served: int = 0
    flex_refused: int = 0
    normal_calls: int = 0
    wrong_tier: int = 0
    unknown_cost_calls: int = 0
    notes: Counter = field(default_factory=Counter)

    def as_dict(self) -> dict:
        return {
            "cost": round(self.cost, 5),
            "calls": self.calls,
            "flex_served": self.flex_served,
            "flex_refused": self.flex_refused,
            "normal_calls": self.normal_calls,
            "wrong_tier": self.wrong_tier,
            "unknown_cost_calls": self.unknown_cost_calls,
            "notes": dict(self.notes),
        }


_BUSY_TYPES = {
    "rate_limit_exceeded",
    "provider_overloaded",
    "provider_unavailable",
    "timeout",
    "server",
    "server_error",
    "flex_unavailable",
    "resource_unavailable",
    "no_available_providers",
}


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def rough_tokens(*text: Any) -> int:
    """About how many tokens this comes to. English takes some 4 bytes a token."""
    return len(json.dumps(text, ensure_ascii=False).encode()) // 4


def to_error(status: int | None, body: Any, headers: Any = None) -> ModelError:
    """Turn any failure OpenRouter reports into one of the errors above."""
    body = body if isinstance(body, dict) else {}
    # A failed stream wraps the error in "response"; a refused request doesn't.
    response = body.get("response") if isinstance(body.get("response"), dict) else body
    error = response.get("error") if isinstance(response.get("error"), dict) else {}
    if not error and body.get("type") == "error":
        error = body
    metadata = error.get("metadata") or response.get("metadata") or {}
    metadata = metadata if isinstance(metadata, dict) else {}
    kind = str(response.get("error_type") or metadata.get("error_type") or "").lower()
    code = str(error.get("code") or "").lower()
    provider_code = str(metadata.get("provider_code") or "").lower()
    message = str(error.get("message") or "no details given")[:400]
    number = int(code) if code.isdigit() else status
    detail = f"{number or ''} {kind or code}: {message}".strip()

    retry_after = None
    if headers is not None:
        retry_after = _number(headers.get("Retry-After"))

    if number == 402 or kind == "payment_required":
        if metadata.get("limit_source") == "openrouter_in_flight_budget":
            return Busy(detail, retry_after or 20)
        return OutOfCredit(detail)
    if kind == "refusal" or {code, provider_code} & {"bio_policy", "cyber_policy"}:
        return Blocked(detail)
    if number == 401 or kind == "authentication":
        return BadKey(detail)
    if number == 403:
        spent = ("limit", "budget", "credit", "quota")
        if metadata.get("limit_source") or any(w in message.lower() for w in spent):
            return OutOfCredit(detail)
        return Blocked(detail)
    if kind in _BUSY_TYPES or code in _BUSY_TYPES or provider_code in _BUSY_TYPES:
        return Busy(detail, retry_after)
    if number == 404:
        # No endpoint matched our price ceiling or tier. The caller checks whether
        # flex is really gone before believing it.
        return Busy(detail, retry_after)
    if number in {408, 409, 425, 429} or (number or 0) >= 500:
        return Busy(detail, retry_after)
    if number and 400 <= number < 500:
        return BadRequest(detail)
    if kind in {"content_policy_violation", "content_policy", "content_filter"}:
        return Blocked(detail)
    if kind or code:
        return BadRequest(detail)
    return Busy(detail, retry_after)


class OpenRouter:
    def __init__(
        self,
        api_key: str,
        session: aiohttp.ClientSession,
        base_url: str = DEFAULT_BASE_URL,
        sleep: Callable[[float], Any] = asyncio.sleep,
    ):
        self._key = api_key
        self._session = session
        self._base = base_url.rstrip("/")
        self._sleep = sleep
        self._plain = False  # set if OpenRouter stops accepting our optional settings
        self.usage = Usage()

    # ------------------------------------------------------------------
    # Free look-ups
    # ------------------------------------------------------------------

    async def _get(self, path: str) -> dict:
        async with self._session.get(
            f"{self._base}{path}",
            headers={"Authorization": f"Bearer {self._key}"},
            timeout=aiohttp.ClientTimeout(total=30),
        ) as response:
            try:
                body = await response.json(content_type=None)
            except (json.JSONDecodeError, UnicodeDecodeError):
                body = {}
            if response.status != 200:
                raise to_error(response.status, body, response.headers)
            return body.get("data") or {}

    async def key_info(self) -> dict:
        """What the key has spent, and its limit. Free."""
        return await self._get("/key")

    async def flex_listing(self, lane: Lane = settings.SOL_FLEX) -> dict | None:
        """The flex tier's public listing if it's still within our ceiling. Free."""
        listing = await self._get(f"/models/{lane.model}/endpoints")
        for endpoint in listing.get("endpoints") or []:
            if endpoint.get("service_tier") != "flex":
                continue
            if lane.only_provider and not str(endpoint.get("tag", "")).startswith(
                lane.only_provider
            ):
                continue
            prices = endpoint.get("pricing") or {}
            price_in = _number(prices.get("prompt"))
            price_out = _number(prices.get("completion"))
            if price_in is None or price_out is None:
                continue
            if (
                price_in * 1e6 <= lane.max_input_price
                and price_out * 1e6 <= lane.max_output_price
            ):
                uptime = _number(endpoint.get("uptime_last_1d"))
                return {
                    "tag": endpoint.get("tag"),
                    "input": round(price_in * 1e6, 4),
                    "output": round(price_out * 1e6, 4),
                    "uptime_1d": "an unknown share" if uptime is None else f"{uptime:.1f}%",
                }
        return None

    # ------------------------------------------------------------------
    # One request
    # ------------------------------------------------------------------

    @staticmethod
    def build_request(
        lane: Lane,
        *,
        instructions: str,
        items: list[dict],
        tools: list[dict],
        tool_choice: Any,
        max_output_tokens: int,
        session_id: str,
        plain: bool = False,
    ) -> dict:
        """`plain` leaves out everything that only makes requests cheaper or smoother."""
        provider: dict[str, Any] = {
            "max_price": {
                "prompt": lane.max_input_price,
                "completion": lane.max_output_price,
            }
        }
        if lane.only_provider:
            provider["only"] = [lane.only_provider]
        elif lane.model.startswith("openai/") and not plain:
            # Same company first, so the cached prompt and hidden reasoning carry over.
            provider["order"] = ["openai"]
        reasoning = {"effort": lane.effort}
        if lane.model.startswith("openai/") and not plain:
            # Let the model build on its earlier thinking after each tool answer.
            reasoning["context"] = "all_turns"
        request: dict[str, Any] = {
            "model": lane.model,
            "instructions": instructions,
            "input": items,
            "reasoning": reasoning,
            "max_output_tokens": max_output_tokens,
            "provider": provider,
            "stream": True,
        }
        if not plain:
            request["session_id"] = session_id[:256]
            request["prompt_cache_key"] = session_id[:64]
        if lane.tier:
            request["service_tier"] = lane.tier
        if tools:
            request["tools"] = tools
            request["tool_choice"] = tool_choice
            request["parallel_tool_calls"] = True
        return request

    async def ask_once(self, lane: Lane, timeout: float | None = None, **parts: Any) -> Reply:
        """Send one request on one lane. Raises a ModelError if it didn't work."""
        limit = (
            settings.FLEX_REQUEST_TIMEOUT if lane.is_flex else settings.NORMAL_REQUEST_TIMEOUT
        )
        if timeout is not None:
            limit = min(limit, max(30.0, timeout))
        idle = FLEX_IDLE_TIMEOUT if lane.is_flex else NORMAL_IDLE_TIMEOUT
        started = time.monotonic()
        self.usage.calls += 1
        accepted: list[dict] = []  # the request, once OpenRouter has taken it on
        try:
            async with asyncio.timeout(limit):
                try:
                    body = await self._stream(
                        self.build_request(lane, plain=self._plain, **parts), idle, accepted
                    )
                except BadRequest as error:
                    if self._plain:
                        raise
                    # Refused requests are free, so see if a simpler one gets through.
                    body = await self._stream(
                        self.build_request(lane, plain=True, **parts), idle, accepted
                    )
                    self._plain = True
                    self.usage.notes[f"optional settings refused: {str(error)[:60]}"] += 1
        except (TimeoutError, aiohttp.ClientError, ConnectionError, OSError) as error:
            if isinstance(error, TimeoutError):
                died = Busy(f"no answer within {limit:.0f} seconds")
            else:
                died = Busy(f"connection problem: {type(error).__name__}")
            if accepted:
                # OpenRouter bills the text of a request that dies halfway at the full price.
                self.usage.unknown_cost_calls += 1
                sent = rough_tokens(accepted[-1]["instructions"], accepted[-1]["input"])
                died.cost = sent * lane.input_price / 1e6
            raise died from None
        return self._read_reply(lane, body, time.monotonic() - started)

    async def _stream(self, request: dict, idle_timeout: float, accepted: list[dict]) -> dict:
        async with self._session.post(
            f"{self._base}/responses",
            json=request,
            headers={
                "Authorization": f"Bearer {self._key}",
                "Accept": "text/event-stream",
            },
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=idle_timeout),
        ) as response:
            if response.status != 200:
                raw = await response.content.read(200_000)
                try:
                    body = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    body = {}
                raise to_error(response.status, body, response.headers)

            accepted.append(request)
            if "event-stream" not in response.headers.get("Content-Type", ""):
                body = json.loads(await response.read())
                if body.get("error") or body.get("status") == "failed":
                    raise to_error(None, body, response.headers)
                return body

            pending = b""
            async for chunk in response.content.iter_any():
                pending += chunk
                while (end := pending.find(b"\n")) >= 0:
                    line, pending = pending[:end].strip(), pending[end + 1 :]
                    if not line.startswith(b"data:"):
                        continue  # blank lines, event names and keep-alive comments
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        continue
                    try:
                        event = json.loads(payload)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue
                    kind = event.get("type")
                    if kind in {"response.completed", "response.incomplete"}:
                        return event.get("response") or {}
                    if kind in {"response.failed", "error"}:
                        failed = to_error(None, event, response.headers)
                        usage = (event.get("response") or {}).get("usage") or {}
                        failed.cost = _number(usage.get("cost")) or 0.0
                        raise failed
            raise ConnectionError("the reply stopped before it was finished")

    def _read_reply(self, lane: Lane, body: dict, seconds: float) -> Reply:
        output = [item for item in body.get("output") or [] if isinstance(item, dict)]
        calls, texts = [], []
        for item in output:
            if item.get("type") == "function_call":
                calls.append(item)
            elif item.get("type") == "message":
                for part in item.get("content") or []:
                    if isinstance(part, dict) and part.get("type") == "output_text":
                        texts.append(part.get("text") or "")

        usage = body.get("usage") or {}
        in_details = usage.get("input_tokens_details") or {}
        out_details = usage.get("output_tokens_details") or {}
        tokens = {
            "input": int(usage.get("input_tokens") or 0),
            "cached": int(in_details.get("cached_tokens") or 0),
            "output": int(usage.get("output_tokens") or 0),
            "reasoning": int(out_details.get("reasoning_tokens") or 0),
        }
        cost = _number(usage.get("cost"))
        estimated = cost is None
        if cost is None:
            fresh = max(0, tokens["input"] - tokens["cached"])
            cost = (
                fresh * lane.input_price
                + tokens["cached"] * lane.cached_price
                + tokens["output"] * lane.output_price
            ) / 1e6

        tier = body.get("service_tier")
        self.usage.cost += cost
        if lane.is_flex:
            if tier == "flex":
                self.usage.flex_served += 1
            else:
                self.usage.wrong_tier += 1
                logger.warning("Asked for flex but was served '%s'", tier)
        else:
            self.usage.normal_calls += 1

        return Reply(
            output=output,
            text="\n".join(t for t in texts if t).strip(),
            calls=calls,
            cost=cost,
            cost_is_estimate=estimated,
            tokens=tokens,
            tier=tier,
            model=str(body.get("model") or lane.model),
            lane=lane.name,
            complete=body.get("status", "completed") == "completed",
            seconds=round(seconds, 1),
            request_id=str(body.get("id") or ""),
        )

    # ------------------------------------------------------------------
    # The flex rules
    # ------------------------------------------------------------------

    async def ask(
        self,
        lane: Lane,
        normal_lane: Lane | None,
        time_left: Callable[[], timedelta],
        *,
        max_output_tokens: int | Callable[[Lane], int],
        charge: Callable[[float], None] = lambda cost: None,
        **parts: Any,
    ) -> Reply:
        """
        Ask on `lane`, retrying as needed. If `lane` is flex, wait and retry while
        there's more than an hour left, then switch to `normal_lane`.

        `max_output_tokens` can be a function, because the normal price buys a shorter reply.
        `charge` is told what failed requests cost, so the next try can allow for it.
        """
        flex_tries = normal_tries = 0
        while True:
            left = time_left()
            use_flex = lane.is_flex and left > settings.FLEX_CUTOFF
            current = lane if use_flex or not lane.is_flex else normal_lane
            if current is None:
                raise Busy("flex is busy and there's no normal-price option")

            # Leave a couple of minutes to post whatever we end up with.
            allowed = max(30.0, left.total_seconds() - 120)
            if use_flex:
                # A slow flex answer mustn't eat into the last hour by much.
                allowed = (left - settings.FLEX_CUTOFF).total_seconds() + 300
            room = max_output_tokens(current) if callable(max_output_tokens) else max_output_tokens
            try:
                return await self.ask_once(
                    current, timeout=allowed, max_output_tokens=room, **parts
                )
            except ModelError as error:
                self.usage.cost += error.cost
                charge(error.cost)
                if not isinstance(error, Busy):
                    raise
                if current.is_flex:
                    self.usage.flex_refused += 1
                    if await self._flex_is_gone(current):
                        raise FlexGone(str(error)) from None
                    waits = settings.FLEX_WAITS_SECONDS
                    wait = max(waits[min(flex_tries, len(waits) - 1)], error.retry_after or 0)
                    flex_tries += 1
                    # Never sleep past the moment we'd switch to the normal price.
                    until_switch = (time_left() - settings.FLEX_CUTOFF).total_seconds()
                    wait = min(wait, max(1.0, until_switch + 1))
                    logger.info("Flex is busy (try %d). Waiting %.0f seconds.", flex_tries, wait)
                else:
                    if normal_tries >= len(settings.NORMAL_WAITS_SECONDS):
                        raise
                    wait = max(settings.NORMAL_WAITS_SECONDS[normal_tries], error.retry_after or 0)
                    normal_tries += 1
                    if wait > time_left().total_seconds() - 60:
                        raise
                    logger.info(
                        "Model busy at the normal price (try %d). Waiting %.0f seconds.",
                        normal_tries,
                        wait,
                    )
                self.usage.notes[str(error)[:80]] += 1
                await self._sleep(wait + random.uniform(0, wait / 10))

    async def _flex_is_gone(self, lane: Lane) -> bool:
        """Only believe flex is gone if the public price list says so too."""
        try:
            return await self.flex_listing(lane) is None
        except (ModelError, aiohttp.ClientError, TimeoutError, OSError):
            return False  # couldn't check, so keep treating it as busy
