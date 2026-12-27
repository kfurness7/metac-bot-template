"""
Pretend versions of OpenRouter and Metaculus, so the whole bot can be tested without
keys, without spending anything and without posting anything.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from aiohttp import web

from bot import curves
from bot.question import BINARY, CHOICE, DATE, Question
from bot.tools.python_box import BoxResult
from bot.tools.web import Page, WebError

FLEX_LISTING = {
    "service_tier": "flex",
    "tag": "openai/flex",
    "pricing": {"prompt": "0.000001", "completion": "0.000005"},
    "uptime_last_1d": 98.47222222222223,
}


def call(name: str, arguments: dict | str, number: int = 1) -> dict:
    return {
        "type": "function_call",
        "id": f"fc_{number}",
        "call_id": f"call_{name}_{number}",
        "name": name,
        "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
    }


def thinking(number: int = 1) -> dict:
    return {"type": "reasoning", "id": f"rs_{number}", "encrypted_content": "hidden", "summary": []}


class Failure:
    """A refusal or breakage, in place of an answer."""

    def __init__(self, status: int = 200, body: dict | None = None, *, midway: bool = False,
                 headers: dict | None = None, hang_up: bool = False, wait: float = 0):  # fmt: skip
        self.status, self.body, self.midway = status, body or {}, midway
        self.headers, self.hang_up, self.wait = headers or {}, hang_up, wait


def flex_busy() -> Failure:
    return Failure(
        429,
        {
            "error": {
                "code": 429,
                "message": "Resource Unavailable",
                "metadata": {"error_type": "rate_limit_exceeded", "provider_code": "flex_unavailable"},
            }
        },
    )


class PretendOpenRouter:
    """
    `script(request, number)` decides each answer: a list of output items, or a Failure.
    """

    def __init__(self, script: Callable[[dict, int], Any]):
        self.script = script
        self.requests: list[dict] = []
        self.headers: list[dict] = []
        self.listing: list[dict] = [FLEX_LISTING]
        self.usage = 0.0
        self.limit: float | None = 47.0
        self.never_paid = False
        self.truncate: set[int] = set()
        self.key_status = 200

    def app(self) -> web.Application:
        app = web.Application(client_max_size=50_000_000)
        app.router.add_post("/api/v1/responses", self._respond)
        app.router.add_get("/api/v1/key", self._key)
        app.router.add_get("/api/v1/models/{org}/{name}/endpoints", self._endpoints)
        return app

    async def _key(self, _: web.Request) -> web.Response:
        if self.key_status != 200:
            return web.json_response(
                {"error": {"code": self.key_status, "message": "No auth"}}, status=self.key_status
            )
        left = None if self.limit is None else self.limit - self.usage
        return web.json_response(
            {
                "data": {
                    "usage": self.usage,
                    "limit": self.limit,
                    "limit_remaining": left,
                    "is_free_tier": self.never_paid,
                }
            }
        )

    async def _endpoints(self, _: web.Request) -> web.Response:
        return web.json_response({"data": {"endpoints": self.listing}})

    async def _respond(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self.requests.append(body)
        self.headers.append(dict(request.headers))
        number = len(self.requests)
        answer = self.script(body, number)
        if asyncio.iscoroutine(answer):
            answer = await answer
        if isinstance(answer, Failure):
            await asyncio.sleep(answer.wait)
            if not answer.midway and not answer.hang_up:
                return web.json_response(answer.body, status=answer.status, headers=answer.headers)

        stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await stream.prepare(request)
        await stream.write(b": OPENROUTER PROCESSING\n\n")

        async def send(event: dict) -> None:
            raw = f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
            for start in range(0, len(raw), 700):  # split awkwardly, as real networks do
                await stream.write(raw[start : start + 700])

        await send({"type": "response.created", "response": {"status": "in_progress"}})
        if isinstance(answer, Failure):
            if answer.hang_up:
                request.transport.close()
                return stream
            await send({"type": "response.failed", "response": answer.body})
            return stream

        flex = body.get("service_tier") == "flex"
        tokens_in = len(json.dumps(body["input"])) // 4 + 900
        tokens_out = 700
        price_in, price_out = (1.25, 5.0) if flex else (2.5, 10.0)
        cost = (tokens_in * price_in * 0.5 + tokens_out * price_out) / 1e6
        self.usage += cost
        cut = number in self.truncate
        response = {
            "id": f"gen-{number}",
            "model": body["model"],
            "status": "incomplete" if cut else "completed",
            "incomplete_details": {"reason": "max_output_tokens"} if cut else None,
            "service_tier": "flex" if flex else "default",
            "output": answer,
            "usage": {
                "input_tokens": tokens_in,
                "input_tokens_details": {"cached_tokens": tokens_in // 2},
                "output_tokens": tokens_out,
                "output_tokens_details": {"reasoning_tokens": 500},
                "cost": cost,
            },
        }
        kind = "response.incomplete" if cut else "response.completed"
        await send({"type": kind, "response": response})
        await stream.write(b"data: [DONE]\n\n")
        return stream


class PretendMetaculus:
    """Enough of the Metaculus API for reading questions, posting and commenting."""

    def __init__(self) -> None:
        self.posts: dict[int, dict] = {}
        self.contest_of: dict[int, str] = {}
        self.forecasts: list[dict] = []
        self.comments: list[dict] = []
        self.fail_next: dict[str, int] = {}  # path piece -> how many times to fail
        self.drop_forecasts = 0  # accept this many forecasts without saving them
        self.save_but_fail = 0  # save this many forecasts, then answer with an error
        self.gets = 0

    def add(self, number: int, contest: str | int, kind: str = "binary", hours: float = 3.0,
            opened: float = 0.1, status: str = "open", **more: Any) -> dict:  # fmt: skip
        now = datetime.now(timezone.utc)
        question = {
            "id": number + 5000,
            "title": more.pop("title", f"Will test event {number} happen?"),
            "description": "Background text.",
            "resolution_criteria": more.pop(
                "criteria", "Resolves Yes if it happens, per https://example.gov/data."
            ),
            "fine_print": "",
            "type": kind,
            "status": status,
            "open_time": (now - timedelta(hours=opened)).isoformat(),
            "scheduled_close_time": (now + timedelta(hours=hours)).isoformat(),
            "scheduled_resolve_time": (now + timedelta(days=20)).isoformat(),
            "my_forecasts": {"history": [], "latest": None},
            "group_variable": "",
            **more,
        }
        post = {
            "id": number,
            "title": question["title"],
            "status": status,
            "published_at": question["open_time"],
            "projects": {"default_project": {"id": 1}, "tournament": [{"slug": str(contest)}]},
            "question": question,
        }
        self.posts[number] = post
        self.contest_of[number] = str(contest)
        return question

    def resolve(self, number: int, result: str, score: float, days_ago: float = 1) -> None:
        when = (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat()
        question = self.posts[number]["question"]
        question |= {"status": "resolved", "resolution": result, "actual_resolve_time": when,
                     "spot_scoring_time": when, "scheduled_resolve_time": when}  # fmt: skip
        self.posts[number]["status"] = "resolved"
        self.posts[number]["projects"]["default_project"] = {"id": 1, "name": "Pretend season"}
        latest = {"start_time": 1.0, "end_time": None, "forecast_values": [0.7, 0.3]}
        question["my_forecasts"] = {
            "history": [latest], "latest": latest, "score_data": {"spot_peer_score": score},
        }  # fmt: skip

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/api/leaderboards/project/{number}/", self._leaderboard)
        app.router.add_get("/api/posts/", self._list)
        app.router.add_get("/api/posts/{number}/", self._one)
        app.router.add_post("/api/questions/forecast/", self._forecast)
        app.router.add_post("/api/comments/create/", self._comment)
        app.router.add_get("/api/comments/", self._comments)
        app.router.add_get("/api/users/me", self._me)
        app.router.add_get("/api/users/me/", self._me)
        return app

    def _broken(self, name: str) -> web.Response | None:
        if self.fail_next.get(name, 0) > 0:
            self.fail_next[name] -= 1
            return web.json_response({"detail": "Server error"}, status=500)
        return None

    async def _list(self, request: web.Request) -> web.Response:
        self.gets += 1
        if broken := self._broken("list"):
            return broken
        query = request.query
        contests = set(query.getall("tournaments", self.contest_of.values()))
        statuses = set(query.getall("statuses", []))
        found = [
            post
            for number, post in self.posts.items()
            if self.contest_of[number] in contests
            and (not statuses or post["question"]["status"] in statuses)
        ]
        start, size = int(query.get("offset", 0)), int(query.get("limit", 100))
        return web.json_response({"count": len(found), "results": found[start : start + size]})

    async def _one(self, request: web.Request) -> web.Response:
        if broken := self._broken("one"):
            return broken
        post = self.posts.get(int(request.match_info["number"]))
        if post is None:
            return web.json_response({"detail": "Not found"}, status=404)
        return web.json_response(post)

    async def _forecast(self, request: web.Request) -> web.Response:
        if broken := self._broken("forecast"):
            return broken
        for entry in await request.json():
            self.forecasts.append(entry)
            if self.drop_forecasts > 0:
                self.drop_forecasts -= 1
                continue
            for post in self.posts.values():
                if post["question"]["id"] == entry["question"]:
                    record = {"start_time": datetime.now(timezone.utc).timestamp(),
                              "end_time": None, "forecast_values": [0.5, 0.5]}  # fmt: skip
                    post["question"]["my_forecasts"] = {"history": [record], "latest": record}
        if self.save_but_fail > 0:
            self.save_but_fail -= 1
            return web.json_response({"detail": "Server error"}, status=500)
        return web.json_response([], status=201)

    async def _comment(self, request: web.Request) -> web.Response:
        if broken := self._broken("comment"):
            return broken
        self.comments.append(await request.json())
        return web.json_response({"id": len(self.comments)}, status=201)

    async def _comments(self, _: web.Request) -> web.Response:
        return web.json_response(
            {
                "results": [
                    {
                        "id": number,
                        "on_post": comment["on_post"],
                        "author": {"id": 7, "username": "test-bot"},
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "text": comment["text"],
                        "is_private": comment["is_private"],
                        "is_text_archived": False,
                    }
                    for number, comment in enumerate(self.comments, start=1)
                ]
            }
        )

    async def _leaderboard(self, _: web.Request) -> web.Response:
        def entry(user: int, rank: int, score: float) -> dict:
            return {"user": {"id": user, "username": f"bot{user}"}, "rank": rank, "score": score,
                    "coverage": 1, "contribution_count": 5, "medal": None, "prize": None,
                    "excluded": False}  # fmt: skip

        board = {"project_id": 1, "project_name": "Pretend season", "score_type": "spot_peer_tournament",
                 "finalized": False, "is_primary_leaderboard": True,
                 "entries": [entry(3, 1, 900.0), entry(7, 2, 400.0), entry(9, 3, -50.0)],
                 "userEntry": entry(7, 2, 400.0)}  # fmt: skip
        return web.json_response([board])

    async def _me(self, _: web.Request) -> web.Response:
        return web.json_response({"id": 7, "username": "test-bot", "is_bot": True})


# --------------------------------------------------------------------------
# Search, web pages and Python
# --------------------------------------------------------------------------


class PretendExa:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict]] = []
        self.status = 200

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_post("/search", self._search)
        app.router.add_post("/contents", self._contents)
        return app

    async def _search(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.requests.append(("search", body))
        if self.status != 200:
            return web.json_response({"error": "no"}, status=self.status)
        number = len(self.requests)
        return web.json_response(
            {
                "results": [
                    {
                        "title": f"Story {number}-{n}",
                        "url": f"https://news{n}.example.com/story-{number}",
                        "publishedDate": "2026-12-01T08:00:00.000Z",
                        "highlights": [f"Excerpt {n} about {body['query'][:60]}."],
                    }
                    for n in range(3)
                ]
                + [
                    {
                        "title": "Metaculus page",
                        "url": "https://www.metaculus.com/questions/1/",
                        "highlights": ["Community prediction 63%"],
                    }
                ],
                "costDollars": {"total": 0.007},
            }
        )

    async def _contents(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.requests.append(("contents", body))
        if self.status != 200:
            return web.json_response({"error": "no"}, status=self.status)
        return web.json_response({"results": [], "costDollars": {"total": 0.001}})


class PretendTavily:
    """The backup search service. `copies` holds the pages it can read, by address."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict]] = []
        self.copies: dict[str, str] = {}
        self.redirects: dict[str, str] = {}  # where an address really leads
        self.status = 200

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_post("/search", self._answer)
        app.router.add_post("/extract", self._answer)
        return app

    async def _answer(self, request: web.Request) -> web.Response:
        body, what = await request.json(), request.path.strip("/")
        self.requests.append((what, body))
        if self.status != 200:
            return web.json_response({"detail": {"error": "no"}}, status=self.status)
        if what == "extract":
            have = [url for url in body["urls"] if url in self.copies]
            return web.json_response(
                {
                    "results": [
                        {"url": self.redirects.get(url, url), "raw_content": self.copies[url]}
                        for url in have
                    ],
                    "failed_results": [
                        {"url": url, "error": "no"} for url in body["urls"] if url not in have
                    ],
                }
            )
        places = ("https://backup.example.com/story", "https://www.metaculus.com/questions/1/")
        return web.json_response(
            {"results": [{"title": "Story", "url": url, "content": "Words."} for url in places]}
        )


class PretendBrowser:
    """Pages by address. Anything else is unreachable, like a site that refuses bots."""

    _allow_private = False

    def __init__(self, pages: dict[str, str | bytes] | None = None):
        self.pages = dict(pages or {})
        self.asked: list[str] = []

    async def get(self, url: str, *, params: dict | None = None, timeout: float = 25,
                  max_bytes: int = 0) -> Page:  # fmt: skip
        self.asked.append(url)
        for start, body in self.pages.items():
            if url.startswith(start):
                raw = body.encode() if isinstance(body, str) else body
                kind = "application/json" if raw[:1] in b"{[" else "text/html"
                return Page(url, "text/csv" if "graph.csv" in url else kind, raw, "utf-8")
        raise WebError("the site answered with error 403")


class PretendBox:
    """Stands in for the locked Python container. Saves a plain bell curve when asked."""

    def __init__(self) -> None:
        self.runs: list[tuple[str, dict]] = []
        self.broken = False

    async def prepare(self) -> bool:
        return not self.broken

    async def run(self, code: str, question: dict | None = None, data_dir=None,
                  seconds: float = 60) -> BoxResult:  # fmt: skip
        self.runs.append((code, question or {}))
        if "save_" in code and question and "grid" in question:
            size = len(question["grid"])
            return BoxResult("", [min(1.0, max(0.0, n / (size - 1))) for n in range(size)])
        return BoxResult("42")


# --------------------------------------------------------------------------
# A sensible model
# --------------------------------------------------------------------------

REASONING = (
    "The base rate for this kind of event is modest. Recent reports [S1] move it a little. "
    "The other side has a case because schedules can change. New data could still shift it."
)


def tool_names(request: dict) -> list[str]:
    return [tool["name"] for tool in request.get("tools", [])]


def answer_for(question: Question, **changes: Any) -> dict:
    """A valid forecast form for any kind of question."""
    form: dict[str, Any] = {
        "reasoning": REASONING,
        "status": "undecided",
        "confirmation_url": "",
        "confirmation_quote": "",
    }
    if question.kind == BINARY:
        form["probability_percent"] = 30
    elif question.kind == CHOICE:
        share = 100 / len(question.options)
        form["probabilities"] = [{"option": o, "percent": share} for o in question.options]
    else:
        places = {5: 0.3, 10: 0.35, 25: 0.42, 50: 0.5, 75: 0.58, 90: 0.65, 95: 0.7}
        values = {k: float(curves.value_at(question, v)) for k, v in places.items()}
        if question.kind == DATE:
            form["percentiles"] = {
                f"p{k}": datetime.fromtimestamp(v, timezone.utc).strftime("%Y-%m-%d")
                for k, v in values.items()
            }
        else:
            form["percentiles"] = {f"p{k}": round(v, 6) for k, v in values.items()}
            form["latest_value"] = round(values[50], 6)
        form["use_saved_curve"] = False
    return form | changes


def careful_model(question: Question, **changes: Any) -> Callable[[dict, int], list[dict]]:
    """Searches, reads a page, runs Python, then answers. Writes a memo if asked for one."""

    def script(request: dict, number: int) -> list[dict]:
        names = tool_names(request)
        finish = "write_memo" if "write_memo" in names else "submit_forecast"
        forced = isinstance(request.get("tool_choice"), dict)
        answered = sum(1 for item in request["input"] if item["type"] == "function_call_output")
        if not forced and answered == 0 and "web_search" in names:
            return [
                thinking(number),
                call("web_search", {"query": "latest news", "days_back": 30, "site": ""}, number),
                call("read_page", {"url": "S1", "find": ""}, number + 100),
            ]
        if not forced and answered <= 2 and "run_python" in names:
            return [thinking(number), call("run_python", {"code": "print(6 * 7)"}, number)]
        if finish == "write_memo":
            return [thinking(number), call(finish, {"memo": "Where things stand. " * 12}, number)]
        return [thinking(number), call(finish, answer_for(question, **changes), number)]

    return script
