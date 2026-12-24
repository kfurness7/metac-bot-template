"""
Everything the bot asks of, or sends to, Metaculus.

Built on the official forecasting-tools client. Its calls block while they wait, so each
one runs in its own thread.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

from forecasting_tools import ApiFilter, MetaculusQuestion
from metaculus_bot_review.client import ReviewClient

from bot import clock, settings
from bot.answers import Forecast
from bot.question import BINARY, CHOICE, Question, Unsupported, from_library

logger = logging.getLogger(__name__)

MOST_QUESTIONS = 1000
LONGEST_CALL = 8 * 60  # seconds, with every page and retry included


async def _in_thread(work: Callable[..., Any], *given: Any) -> Any:
    """Not every request in the client has a time limit, so a frozen one is given up on here."""
    async with asyncio.timeout(LONGEST_CALL):
        return await asyncio.to_thread(work, *given)


class PostingIsOff(Exception):
    """This run isn't allowed to post. Only the live workflows are."""


class _Unreadable(logging.Handler):
    """The client only logs a warning when it can't read a question. We need to know."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.found: dict[str, None] = {}

    def emit(self, record: logging.LogRecord) -> None:
        text = record.getMessage()
        if text.startswith("Error processing post ID"):
            self.found.setdefault(text[:160])


def id_line(question: Question) -> str:
    """In every comment we post. Questions in a group share a page, so the ID matters."""
    return f"*Question ID*: {question.question_id}"


class Metaculus:
    def __init__(self, token: str | None, base_url: str | None = None, pause: float = 3.5):
        self._client = ReviewClient(
            base_url=base_url,
            token=token,
            sleep_seconds_between_requests=pause,
            sleep_jitter_seconds=pause / 4,
        )
        self._user_id: int | None = None
        self._watch = _Unreadable()
        logging.getLogger("forecasting_tools.helpers.metaculus_client").addHandler(self._watch)

    @property
    def unreadable(self) -> list[str]:
        """Questions the bot couldn't understand, which would otherwise be missed."""
        return list(self._watch.found)

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    async def questions(self, contest: str | int, statuses: list[str], **more: Any) -> list[Question]:
        wanted = ApiFilter(
            allowed_tournaments=[contest],
            allowed_statuses=statuses,  # type: ignore[arg-type]
            group_question_mode="unpack_subquestions",
            **more,
        )

        def fetch() -> list[MetaculusQuestion]:
            return asyncio.run(
                self._client.get_questions_matching_filter(
                    wanted, num_questions=MOST_QUESTIONS, error_if_question_target_missed=False
                )
            )

        found: list[Question] = []
        for source in await _in_thread(fetch):
            try:
                found += from_library(source, str(contest))
            except Unsupported as error:
                self._watch.found.setdefault(f"Question {source.id_of_post}: {error}")
        return found

    async def open_questions(self, contest: str | int) -> list[Question]:
        return await self.questions(contest, ["open"])

    async def just_closed(self, contest: str | int, hours: float = 36) -> list[Question]:
        """Questions that closed in the last day and a half. They're only open for hours."""
        now = clock.utc_now()
        found = await self.questions(
            contest, ["closed", "resolved"], open_time_gt=now - timedelta(days=8)
        )
        since = now - timedelta(hours=hours)
        return [q for q in found if q.close_time and since <= q.close_time <= now]

    async def all_opened(self, contest: str | int) -> list[Question]:
        return await self.questions(contest, ["open", "closed", "resolved"])

    async def refresh(self, question: Question) -> Question | None:
        """The same question as Metaculus shows it right now."""

        def fetch() -> list[MetaculusQuestion]:
            found = self._client.get_question_by_post_id(
                question.post_id, group_question_mode="unpack_subquestions"
            )
            return found if isinstance(found, list) else [found]

        for source in await _in_thread(fetch):
            for part in from_library(source, question.contest):
                if part.question_id == question.question_id:
                    return part
        return None

    async def our_id(self) -> int:
        if self._user_id is None:
            self._user_id = await _in_thread(self._client.get_current_user_id)
        return self._user_id

    async def has_our_comment(self, question: Question) -> bool:
        """Whether an earlier run already commented on this question."""
        comments = await _in_thread(
            self._client.get_own_comments, question.post_id, True, await self.our_id(), 100
        )
        line = id_line(question)
        return any(line in comment.text.splitlines() for comment in comments)

    async def commented_posts(self, most: int = 1000) -> dict[int, list[str]]:
        """The text of our recent private comments, by post."""
        comments = await _in_thread(
            self._client.get_own_comments, None, True, await self.our_id(), most
        )
        found: dict[int, list[str]] = {}
        for comment in comments:
            found.setdefault(comment.on_post, []).append(comment.text)
        return found

    # ------------------------------------------------------------------
    # Posting
    # ------------------------------------------------------------------

    async def post_forecast(self, question: Question, forecast: Forecast) -> None:
        if not settings.posting_allowed():
            raise PostingIsOff("ALLOW_POSTING isn't on for this run")
        number = question.question_id
        if question.kind == BINARY:
            assert forecast.probability is not None
            await _in_thread(
                self._client.post_binary_question_prediction, number, forecast.probability
            )
        elif question.kind == CHOICE:
            assert forecast.options is not None
            await _in_thread(
                self._client.post_multiple_choice_question_prediction, number, forecast.options
            )
        else:
            assert forecast.curve is not None
            await _in_thread(
                self._client.post_numeric_question_prediction, number, forecast.curve
            )

    async def post_comment(self, question: Question, text: str) -> None:
        """The private comment the rules require. It has to show the forecast."""
        if not settings.posting_allowed():
            raise PostingIsOff("ALLOW_POSTING isn't on for this run")
        await _in_thread(
            self._client.post_question_comment, question.post_id, text, True, True
        )


def in_round(question: Question, window: tuple[datetime, datetime] | None) -> bool:
    """Whether a MiniBench question belongs to the round the owner switched on."""
    if window is None or question.open_time is None:
        return False
    return window[0] <= question.open_time < window[1]
