"""One question, in the form the rest of the bot uses."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit

from forecasting_tools import (
    BinaryQuestion,
    ConditionalQuestion,
    DateQuestion,
    DiscreteQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)
from forecasting_tools.data_models.questions import QuestionState

from bot import clock
from bot.tools.web import on_blocked_site

BINARY, CHOICE, NUMERIC, DISCRETE, DATE = (
    "binary", "multiple_choice", "numeric", "discrete", "date",
)  # fmt: skip


class Unsupported(Exception):
    """A question the bot can't answer."""


@dataclass(frozen=True)
class Question:
    post_id: int
    question_id: int
    kind: str
    title: str
    url: str
    background: str = ""
    criteria: str = ""
    fine_print: str = ""
    group_option: str = ""
    open_time: datetime | None = None
    close_time: datetime | None = None
    resolve_time: datetime | None = None
    already_forecast: bool = False
    is_open: bool = True
    contest: str = ""
    options: tuple[str, ...] = ()
    unit: str = ""
    lower: float = 0.0
    upper: float = 1.0
    open_lower: bool = False
    open_upper: bool = False
    nominal_lower: float | None = None
    nominal_upper: float | None = None
    zero_point: float | None = None
    cdf_size: int = 201
    # Practice only. `pretend_now` is the moment the question is asked "as of".
    pretend_now: datetime | None = None
    resolution: str | None = field(default=None, repr=False)

    @property
    def is_number(self) -> bool:
        return self.kind in {NUMERIC, DISCRETE, DATE}

    def now(self) -> datetime:
        return self.pretend_now or clock.utc_now()

    def time_left(self) -> timedelta:
        """Real time until answers stop counting."""
        if self.close_time is None:
            return timedelta(days=1)
        return self.close_time - clock.utc_now()

    def days_to_resolution(self) -> float | None:
        if self.resolve_time is None:
            return None
        return max(0.0, (self.resolve_time - self.now()).total_seconds() / 86_400)

    def named_sources(self) -> list[str]:
        """Web addresses the question itself gives as its source, best first."""
        found: list[str] = []
        for text in (self.criteria, self.fine_print):
            for url in re.findall(r"https?://[^\s<>\"'\]\)}|]+", text.replace("\\", "")):
                url = url.rstrip(".,;:*_")
                if urlsplit(url).hostname and not on_blocked_site(url) and url not in found:
                    found.append(url)
        return found


def _utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    # The library returns its own date class; a plain one behaves predictably.
    return datetime.fromtimestamp(value.timestamp(), timezone.utc)


def _stamp(value: datetime | float) -> float:
    if isinstance(value, datetime):
        utc = _utc(value)
        assert utc is not None
        return utc.timestamp()
    return float(value)


def from_library(source: MetaculusQuestion, contest: str = "") -> list[Question]:
    """
    Turn a forecasting-tools question into ours. Conditional questions become two
    questions, one for each outcome of the condition, because both need an answer.
    """
    if isinstance(source, ConditionalQuestion):
        parts = from_library(source.question_yes, contest) + from_library(
            source.question_no, contest
        )
        post_id = source.id_of_post or parts[0].post_id
        return [replace(part, post_id=post_id) for part in parts]

    if source.id_of_post is None or source.id_of_question is None:
        raise Unsupported("the question has no ID")
    shared = dict(
        post_id=source.id_of_post,
        question_id=source.id_of_question,
        title=source.question_text.strip(),
        url=source.page_url or f"https://www.metaculus.com/questions/{source.id_of_post}",
        background=(source.background_info or "").strip(),
        criteria=(source.resolution_criteria or "").strip(),
        fine_print=(source.fine_print or "").strip(),
        group_option=(source.group_question_option or "").strip(),
        open_time=_utc(source.open_time),
        close_time=_utc(source.close_time),
        resolve_time=_utc(source.scheduled_resolution_time),
        already_forecast=bool(source.already_forecasted),
        is_open=source.state in (None, QuestionState.OPEN),
        contest=contest,
        unit=(source.unit_of_measure or "").strip(),
        resolution=source.resolution_string,
    )
    if isinstance(source, BinaryQuestion):
        return [Question(kind=BINARY, **shared)]
    if isinstance(source, MultipleChoiceQuestion):
        if len(source.options) < 2:
            raise Unsupported("a multiple-choice question with fewer than two options")
        return [Question(kind=CHOICE, options=tuple(source.options), **shared)]
    if isinstance(source, (NumericQuestion, DateQuestion)):
        kind = (
            DATE if isinstance(source, DateQuestion)
            else DISCRETE if isinstance(source, DiscreteQuestion)
            else NUMERIC
        )  # fmt: skip
        nominal = (
            getattr(source, "nominal_lower_bound", None),
            getattr(source, "nominal_upper_bound", None),
        )
        return [
            Question(
                kind=kind,
                lower=_stamp(source.lower_bound),
                upper=_stamp(source.upper_bound),
                open_lower=source.open_lower_bound,
                open_upper=source.open_upper_bound,
                nominal_lower=nominal[0],
                nominal_upper=nominal[1],
                zero_point=source.zero_point,
                cdf_size=source.cdf_size or 201,
                **shared,
            )
        ]
    raise Unsupported(f"unknown question type {type(source).__name__}")
