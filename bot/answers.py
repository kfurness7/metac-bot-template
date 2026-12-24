"""
The answer form, and the guards every answer has to pass.

A hard problem (a missing option, a curve that breaks the rules) always goes back to the
model. A soft check (an extreme number, a suspicious unit) goes back once, with the
reason. If the model still holds its view, the answer is accepted within fixed limits.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from bot import curves, settings
from bot.question import BINARY, CHOICE, DATE, Question
from bot.tools.data import History
from bot.tools.pages import ReadPage

logger = logging.getLogger(__name__)

SUBMIT = "submit_forecast"
LEVELS = (5, 10, 25, 50, 75, 90, 95)
STATUSES = ("undecided", "looks_decided", "officially_confirmed")


class SendBack(Exception):
    """The answer isn't accepted yet. The message goes to the model."""


@dataclass
class Forecast:
    kind: str
    reasoning: str
    headline: str
    probability: float | None = None
    options: dict[str, float] | None = None
    curve: list[float] | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class Evidence:
    """What this run has actually seen. The guards trust this, not the model's word."""

    pages: list[ReadPage] = field(default_factory=list)
    histories: list[History] = field(default_factory=list)
    saved_curve: list[float] | None = None


# --------------------------------------------------------------------------
# The form
# --------------------------------------------------------------------------


def submit_tool(question: Question) -> dict:
    text = {"type": "string"}
    fields: dict[str, Any] = {
        "reasoning": {
            **text,
            "description": (
                "4 to 8 plain sentences: the base rate, what moved you away from it, the best "
                "case for the other side, and what could still change. Cite sources like [S3]."
            ),
        },
        "status": {
            "type": "string",
            "enum": list(STATUSES),
            "description": (
                "undecided: the outcome can still go either way. looks_decided: it seems settled "
                "but the question's official source hasn't confirmed it. officially_confirmed: "
                "you read the question's official source and it states the result."
            ),
        },
        "confirmation_url": {
            **text,
            "description": "The official page that states the result. Empty unless confirmed.",
        },
        "confirmation_quote": {
            **text,
            "description": "The exact words on that page that state the result. Empty otherwise.",
        },
    }
    if question.kind == BINARY:
        fields["probability_percent"] = {
            "type": "number",
            "description": "Chance of Yes in percent, 0 to 100. Write 30 for 30%, not 0.3.",
        }
    elif question.kind == CHOICE:
        fields["probabilities"] = {
            "type": "array",
            "description": "One entry per option, in percent, adding up to 100.",
            "items": {
                "type": "object",
                "properties": {
                    "option": {"type": "string", "enum": list(question.options)},
                    "percent": {"type": "number"},
                },
                "required": ["option", "percent"],
                "additionalProperties": False,
            },
        }
    else:
        kind = text if question.kind == DATE else {"type": "number"}
        unit = "dates like 2027-02-14" if question.kind == DATE else (question.unit or "numbers")
        fields["percentiles"] = {
            "type": "object",
            "description": (
                f"Your percentiles, as {unit}, on the question's own scale. "
                "p5 means a 5% chance the answer is lower."
            ),
            "properties": {f"p{level}": kind for level in LEVELS},
            "required": [f"p{level}" for level in LEVELS],
            "additionalProperties": False,
        }
        fields["use_saved_curve"] = {
            "type": "boolean",
            "description": (
                "true to use the curve you last saved in run_python (more precise). The "
                "percentiles are then only a cross-check."
            ),
        }
        if question.kind != DATE:
            fields["latest_value"] = {
                "type": "number",
                "description": (
                    "The latest known value of the thing being asked about, in the question's "
                    "units. 0 if there isn't one."
                ),
            }
    return {
        "type": "function",
        "name": SUBMIT,
        "description": "Hand in your final forecast. This ends your work on the question.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        },
    }


# --------------------------------------------------------------------------
# Checking an answer
# --------------------------------------------------------------------------


class Examiner:
    """Checks answers to one question and remembers which soft checks were raised."""

    def __init__(self, question: Question, evidence: Evidence, lenient: bool = False):
        """`lenient` skips the soft checks, for when there's no time or money to discuss."""
        self.question = question
        self.evidence = evidence
        self.lenient = lenient
        self.raised: list[str] = []

    def examine(self, answer: dict) -> Forecast:
        reasoning = str(answer.get("reasoning") or "").strip()
        if len(reasoning) < 40:
            raise SendBack("Not accepted: fill in the reasoning field with a few sentences.")
        if self.question.kind == BINARY:
            forecast = self._binary(answer)
        elif self.question.kind == CHOICE:
            forecast = self._choice(answer)
        else:
            forecast = self._number(answer)
        forecast.reasoning = reasoning
        return forecast

    def _once(self, name: str, message: str) -> None:
        if self.lenient or name in self.raised:
            return
        self.raised.append(name)
        raise SendBack(message)

    # ------------------------------------------------------------------

    def _confirmed(self, answer: dict) -> bool:
        """
        True only if the quoted words really are on a page this run read, and that page
        belongs to a source the question itself names.
        """
        if answer.get("status") != "officially_confirmed":
            return False
        quote = _plain(str(answer.get("confirmation_quote") or ""))
        if len(quote) < 20:
            return False
        official = {_site(url) for url in self.question.named_sources()} - {""}
        return any(
            _site(page.url) in official and quote in _plain(page.text)
            for page in self.evidence.pages
        )

    def _settled_check(self, percent: float) -> None:
        days = self.question.days_to_resolution()
        left = f"in the {days:.0f} days left" if days and days >= 1 else "before it resolves"
        self._once(
            "settled",
            f"Not accepted yet: {percent:.0f}% treats this as all but settled, and wrongly "
            "treating an open question as settled is the costliest mistake you can make. Check: "
            "(1) Has exactly what the criteria describe already happened, inside the window, "
            "according to the named source? A plan, a deadline, a pattern or an early step isn't "
            f"the event. (2) What could still change {left}? (3) Could the fine print point the "
            "other way? Then submit again, with the same number if you still hold it.",
        )

    def _binary(self, answer: dict) -> Forecast:
        percent = _number(answer.get("probability_percent"))
        if percent is None or not 0 <= percent <= 100:
            raise SendBack("Not accepted: probability_percent has to be between 0 and 100.")
        if 0 < percent < 1:
            self._once(
                "percent",
                f"Not accepted yet: {percent} means {percent} percent. If you meant "
                f"{percent:.0%}, write {percent * 100:g}. Otherwise submit it again.",
            )
        if percent < 5 or percent > 95:
            self._settled_check(max(percent, 100 - percent))
        confirmed = self._confirmed(answer)
        low, high = (
            (settings.CONFIRMED_FLOOR, settings.CONFIRMED_CEILING)
            if confirmed
            else (settings.YES_NO_FLOOR, settings.YES_NO_CEILING)
        )
        final = min(high, max(low, percent / 100))
        notes = []
        if abs(final - percent / 100) > 1e-9:
            notes.append(f"Moved from {percent:g}% to {final:.0%}, the limit.")
        if confirmed:
            notes.append("The official source confirms the result.")
        return Forecast(BINARY, "", f"Probability of Yes: {final:.1%}", final, notes=notes)

    def _choice(self, answer: dict) -> Forecast:
        options = self.question.options
        given: dict[str, float] = {}
        entries = answer.get("probabilities")
        for entry in entries if isinstance(entries, list) else []:
            if not isinstance(entry, dict):
                continue
            name, percent = str(entry.get("option")), _number(entry.get("percent"))
            if name not in options:
                matches = [o for o in options if o.strip().lower() == name.strip().lower()]
                if len(matches) != 1:
                    raise SendBack(f"Not accepted: '{name}' isn't one of the options.")
                name = matches[0]
            if percent is None or not 0 <= percent <= 100:
                raise SendBack(f"Not accepted: the percent for '{name}' isn't between 0 and 100.")
            if name in given:
                raise SendBack(f"Not accepted: '{name}' appears twice.")
            given[name] = percent
        missing = [option for option in options if option not in given]
        if missing:
            raise SendBack(f"Not accepted: these options are missing: {missing}")
        total = sum(given.values())
        if 0.97 <= total <= 1.03 and max(given.values()) <= 1:
            given = {name: 100 * value for name, value in given.items()}
            total *= 100
        if not 97 <= total <= 103:
            raise SendBack(f"Not accepted: the percents add up to {total:g}, not 100.")
        if max(given.values()) > 95:
            self._settled_check(max(given.values()))

        confirmed = self._confirmed(answer)
        count = len(options)
        floor = max(0.02 / (count - 1), min(settings.CHOICE_FLOOR, 0.1 / count))
        if confirmed:
            floor = min(floor, settings.CONFIRMED_CHOICE_FLOOR)
        final = with_floor([given[option] / total for option in options], floor)
        chances = dict(zip(options, final))
        top = sorted(chances.items(), key=lambda item: -item[1])
        notes = ["The official source confirms the result."] if confirmed else []
        if min(given.values()) / total < floor:
            notes.append(f"No option goes below {floor:.1%}.")
        return Forecast(
            CHOICE,
            "",
            "Probabilities: " + ", ".join(f"{name}: {value:.1%}" for name, value in top),
            options=chances,
            notes=notes,
        )

    # ------------------------------------------------------------------

    def _number(self, answer: dict) -> Forecast:
        question = self.question
        points = self._percentiles(answer.get("percentiles"))
        try:
            if answer.get("use_saved_curve"):
                saved = self.evidence.saved_curve
                if saved is None:
                    raise SendBack(
                        "Not accepted: no curve has been saved. Call one of the save_ functions "
                        "in run_python, or set use_saved_curve to false."
                    )
                raw = saved
                middle = curves.quantiles(question, raw, (0.5,))[0]
                spread = max(points[75] - points[25], (question.upper - question.lower) / 200)
                if abs(middle - points[50]) > spread:
                    self._once(
                        "mismatch",
                        "Not accepted yet: your saved curve and your percentiles disagree. The "
                        f"saved curve says {curves.describe(question, raw)}. Fix whichever is "
                        "wrong, then submit again.",
                    )
            else:
                raw = curves.from_percentiles(question, points)
            curve = curves.finish(question, raw)
        except curves.BadCurve as error:
            raise SendBack(f"Not accepted: {error}") from None

        # Judge the model's own curve. The finished one has padding that hides mistakes.
        self._range_check(raw)
        self._unit_check(answer, raw)
        self._width_check(raw)
        if question.kind == DATE:
            self._past_check(raw)
        return Forecast(question.kind, "", curves.describe(question, curve), curve=curve)

    def _percentiles(self, given: Any) -> dict[int, float]:
        given = given if isinstance(given, dict) else {}
        points = {}
        for level in LEVELS:
            raw = given.get(f"p{level}")
            value = _date(raw) if self.question.kind == DATE else _number(raw)
            if value is None:
                raise SendBack(f"Not accepted: p{level} is {raw!r}, which can't be read.")
            points[level] = value
        values = list(points.values())
        if any(b < a for a, b in zip(values, values[1:])):
            raise SendBack("Not accepted: the percentiles must go up from p5 to p95.")
        return points

    def _range_check(self, curve: Sequence[float]) -> None:
        question = self.question
        outside = (curve[0] if question.open_lower else 0) + (
            1 - curve[-1] if question.open_upper else 0
        )
        if outside > 0.6:
            self._once(
                "range",
                f"Not accepted yet: {outside:.0%} of your probability is outside the question's "
                f"range, {curves.show(question, question.lower)} to "
                f"{curves.show(question, question.upper)} {question.unit}. Ranges are usually "
                "chosen to contain the answer, so check your units and dates. Then submit again.",
            )

    def _unit_check(self, answer: dict, curve: Sequence[float]) -> None:
        latest = _number(answer.get("latest_value"))
        if self.question.kind == DATE or not latest or latest <= 0:
            return
        middle = curves.quantiles(self.question, curve, (0.5,))[0]
        if middle <= 0 or not 1 / 3 <= middle / latest <= 3:
            self._once(
                "units",
                f"Not accepted yet: your middle value is {curves.show(self.question, middle)} but "
                f"you gave {latest:g} as the latest value. Check that both use the question's "
                f"units ({self.question.unit or 'as written in the question'}) and the same "
                "definition. Then submit again.",
            )

    def _width_check(self, curve: Sequence[float]) -> None:
        """Compare the forecast's spread with how far the series has really moved."""
        days = self.question.days_to_resolution()
        if self.question.kind == DATE or days is None or days < 1:
            return
        low, middle, high = curves.quantiles(self.question, curve, (0.05, 0.5, 0.95))
        for history in self.evidence.histories:
            found = history.moves(days)
            if found is None:
                continue
            past = dict(found[2])
            usual = past[95] - past[5]
            about_this = abs(history.latest - middle) <= max(usual, 0.02 * abs(middle))
            if about_this and usual > 0 and high - low < 0.5 * usual:
                self._once(
                    "width",
                    "Not accepted yet: your 5% to 95% range is "
                    f"{curves.show(self.question, high - low)} wide, but {history.name} moved over "
                    f"a {curves.show(self.question, usual)} range in 9 of 10 past periods of about "
                    f"{found[0]} days. Widen it, or keep it if you have a real reason, then submit "
                    "again.",
                )

    def _past_check(self, raw: Sequence[float]) -> None:
        now = self.question.now().timestamp()
        place = float(curves.place_of(self.question, now))
        if not 0 < place < 1:
            return
        passed = float(np.interp(place, curves.places(self.question), np.asarray(list(raw))))
        if passed > 0.05:
            self._once(
                "past",
                f"Not accepted yet: you put {passed:.0%} on dates that have already passed. If it "
                "already happened, make sure the official source says so. Otherwise move that "
                "probability forward, then submit again.",
            )


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def with_floor(shares: list[float], floor: float) -> list[float]:
    """Raise every share to at least `floor`, taking the difference from the others."""
    shares = list(shares)
    fixed: set[int] = set()
    while True:
        low = {i for i, share in enumerate(shares) if share < floor and i not in fixed}
        if not low:
            break
        fixed |= low
        rest = sum(share for i, share in enumerate(shares) if i not in fixed)
        room = 1 - floor * len(fixed)
        shares = [floor if i in fixed else share * room / rest for i, share in enumerate(shares)]
    total = sum(shares)
    return [share / total for share in shares]


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        value = value.replace(",", "").strip().rstrip("%").lstrip("$")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _date(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) if value > 1e8 else None
    try:
        moment = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


def _plain(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub(r"[\u201c\u201d]", '"', text)
    text = re.sub(r"[\u2010-\u2015]", "-", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def _site(url: str) -> str:
    return (urlsplit(url).hostname or "").lower().removeprefix("www.")
