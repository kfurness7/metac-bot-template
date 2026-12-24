"""
Turns the bot's view of a number or date into the exact curve Metaculus wants.

Metaculus takes a list of cumulative probabilities at fixed points across the
question's range. The first is the chance the answer falls below the range, the last is
the chance it lands at or under the top. Its rules: always rising a little, never
jumping too much at once, and exactly 0 or 1 at a closed end.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from statistics import NormalDist

import numpy as np
from forecasting_tools import NumericDistribution, Percentile

from bot import settings
from bot.question import DATE, Question

STRETCH = 3.5  # how much wider the "surprise" part of every curve is
_NORMAL = NormalDist()


class BadCurve(Exception):
    """The curve can't be used. The message tells the model how to fix it."""


def places(question: Question) -> np.ndarray:
    """Positions along the question's axis, from 0 (bottom) to 1 (top)."""
    return np.linspace(0, 1, question.cdf_size)


def value_at(question: Question, place: np.ndarray | float) -> np.ndarray:
    place = np.asarray(place, dtype=float)
    span = question.upper - question.lower
    if question.zero_point is None:
        return question.lower + span * place
    ratio = (question.upper - question.zero_point) / (question.lower - question.zero_point)
    return question.lower + span * (ratio**place - 1) / (ratio - 1)


def place_of(question: Question, value: np.ndarray | float) -> np.ndarray:
    return place_between(value, question.lower, question.upper, question.zero_point)


def place_between(
    value: np.ndarray | float, lower: float, upper: float, zero_point: float | None
) -> np.ndarray:
    value = np.asarray(value, dtype=float)
    if zero_point is None:
        return (value - lower) / (upper - lower)
    ratio = (upper - zero_point) / (lower - zero_point)
    inside = 1 + (value - lower) * (ratio - 1) / (upper - lower)
    return np.log(np.maximum(inside, 1e-12)) / np.log(ratio)


def grid(question: Question) -> list[float]:
    return [float(v) for v in value_at(question, places(question))]


def show(question: Question, value: float) -> str:
    if question.kind == DATE:
        moment = datetime.fromtimestamp(value, timezone.utc)
        return moment.strftime("%Y-%m-%d" if question.upper - question.lower > 10 * 86_400
                               else "%Y-%m-%d %H:%M")  # fmt: skip
    size = max(abs(question.upper), abs(question.lower), abs(value))
    digits = 0 if size >= 100_000 else 1 if size >= 1000 else 2 if size >= 10 else 4
    text = f"{value:,.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def describe(question: Question, curve: Sequence[float]) -> str:
    """The curve in words, so the model and the log can check it."""
    levels = (0.05, 0.25, 0.5, 0.75, 0.95)
    parts = [
        f"{level:.0%} {show(question, value)}"
        for level, value in zip(levels, quantiles(question, curve, levels))
    ]
    text = "Percentiles: " + ", ".join(parts)
    if question.open_lower:
        text += f". Below {show(question, question.lower)}: {curve[0]:.1%}"
    if question.open_upper:
        text += f". Above {show(question, question.upper)}: {1 - curve[-1]:.1%}"
    return text


def quantiles(question: Question, curve: Sequence[float], levels: Sequence[float]) -> list[float]:
    heights = np.maximum.accumulate(np.asarray(curve, dtype=float))
    heights = heights + np.arange(len(heights)) * 1e-12  # strictly rising, for the lookup
    return [float(v) for v in value_at(question, np.interp(levels, heights, places(question)))]


def from_percentiles(question: Question, points: Mapping[float, float]) -> np.ndarray:
    """A smooth curve through percentiles like {5: 80, 50: 100, 95: 130}."""
    pairs = sorted((float(level) / 100, float(value)) for level, value in points.items())
    levels = np.array([level for level, _ in pairs])
    values = np.array([value for _, value in pairs])
    if not np.all(np.isfinite(values)):
        raise BadCurve("Every percentile needs a normal number or date.")
    if np.any(np.diff(values) < 0):
        raise BadCurve("The percentile values must go up from the 5th to the 95th.")
    if question.zero_point is not None and np.any(values <= question.zero_point):
        values = np.maximum(values, question.zero_point + 1e-9 * abs(question.upper))
    spots = place_of(question, values)
    # Equal values mean a lump of probability there. Spread it over a sliver.
    width = 0.25 / (question.cdf_size - 1)
    for i in range(1, len(spots)):
        spots[i] = max(spots[i], spots[i - 1] + width)
    scores = np.array([_NORMAL.inv_cdf(level) for level in levels])
    x = places(question)
    z = np.interp(x, spots, scores)
    below, above = x < spots[0], x > spots[-1]
    z[below] = scores[0] + (x[below] - spots[0]) * (scores[1] - scores[0]) / (spots[1] - spots[0])
    z[above] = scores[-1] + (x[above] - spots[-1]) * (scores[-1] - scores[-2]) / (
        spots[-1] - spots[-2]
    )
    return np.array([_NORMAL.cdf(float(score)) for score in z])


def finish(question: Question, raw: Sequence[float]) -> list[float]:
    """Add room for surprises, then fit Metaculus's rules exactly."""
    curve = np.asarray(raw, dtype=float)
    if curve.shape != (question.cdf_size,) or not np.all(np.isfinite(curve)):
        raise BadCurve(f"The curve needs {question.cdf_size} ordinary numbers.")
    curve = np.clip(np.maximum.accumulate(curve), 0, 1)

    outside = (0 if question.open_lower else curve[0]) + (
        0 if question.open_upper else 1 - curve[-1]
    )
    if outside > 0.5:
        raise BadCurve(
            f"{outside:.0%} of your probability is outside the range the answer can take "
            f"({show(question, question.lower)} to {show(question, question.upper)}). "
            "Check the units and dates."
        )
    curve = _fit_ends(question, curve)

    x = places(question)
    middle = float(np.interp(0.5, curve + np.arange(len(curve)) * 1e-12, x))
    wide = _fit_ends(question, np.interp(middle + (x - middle) / STRETCH, x, curve))
    share = settings.SURPRISE_SHARE
    curve = (1 - share) * curve + share * wide

    # Metaculus insists on 1% spread evenly across the range, plus 0.1% beyond each open
    # end. We use 2%, so a badly misread question costs less. Questions with very fine
    # steps need a little more for every step to reach the official minimum.
    even = max(settings.EVEN_SHARE, 5.2e-05 * (len(x) - 1))
    low = 0.001 if question.open_lower else 0.0
    high = 0.001 if question.open_upper else 0.0
    curve = (1 - even - low - high) * curve + even * x + low

    curve = np.round(_limit_jumps(curve), 10)
    check(question, curve)
    return [float(v) for v in curve]


def _fit_ends(question: Question, curve: np.ndarray) -> np.ndarray:
    bottom = 0.0 if question.open_lower else curve[0]
    top = 1.0 if question.open_upper else curve[-1]
    if top - bottom < 1e-6:
        raise BadCurve("The curve has no probability inside the question's range.")
    return (curve - bottom) / (top - bottom)


def _limit_jumps(curve: np.ndarray) -> np.ndarray:
    """No single step may hold more than Metaculus allows (20% on a normal question)."""
    steps = np.diff(curve)
    limit = 0.95 * 0.2 * 200 / len(steps)
    if steps.max() <= limit:
        return curve
    total = steps.sum()
    low, high = 1.0, 2.0
    while np.minimum(limit, high * steps).sum() < total:
        high *= 2
    for _ in range(80):
        middle = (low + high) / 2
        if np.minimum(limit, middle * steps).sum() < total:
            low = middle
        else:
            high = middle
    steps = np.minimum(limit, high * steps)
    steps *= total / steps.sum()
    return np.concatenate([[curve[0]], curve[0] + np.cumsum(steps)])


def check(question: Question, curve: Sequence[float]) -> None:
    """Let the official library judge the finished curve, the way posting will."""
    try:
        NumericDistribution(
            declared_percentiles=[
                Percentile(percentile=float(height), value=value)
                for height, value in zip(curve, grid(question))
            ],
            open_upper_bound=question.open_upper,
            open_lower_bound=question.open_lower,
            upper_bound=question.upper,
            lower_bound=question.lower,
            zero_point=question.zero_point,
            cdf_size=question.cdf_size,
            standardize_cdf=True,
            strict_validation=True,
        )
    except ValueError as error:
        raise BadCurve(f"The curve breaks a Metaculus rule: {str(error)[:300]}") from None
    if not question.open_lower and curve[0] != 0:
        raise BadCurve("The curve has to start at 0.")
    if not question.open_upper and abs(curve[-1] - 1) > 1e-9:
        raise BadCurve("The curve has to end at 1.")
