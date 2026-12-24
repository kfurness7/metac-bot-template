"""
Helpers available inside run_python. Each save_... call replaces the last one.

    Q                        the question: lower, upper, units, kind, days_left
    load("name")             a data file fetched with get_data, as a pandas Series
    changes(series, days)    past changes over a span of days (add logs=True for ratios)
    save_samples(x)          forecast from simulated outcomes
    save_cdf(f)              forecast from a function f(x) = P(outcome <= x)
    save_percentiles({5: a, 50: b, 95: c})
    mix([(0.8, a), (0.2, b)])  blend scipy distributions or sample arrays into one f(x)
"""

import json
import math
import re
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "Q", "changes", "load", "mix", "np", "pd", "save_cdf", "save_percentiles",
    "save_samples", "stats",
]  # fmt: skip

MARK = "@@FORECAST@@"
Q: dict = {}


def _set_question(question: dict) -> None:
    Q.clear()
    Q.update(question)


def _grid() -> np.ndarray:
    grid = np.asarray(Q.get("grid") or [], dtype=float)
    if grid.size < 2:
        raise ValueError("This question isn't a number or date question, so there's nothing to save.")
    return grid


def _numbers(values) -> np.ndarray:
    """Plain numbers, or dates turned into the seconds the question's scale uses."""

    def one(value):
        if isinstance(value, str):
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if isinstance(value, (np.datetime64, pd.Timestamp)):
            value = pd.Timestamp(value).to_pydatetime()
        if isinstance(value, date) and not isinstance(value, datetime):
            value = datetime(value.year, value.month, value.day)
        if isinstance(value, datetime):
            if value.tzinfo is None:
                value = value.replace(tzinfo=timezone.utc)
            return value.timestamp()
        return float(value)

    array = np.asarray(values)
    if array.dtype.kind in "iuf":
        return array.astype(float).ravel()
    return np.array([one(v) for v in np.asarray(values, dtype=object).ravel()], dtype=float)


def _save(cdf) -> None:
    cdf = np.asarray(cdf, dtype=float)
    if not np.all(np.isfinite(cdf)):
        raise ValueError("The distribution has missing or infinite values.")
    if np.any(np.diff(cdf) < -1e-9) or cdf.min() < -1e-9 or cdf.max() > 1 + 1e-9:
        raise ValueError("That isn't a cumulative distribution: it must rise from 0 to 1.")
    if cdf[-1] - cdf[0] < 1e-6 and 0.001 < cdf[0] < 0.999:
        raise ValueError("The distribution puts nothing inside the question's range.")
    print(f"\n{MARK}{json.dumps([round(float(v), 9) for v in np.clip(cdf, 0, 1)])}")


def save_cdf(function) -> None:
    function = getattr(function, "cdf", function)
    grid = _grid()
    heights = [float(function(x)) for x in grid]
    # The first number is the chance of landing strictly below the range, so an answer
    # exactly at the bottom (zero events, say) isn't thrown away.
    heights[0] = float(function(grid[0] - 1e-9 * (grid[-1] - grid[0])))
    _save(heights)


def _sample_cdf(samples):
    samples = np.sort(_numbers(samples))
    samples = samples[np.isfinite(samples)]
    if samples.size < 20:
        raise ValueError("Give at least 20 samples.")
    if samples.size > 20_000:
        samples = np.quantile(samples, (np.arange(20_000) + 0.5) / 20_000)
    if Q.get("kind") == "discrete":
        return lambda x: float(np.searchsorted(samples, x, side="right")) / samples.size
    spread = min(samples.std(), (np.quantile(samples, 0.75) - np.quantile(samples, 0.25)) / 1.34)
    width = 0.9 * (spread or samples.std()) * samples.size ** -0.2
    if width <= 0:
        return lambda x: float(np.searchsorted(samples, x, side="right")) / samples.size
    return lambda x: float(stats.norm.cdf((x - samples) / width).mean())


def save_samples(samples) -> None:
    save_cdf(_sample_cdf(samples))


def save_percentiles(points: dict) -> None:
    items = sorted((float(k), v) for k, v in points.items())
    levels = np.array([k for k, _ in items])
    if levels.max() > 1:
        levels = levels / 100
    values = _numbers([v for _, v in items])
    if len(levels) < 3 or levels[0] <= 0 or levels[-1] >= 1:
        raise ValueError("Give at least 3 percentiles strictly between 0 and 100.")
    if np.any(np.diff(values) <= 0):
        raise ValueError("Percentile values must increase.")
    if Q.get("zero_point") is not None and values[0] <= Q["zero_point"]:
        raise ValueError("Every value must be above the bottom of the question's scale.")
    scores = stats.norm.ppf(levels)
    zero = Q.get("zero_point")
    if zero is not None:  # the question's scale is logarithmic
        values = np.log(values - zero)

    def cdf(x: float) -> float:
        if zero is not None:
            x = np.log(max(x - zero, 1e-300))
        if x < values[0]:
            z = scores[0] + (x - values[0]) * (scores[1] - scores[0]) / (values[1] - values[0])
        elif x > values[-1]:
            z = scores[-1] + (x - values[-1]) * (scores[-1] - scores[-2]) / (values[-1] - values[-2])
        else:
            z = np.interp(x, values, scores)
        return float(stats.norm.cdf(z))

    save_cdf(cdf)


def mix(parts):
    total = sum(weight for weight, _ in parts)
    functions = [
        (weight / total, part.cdf if hasattr(part, "cdf") else part if callable(part) else _sample_cdf(part))
        for weight, part in parts
    ]
    return lambda x: float(sum(weight * float(function(x)) for weight, function in functions))


def load(name: str) -> pd.Series:
    """A saved data file as a Series indexed by date."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    files = {f.stem.lower(): f for f in Path("/data").glob("*.csv")}
    path = files.get(safe.lower().removesuffix(".csv"))
    if path is None:
        raise ValueError(f"No data file called {name}. Available: {sorted(files) or 'none'}")
    frame = pd.read_csv(path, parse_dates=[0], index_col=0)
    return pd.to_numeric(frame.iloc[:, 0], errors="coerce").dropna()


def changes(series: pd.Series, days: float, logs: bool = False) -> np.ndarray:
    """Every past change over a span of `days` calendar days."""
    series = series.dropna().sort_index()
    then = series.copy()
    then.index = then.index + pd.Timedelta(days=days)
    before = then.reindex(series.index, method="ffill", tolerance=pd.Timedelta(days=max(5, days / 3)))
    now, before = series[before.notna()], before.dropna()
    if logs:
        if (series <= 0).any():
            raise ValueError("logs=True needs values above zero.")
        return np.log(now.to_numpy() / before.to_numpy())
    result = now.to_numpy() - before.to_numpy()
    return result[np.isfinite(result)]


assert math  # available to code that forgets to import it
