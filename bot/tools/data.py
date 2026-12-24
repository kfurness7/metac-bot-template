"""
Free number history: FRED for economic series, Yahoo Finance for market prices.

Each fetch does two things. It shows the model the latest values and how far the series
has actually moved over the time left on the question, and it saves the full history as
a file the locked Python box can read.
"""

from __future__ import annotations

import asyncio
import csv
import io
import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from bot.tools.web import Browser, WebError

logger = logging.getLogger(__name__)

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
YEARS = 6
RECENT_YEARS = 2


class DataError(Exception):
    """No data. The message is safe to show the model."""


@dataclass
class History:
    source: str
    name: str
    dates: list[date]
    values: np.ndarray

    @property
    def file_name(self) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]", "_", self.name)

    @property
    def latest(self) -> float:
        return float(self.values[-1])

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        folder.chmod(0o755)  # the box runs as a different, powerless user
        path = folder / f"{self.file_name}.csv"
        with path.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["date", "value"])
            writer.writerows((d.isoformat(), repr(float(v))) for d, v in zip(self.dates, self.values))
        path.chmod(0o644)

    def summary(self, days_ahead: float | None) -> str:
        last = [
            f"{d.isoformat()}: {_show(v)}" for d, v in zip(self.dates[-10:], self.values[-10:])
        ]
        year_ago = self.dates[-1] - timedelta(days=365)
        year = self.values[[d >= year_ago for d in self.dates]]
        lines = [
            f"{self.source} {self.name}: {len(self.values)} values, {self.dates[0]} to "
            f"{self.dates[-1]}. Latest {_show(self.latest)} on {self.dates[-1]}.",
            "Recent: " + ", ".join(last),
            f"Last 12 months: low {_show(year.min())}, high {_show(year.max())}.",
        ]
        if days_ahead and (moves := self.moves(days_ahead)) is not None:
            span, count, points, first = moves
            lines.append(
                f"Past changes over {span} days ({count} overlapping cases since {first}): "
                + ", ".join(f"{level}% {_show(value, sign=True)}" for level, value in points)
            )
        lines.append(f'In run_python: load("{self.file_name}")')
        return "\n".join(lines)

    def moves(
        self, days_ahead: float
    ) -> tuple[int, int, list[tuple[int, float]], date] | None:
        """Percentiles of past changes over about the same number of days."""
        ordinals = np.array([d.toordinal() for d in self.dates])
        if len(ordinals) < 12:
            return None
        spacing = float(np.median(np.diff(ordinals)))
        span = max(1, round(max(days_ahead, spacing)))
        start = np.searchsorted(ordinals, ordinals[-1] - 365 * max(RECENT_YEARS, spacing / 4))
        ends = np.arange(max(start, 1), len(ordinals))
        begins = np.searchsorted(ordinals, ordinals[ends] - span, side="right") - 1
        usable = begins >= 0
        usable &= ordinals[ends] - ordinals[np.maximum(begins, 0)] <= span + max(5, 1.5 * spacing)
        usable &= begins < ends
        if usable.sum() < 10:
            return None
        change = self.values[ends[usable]] - self.values[begins[usable]]
        levels = (5, 25, 50, 75, 95)
        return (
            span,
            int(usable.sum()),
            list(zip(levels, np.percentile(change, levels))),
            self.dates[int(begins[usable][0])],
        )


def _show(value: float, sign: bool = False) -> str:
    value = float(value)
    size = abs(value)
    digits = 0 if size >= 100_000 else 2 if size >= 100 else 3 if size >= 1 else 5
    text = f"{value:{'+' if sign else ''},.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _finish(source: str, name: str, rows: list[tuple[date, float]]) -> History:
    clean = sorted({d: v for d, v in rows if np.isfinite(v)}.items())
    if len(clean) < 2:
        raise DataError(f"{source} has no usable numbers for {name}")
    return History(source, name, [d for d, _ in clean], np.array([v for _, v in clean]))


class DataTool:
    def __init__(self, browser: Browser, fred_url: str = FRED_URL):
        self._browser = browser
        self._fred_url = fred_url

    async def fetch(self, source: str, name: str, as_of: datetime | None = None) -> History:
        """`as_of` is for practice on closed questions: it hides later values."""
        source, name = source.strip().lower(), name.strip()
        if not name or len(name) > 40:
            raise DataError("give one series ID or ticker")
        if source == "fred":
            return await self._fred(name.upper(), as_of)
        if source == "yahoo":
            return await self._yahoo(name.upper(), as_of)
        raise DataError("source has to be fred or yahoo")

    async def _fred(self, name: str, as_of: datetime | None) -> History:
        end = (as_of or datetime.now(timezone.utc)).date()
        params = {
            "id": name,
            "cosd": (end - timedelta(days=365 * YEARS)).isoformat(),
            "coed": end.isoformat(),
        }
        try:
            page = await self._browser.get(self._fred_url, params=params, timeout=40)
        except WebError as error:
            if "404" in str(error) or "400" in str(error):
                raise DataError(
                    f"FRED has no series called {name}. Search for the right series ID."
                ) from None
            raise DataError(f"FRED didn't answer: {error}") from None
        rows = []
        reader = csv.reader(io.StringIO(page.body.decode("utf-8", errors="replace")))
        next(reader, None)
        for row in reader:
            try:
                rows.append((date.fromisoformat(row[0]), float(row[1])))
            except (ValueError, IndexError):
                continue  # FRED leaves holidays blank
        return _finish("FRED", name, rows)

    async def _yahoo(self, name: str, as_of: datetime | None) -> History:
        try:
            async with asyncio.timeout(45):
                rows = await asyncio.to_thread(_yahoo_closes, name, as_of)
        except TimeoutError:
            raise DataError("Yahoo Finance took too long to answer") from None
        except Exception as error:  # yfinance raises many kinds of errors
            logger.info("Yahoo failed: %s", type(error).__name__)
            raise DataError(f"Yahoo Finance has nothing for {name} right now") from None
        if not rows:
            raise DataError(f"Yahoo Finance has no prices for {name}. Check the ticker.")
        return _finish("Yahoo", name, rows)


def _yahoo_closes(name: str, as_of: datetime | None) -> list[tuple[date, float]]:
    import yfinance

    end = (as_of or datetime.now(timezone.utc)).date()
    table = yfinance.Ticker(name).history(
        start=(end - timedelta(days=365 * YEARS)).isoformat(),
        end=(end + timedelta(days=0 if as_of else 1)).isoformat(),
        interval="1d",
        auto_adjust=False,
    )
    if table is None or table.empty:
        return []
    return [(stamp.date(), float(value)) for stamp, value in table["Close"].items()]
