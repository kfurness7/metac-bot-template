"""
The private comment posted with every forecast.

It follows the layout of the official template, so Metaculus's review tool can read it.
"""

from __future__ import annotations

import re

from bot.agent import Outcome
from bot.metaculus import id_line

LONGEST = 20_000


def _plain(text: str) -> str:
    """Headings inside the text would confuse the review tool."""
    return re.sub(r"^\s*#+\s*", "", text, flags=re.MULTILINE).strip()


def _line(text: str) -> str:
    return _plain(" ".join(text.split()))[:200]


def write_comment(outcome: Outcome) -> str:
    forecast = outcome.forecast
    assert forecast is not None
    cited = set(re.findall(r"\bS\d+\b", forecast.reasoning))
    listed = [s for s in outcome.sources if s[0] in cited] or outcome.sources[:5]
    lines = [
        "# SUMMARY",
        f"*Question*: {outcome.question.title}",
        id_line(outcome.question),
        f"*Final Prediction*: {forecast.headline}",
        f"*Total Cost*: ${outcome.cost:.4f}",
        f"*Time Spent*: {outcome.seconds / 60:.2f} minutes",
        "",
        "## Report 1 Summary",
        "### Forecasts",
        f"*Forecaster 1*: {forecast.headline}",
        "",
        "# RESEARCH",
        *(f"- [{mark}] {_line(title) or 'Untitled'}: {url}" for mark, title, url in listed),
        "" if listed else "No outside sources were used.",
        "# FORECASTS",
        "## R1: Forecaster 1 Reasoning",
        _plain(forecast.reasoning),
    ]
    if forecast.notes:
        lines += ["", "Limits applied: " + " ".join(forecast.notes)]
    return "\n".join(lines)[:LONGEST]
