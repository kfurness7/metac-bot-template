"""
The practice run: ten closed questions covering every type, with nothing posted.

It has no Metaculus token and never talks to Metaculus, so it can't post even by
mistake. The questions are stored in questions.json. It uses the real models, so it
costs real money, and it stops by itself at a spending limit.

This tests that the bot works and what it costs. It isn't a fair test of accuracy,
because pages it reads today may already show the answer.
"""

from __future__ import annotations

import asyncio
import json
import logging
import textwrap
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path

from forecasting_tools.data_models.data_organizer import DataOrganizer

from bot import clock, curves, settings
from bot.agent import Forecaster, Outcome, Shared
from bot.answers import Forecast
from bot.budget import make_plan
from bot.logbook import Logbook
from bot.openrouter import BadKey, OpenRouter, OutOfCredit
from bot.question import BINARY, CHOICE, Question, from_library
from bot.runner import record_of
from bot.toolbox import DATA, MARKETS, PYTHON, READ, SEARCH, Services, ToolBox

logger = logging.getLogger(__name__)

QUESTIONS = Path(__file__).with_name("questions.json")
AT_ONCE = 4
# What bot/budget.py gives a question when the season starts, with about $39 of the $47 left
# after practice and the rehearsal. So the cost here is what a season question will cost.
SEASON_ALLOWANCE = 0.108

NAMES = {
    "binary": "Yes or no",
    "multiple_choice": "Multiple choice",
    "numeric": "Number",
    "discrete": "Whole number",
    "date": "Date",
}
TOOLS = {SEARCH: "search", READ: "page", DATA: "data", MARKETS: "market prices", PYTHON: "code"}


def load_questions(hours: float = 3) -> list[Question]:
    """The practice questions, set up as if each one closes in `hours` from now."""
    found = []
    for post in json.loads(QUESTIONS.read_text()):
        source = DataOrganizer.get_question_from_post_json(post)
        for question in from_library(source, "practice"):
            found.append(
                replace(
                    question,
                    pretend_now=datetime.fromisoformat(post["asked_as_of"]),
                    close_time=clock.utc_now() + timedelta(hours=hours),
                    already_forecast=False,
                )
            )
    return found


def problem_with(question: Question, forecast: Forecast) -> str | None:
    """Check an answer again, separately from the code that made it."""
    if question.kind == BINARY:
        if forecast.probability is None or not 0.01 <= forecast.probability <= 0.99:
            return "the chance isn't between 1% and 99%"
    elif question.kind == CHOICE:
        chances = forecast.options or {}
        if set(chances) != set(question.options):
            return "the options don't match"
        if abs(sum(chances.values()) - 1) > 1e-6 or min(chances.values()) <= 0:
            return "the chances don't add up to 100%"
    else:
        try:
            curves.check(question, forecast.curve or [])
        except (curves.BadCurve, ValueError) as error:
            return str(error)
    return None


@dataclass
class Row:
    question: Question
    outcome: Outcome | None = None
    problem: str = ""
    refused: Counter = field(default_factory=Counter)  # tool calls past a limit

    @property
    def passed(self) -> bool:
        return self.outcome is not None and self.outcome.forecast is not None and not self.problem


class PracticeRun:
    def __init__(
        self,
        router: OpenRouter,
        services: Services,
        logbook: Logbook,
        setup: str,
        spending_limit: float,
        only: int | None = None,
    ):
        self.router = router
        self.services = services
        self.logbook = logbook
        self.setup = setup
        self.spending_limit = spending_limit
        questions = load_questions()
        self.rows = [Row(question) for question in questions[: only or len(questions)]]
        self.all_ten = len(self.rows) == len(questions)
        self.shared = Shared(router)
        self._running = 0
        self._change = asyncio.Condition()

    async def go(self) -> None:
        await self.services.python.prepare()
        await asyncio.gather(*(self._one(row) for row in self.rows))

    async def _one(self, row: Row) -> None:
        if not await self._may_start():
            row.problem = "skipped, to stay under the practice run's spending limit"
            return
        try:
            await self._answer(row)
        finally:
            async with self._change:
                self._running -= 1
                self._change.notify_all()

    async def _may_start(self) -> bool:
        """Wait for a free place. Start only if the dearest possible question would still fit."""

        def fits() -> bool:
            most = (self._running + 1) * settings.MOST_ONE_QUESTION_CAN_COST
            return self.router.usage.cost + most <= self.spending_limit

        async with self._change:
            await self._change.wait_for(
                lambda: self._running == 0 or (self._running < AT_ONCE and fits())
            )
            if not fits():
                return False
            self._running += 1
            return True

    async def _answer(self, row: Row) -> None:
        box = ToolBox(row.question, self.services)
        plan = make_plan(SEASON_ALLOWANCE, self.setup)
        row.refused = box.refused
        try:
            row.outcome = await Forecaster(row.question, self.shared, box, plan).run()
        except (OutOfCredit, BadKey) as error:
            row.problem = f"OpenRouter refused: {error}"
            return
        except Exception as error:
            logger.exception("Practice question %s broke", row.question.question_id)
            row.problem = f"the bot broke ({type(error).__name__})"
            return
        self.logbook.add(record_of(row.outcome, box, self.setup))
        if row.outcome.forecast is None:
            row.problem = "; ".join(row.outcome.problems[-2:]) or "no answer"
        else:
            row.problem = problem_with(row.question, row.outcome.forecast) or ""
        logger.info("Practice question %s done", row.question.question_id)

    # ------------------------------------------------------------------

    @property
    def average_cost(self) -> float:
        done = [row.outcome.cost for row in self.rows if row.outcome]
        return sum(done) / len(done) if done else 0.0

    @property
    def passed(self) -> bool:
        return all(row.passed for row in self.rows)

    def report(self) -> str:
        usage = self.router.usage
        good = sum(row.passed for row in self.rows)
        lines = [
            f"# Practice run, setup {self.setup}: {good} of {len(self.rows)} answers are valid",
            "",
            "Nothing was posted. These questions closed long ago.",
            "",
            f"- **Average cost: {100 * self.average_cost:.1f} cents a question** "
            f"(total ${usage.cost:.2f})",
            f"- **Replies cut off for length: {self._cut_off()}**",
            f"- {usage.flex_served} replies came at the half price and {usage.normal_calls} at "
            f"normal prices. Flex was busy {usage.flex_refused} time(s).",
        ]
        if usage.wrong_tier:
            lines.append(f"- {usage.wrong_tier} flex request(s) were served at another tier.")
        lines += self._limits()
        lines += self._work()
        search = self.services.searcher.usage
        lines.append(
            f"- Free search credit used: ${search.free_credit_used:.3f} for {search.searches} "
            f"searches and {search.pages} saved pages"
            + (f". Tavily answered {search.backup_answers} of them." if search.backup_answers else "")
        )
        for problem, count in search.problems.items():
            lines.append(f"- Search problem ({count}x): {problem}")
        lines += ["", self._verdict(), ""]
        lines += [
            "| # | Type | Question | Forecast | Real answer | Cost | Time | Searches, pages, code "
            "| Result |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for number, row in enumerate(self.rows, start=1):
            question, outcome = row.question, row.outcome
            forecast = outcome.forecast if outcome else None
            tools = [t["tool"] for t in outcome.tools] if outcome else []
            lines.append(
                "| "
                + " | ".join(
                    _cell(text)
                    for text in (
                        str(number),
                        NAMES.get(question.kind, question.kind),
                        textwrap.shorten(question.title, 90, placeholder=" ..."),
                        _short(question, forecast) if forecast else "none",
                        _real(question),
                        f"{100 * outcome.cost:.1f}¢" if outcome else "0",
                        f"{outcome.seconds / 60:.0f} min" if outcome else "",
                        f"{tools.count(SEARCH)}, {tools.count(READ)}, {tools.count(PYTHON)}",
                        "valid" if row.passed else f"**{row.problem}**",
                    )
                )
                + " |"
            )
        lines += [
            "",
            "This checks that the bot works and what it costs. It doesn't measure accuracy, "
            "because pages it read today may already show the answer.",
        ]
        others = sorted({row.outcome.how for row in self.rows if row.outcome} - {f"setup {self.setup}"})
        if others:
            lines += ["", f"Some answers came from elsewhere: {', '.join(others)}."]
        return "\n".join(lines) + "\n"

    def _cut_off(self) -> str:
        done = [(n, row.outcome) for n, row in enumerate(self.rows, start=1) if row.outcome]
        replies = sum("complete" in turn for _, outcome in done for turn in outcome.turns)
        count = sum(outcome.cut_off for _, outcome in done)
        where = ", ".join(str(n) for n, outcome in done if outcome.cut_off)
        return f"{count} of {replies}" + (f" (question {where})" if where else "")

    def _limits(self) -> list[str]:
        """What ended the research. It shows which limits are worth raising."""
        ended = Counter(
            row.outcome.research_ended or "the main model failed" for row in self.rows if row.outcome
        )
        refused = sum((row.refused for row in self.rows), Counter())
        why = ", ".join(f"{reason} ({n})" for reason, n in ended.most_common())
        which = ", ".join(f"{TOOLS.get(name, name)} {n}" for name, n in refused.most_common())
        return [
            f"- Why research ended: {why or 'it never started'}",
            f"- Tool calls refused at a limit: {f'{refused.total()} ({which})' if which else 'none'}",
        ]

    def _work(self) -> list[str]:
        """What an average question took. The cache is what keeps long research affordable."""
        done = [row.outcome for row in self.rows if row.outcome]
        turns = [turn for outcome in done for turn in outcome.turns if "tokens" in turn]
        if not turns:
            return []
        tokens = sum((Counter(turn["tokens"]) for turn in turns), Counter())
        calls = sum(entry["tool"] in TOOLS for outcome in done for entry in outcome.tools)
        return [
            f"- An average question took {len(turns) / len(done):.1f} replies and "
            f"{calls / len(done):.1f} tool calls. The model read "
            f"{tokens['input'] / len(done):,.0f} tokens, "
            f"{tokens['cached'] / max(1, tokens['input']):.0%} of them cheaply from the cache, and "
            f"wrote {tokens['output'] / len(done):,.0f}, "
            f"{tokens['reasoning'] / max(1, tokens['output']):.0%} of them while thinking."
        ]

    def _verdict(self) -> str:
        if not self.passed:
            return "**Not ready.** Send this page to Claude before going further."
        cents = 100 * self.average_cost
        if self.setup == "D" and self.average_cost > settings.SETUP_D_MAX_AVERAGE:
            return (
                f"**Works, but too expensive.** {cents:.1f} cents is over the 11-cent limit for "
                "setup D. Show this page to Claude. Either the research limits come down a little "
                "or setup C takes over."
            )
        if self.all_ten and self.average_cost < settings.SPARE_MONEY_BELOW:
            return (
                f"**Passed, with money to spare.** {cents:.1f} cents is under 9, so part of the "
                "budget would go unused. Show this page to Claude and decide what it should buy. "
                "Nothing changes by itself."
            )
        return "**Passed.** Every answer is valid and the cost is within budget."


def _cell(text: str) -> str:
    return " ".join(text.replace("|", "/").split())


def _short(question: Question, forecast: Forecast) -> str:
    if question.kind == BINARY:
        return f"{forecast.probability:.0%} yes"
    if question.kind == CHOICE:
        name, chance = max((forecast.options or {}).items(), key=lambda item: item[1])
        return f"{name}: {chance:.0%}"
    low, middle, high = curves.quantiles(question, forecast.curve or [], (0.05, 0.5, 0.95))
    return (
        f"{curves.show(question, middle)} ({curves.show(question, low)} to "
        f"{curves.show(question, high)})"
    )


def _real(question: Question) -> str:
    answer = question.resolution or "not recorded"
    fixed = {"above_upper_bound": "above the range", "below_lower_bound": "below the range"}
    if answer in fixed:
        return fixed[answer]
    if question.kind == "date":
        return answer[:10]
    return answer
