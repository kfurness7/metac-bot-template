"""
A live run: find open questions, answer several at once, post, and keep going until
nothing is left.

Rules it never breaks:
  * It only touches contests the owner has switched on.
  * It never answers a question twice, whatever it thinks of the first answer.
  * It posts nothing it isn't sure is valid.
  * It pays for at most a few attempts per question. A forecast that's ready but won't
    post is kept and posted later, never bought again.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta

from bot import clock, settings, watchdog
from bot.agent import Forecaster, Outcome, Shared
from bot.budget import Budget
from bot.comments import write_comment
from bot.logbook import Logbook
from bot.metaculus import Metaculus, in_round
from bot.openrouter import BadKey, ModelError, OpenRouter, OutOfCredit
from bot.question import BINARY, Question
from bot.settings import Switches
from bot.toolbox import Services, ToolBox

logger = logging.getLogger(__name__)

SMALLEST_USEFUL_CREDIT = 0.03
TOO_LATE = timedelta(seconds=45)
COMMENT_TRIES = 8


@dataclass
class Report:
    """What a run did. Safe to show in public, because it never contains a forecast."""

    answered: list[int] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # worth telling the owner
    serious: bool = False  # turns the run red
    notes: list[str] = field(default_factory=list)

    def problem(self, text: str, serious: bool = False) -> None:
        if text not in self.problems:
            logger.warning("%s", text)
            self.problems.append(text)
        self.serious = self.serious or serious


@dataclass
class _Progress:
    """How far one question has got. Each step is only ever done once."""

    question: Question
    checked: bool = False  # made sure an earlier run didn't already answer it
    paid_tries: int = 0
    box: ToolBox | None = None  # what the tries share: the money, the limits and the finds
    outcome: Outcome | None = None
    sent: bool = False  # tried to post it, whether or not that seemed to work
    posted: bool = False
    commented: bool = False
    comment_tries: int = 0
    closed: bool = False  # nothing more to do, whatever the result
    not_before: datetime | None = None


class LiveRun:
    def __init__(
        self,
        switches: Switches,
        router: OpenRouter,
        metaculus: Metaculus,
        services: Services,
        logbook: Logbook,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.switches = switches
        self.router = router
        self.metaculus = metaculus
        self.services = services
        self.logbook = logbook
        self.budget = Budget(switches.credit, switches.setup)
        self.shared = Shared(router)
        self.report = Report()
        self._sleep = sleep
        self._progress: dict[int, _Progress] = {}
        self._running: dict[int, asyncio.Task[None]] = {}
        self._slots = asyncio.Semaphore(settings.MAX_QUESTIONS_AT_ONCE)
        self._seen = {str(settings.SEASON_ID): 0, settings.MINIBENCH_ID: 0}
        self._prepared = False
        self._box_build: asyncio.Task[bool] | None = None
        self._stopped = False  # no key or no credit, so nothing more can be bought
        self._started = clock.utc_now()

    # ------------------------------------------------------------------
    # The main loop
    # ------------------------------------------------------------------

    async def go(self) -> Report:
        for problem in self.switches.problems:
            self.report.problem(problem)
        if not settings.posting_allowed():
            self.report.problem("This run isn't allowed to post, so it didn't start.", True)
            return self.report

        try:
            await self._keep_going()
            await self._look_back()
            self._sum_up()
        finally:
            watchdog.call_off()
        return self.report

    async def _keep_going(self) -> None:
        failures = 0
        while True:
            watchdog.limit(watchdog.STUCK_AFTER)
            unfinished = False
            if clock.utc_now() - self._started > settings.MAX_RUN_TIME:
                self.shared.hurry = True  # a fresh run takes over from here
            elif not self._stopped:
                try:
                    unfinished = await self._look()
                    failures = 0
                except Exception as error:  # Metaculus can fail in many ways
                    failures += 1
                    unfinished = failures < 5
                    logger.warning("Couldn't list questions (%s)", type(error).__name__)
                    if failures == 5:
                        self.report.problem(
                            "Metaculus didn't answer five times in a row, so new questions "
                            f"couldn't be checked ({type(error).__name__}).",
                            serious=True,
                        )
            if not self._running and not unfinished:
                break
            await self._pause(30 if failures else settings.POLL_SECONDS)

    async def _look_back(self) -> None:
        """Did anything close without a forecast from us? The owner has to know."""
        window = self.switches.minibench_window()
        try:
            closed: list[Question] = []
            if self.switches.season_on:
                closed += await self.metaculus.just_closed(settings.SEASON_ID)
            if window:
                rounds = await self.metaculus.just_closed(settings.MINIBENCH_ID)
                closed += [q for q in rounds if in_round(q, window)]
        except Exception as error:
            logger.warning("Couldn't look for missed questions (%s)", type(error).__name__)
            return
        for question in closed:
            if not question.already_forecast:
                self.report.problem(f"Missed: {question.url} closed without a forecast.")

    def _sum_up(self) -> None:
        for text in self.metaculus.unreadable:
            self.report.problem(f"A question couldn't be read and needs a look. {text}", True)
        if self.shared.flex_gone:
            self.report.problem(
                "OpenRouter no longer offers GPT-6.1 Sol flex at the agreed price, so the bot "
                "switched itself to the backup setup (C)."
            )
        if trouble := self.services.searcher.trouble:
            self.report.problem(trouble)
        if self.services.python.broken:
            self.report.problem(
                "The locked Python box couldn't be started, so the bot forecast without doing "
                "calculations. If this keeps coming back, show it to Claude."
            )
        for progress in self._progress.values():
            if progress.posted and not progress.commented:
                self.report.problem(
                    f"The forecast on {progress.question.url} was posted without its private "
                    "comment, which the contest rules require.",
                    serious=True,
                )

    async def _pause(self, seconds: float) -> None:
        """Wait for the next look, or less if a question finishes first."""
        nap = asyncio.ensure_future(self._sleep(seconds))
        await asyncio.wait({nap, *self._running.values()}, return_when=asyncio.FIRST_COMPLETED)
        if not nap.done():
            nap.cancel()
        self._running = {k: task for k, task in self._running.items() if not task.done()}

    async def _look(self) -> bool:
        """
        Start work on whatever needs it. Returns True while something is unfinished.

        A question it has given up on counts as unfinished until it closes. That keeps this
        run alive and watching, so a fresh run can't start paying for it all over again.
        """
        for question in await self._find():
            if question.already_forecast and question.question_id not in self._progress:
                continue
            progress = self._progress.setdefault(question.question_id, _Progress(question))
            progress.question = question  # the closing time can change

        unfinished, ready = False, []
        for number, progress in self._progress.items():
            if progress.closed or number in self._running:
                continue
            if not progress.posted and progress.question.time_left() < TOO_LATE:
                progress.closed = True
                continue
            unfinished = True
            if progress.outcome is None and progress.paid_tries >= settings.MAX_ATTEMPTS:
                continue
            if progress.not_before and clock.utc_now() < progress.not_before:
                continue
            ready.append(progress)
        if not ready:
            return unfinished

        if not await self._prepare():
            return False
        ready.sort(key=lambda p: p.question.time_left())  # soonest to close goes first
        for progress in ready:
            task = asyncio.create_task(self._work(progress))
            self._running[progress.question.question_id] = task
        logger.info("Working on %d question(s)", len(self._running))
        return True

    async def _find(self) -> list[Question]:
        """Every open question in the contests that are switched on."""
        found: list[Question] = []
        if self.switches.season_on:
            found += await self.metaculus.open_questions(settings.SEASON_ID)
        if window := self.switches.minibench_window():
            listed = await self.metaculus.open_questions(settings.MINIBENCH_ID)
            found += [q for q in listed if in_round(q, window)]
        return found

    async def _prepare(self) -> bool:
        """Check the credit, and the first time through, count the questions so far."""
        try:
            info = await self.router.key_info()
        except (OutOfCredit, BadKey) as error:
            self._stop(error)
            return False
        except Exception as error:
            logger.warning("Couldn't check the credit left (%s)", type(error).__name__)
        else:
            self.budget.update(info, self.router.usage.cost)
            if self.budget.left(self.router.usage.cost) < SMALLEST_USEFUL_CREDIT:
                self._stop(OutOfCredit("the credit is used up"))
                return False
        if self._prepared:
            return True
        self._prepared = True
        self._box_build = asyncio.create_task(self.services.python.prepare())
        try:
            if self.switches.season_on:
                opened = await self.metaculus.all_opened(settings.SEASON_ID)
                self._seen[str(settings.SEASON_ID)] = len(opened)
            if window := self.switches.minibench_window():
                opened = await self.metaculus.all_opened(settings.MINIBENCH_ID)
                self._seen[settings.MINIBENCH_ID] = sum(in_round(q, window) for q in opened)
        except Exception as error:
            logger.warning("Couldn't count past questions (%s)", type(error).__name__)
        return True

    def _stop(self, error: ModelError) -> None:
        self._stopped = True
        if isinstance(error, BadKey):
            text = (
                "OpenRouter doesn't accept the OPENROUTER_API_KEY secret, so nothing can be "
                "forecast. Check the secret in GitHub's settings."
            )
        else:
            text = (
                "The OpenRouter credit or the key's spending limit has run out, so nothing "
                "more can be forecast."
            )
        self.report.problem(text, serious=True)

    # ------------------------------------------------------------------
    # One question
    # ------------------------------------------------------------------

    async def _work(self, progress: _Progress) -> None:
        question = progress.question
        async with self._slots:
            try:
                if not progress.posted:
                    if progress.outcome is None:
                        if self._stopped or await self._answered_before(progress):
                            return
                        await self._buy_forecast(progress)
                    if progress.outcome is None:
                        return
                    if not await self._post(progress):
                        return
                await self._comment(progress)
            except (OutOfCredit, BadKey) as error:
                self._stop(error)
                self.report.problem(f"No forecast on {question.url}: no credit.", serious=True)
                progress.closed = True
            except Exception as error:
                logger.warning(
                    "Question %s hit a problem: %s", question.question_id, type(error).__name__
                )
                progress.not_before = clock.utc_now() + settings.RETRY_AFTER

    async def _answered_before(self, progress: _Progress) -> bool:
        """
        A second way to know we've answered, in case Metaculus stops showing our forecasts
        the usual way. Without it, every run would pay for the same questions again.
        """
        if progress.checked:
            return False
        question = progress.question
        try:
            commented = await self.metaculus.has_our_comment(question)
        except Exception as error:
            logger.warning("Couldn't check for an earlier comment (%s)", type(error).__name__)
            return False
        progress.checked = True
        if commented:
            progress.closed = True
            self.report.problem(
                f"Metaculus shows no forecast on {question.url}, although the bot left its "
                "comment there. It wasn't answered a second time.",
                serious=True,
            )
        return commented

    async def _buy_forecast(self, progress: _Progress) -> None:
        question = progress.question
        progress.paid_tries += 1
        plan = self.budget.plan(
            question.contest,
            run_cost=self.router.usage.cost,
            season_seen=self._seen[str(settings.SEASON_ID)],
            minibench_seen=self._seen[settings.MINIBENCH_ID],
            season_on=self.switches.season_on,
        )
        if plan.setup == "LEAN":
            self.report.problem("The budget is running low, so the bot is using its cheapest setup.")
        box = progress.box = progress.box or ToolBox(question, self.services)
        box.question = question
        self.budget.promise(question.question_id, plan)
        reason = "no model gave a valid answer"
        try:
            outcome = await Forecaster(question, self.shared, box, plan).run()
            self._record(outcome, box, plan.setup)
            if outcome.forecast is not None:
                progress.outcome = outcome
                return
            if outcome.problems:
                reason = outcome.problems[-1]
        except (OutOfCredit, BadKey):
            raise
        except Exception as error:
            logger.exception("Question %s broke the forecaster", question.question_id)
            reason = type(error).__name__
        finally:
            self.budget.release(question.question_id)
        wait = settings.RETRY_AFTER * progress.paid_tries
        if progress.paid_tries < settings.MAX_ATTEMPTS and question.time_left() > wait + TOO_LATE:
            progress.not_before = clock.utc_now() + wait
            logger.warning("Question %s will be tried again: %s", question.question_id, reason)
        else:
            progress.paid_tries = settings.MAX_ATTEMPTS
            self.report.problem(f"No forecast on {question.url}: {reason}", serious=True)

    async def _post(self, progress: _Progress) -> bool:
        """Post the forecast and make sure it was saved. True once it's in."""
        question, outcome = progress.question, progress.outcome
        assert outcome is not None and outcome.forecast is not None
        fresh = await self._refresh(question)
        there = fresh is not None and fresh.already_forecast
        if there and not progress.sent:
            self.report.notes.append(f"{question.url} already had a forecast. Left it alone.")
            progress.closed = True
            return False
        if not there:  # otherwise an earlier try did arrive, though it looked like it failed
            if question.time_left() <= timedelta(0) or (fresh is not None and not fresh.is_open):
                self.report.problem(f"{question.url} closed before its forecast was posted.", True)
                progress.closed = True
                return False
            progress.sent = True
            await self.metaculus.post_forecast(question, outcome.forecast)
            saved = await self._refresh(question)
            if saved is not None and not saved.already_forecast and question.time_left() > TOO_LATE:
                logger.warning("Question %s doesn't show the forecast. Posting again.", question.question_id)
                await self._sleep(5)
                await self.metaculus.post_forecast(question, outcome.forecast)
        progress.posted = True
        self.report.answered.append(question.question_id)
        self.logbook.add(
            {"type": "posted", "time": clock.stamp(), "question_id": question.question_id}
        )
        return True

    async def _comment(self, progress: _Progress) -> None:
        assert progress.outcome is not None
        progress.comment_tries += 1
        if progress.comment_tries >= COMMENT_TRIES:
            progress.closed = True  # the last try, whatever happens
        await self.metaculus.post_comment(progress.question, write_comment(progress.outcome))
        progress.commented = progress.closed = True

    async def _refresh(self, question: Question) -> Question | None:
        try:
            return await self.metaculus.refresh(question)
        except Exception as error:
            logger.warning("Couldn't re-check a question (%s)", type(error).__name__)
            return None

    # ------------------------------------------------------------------

    def _record(self, outcome: Outcome, box: ToolBox, setup: str) -> None:
        self.logbook.add(record_of(outcome, box, setup))


class TestPost(LiveRun):
    """
    Posts one real forecast in Metaculus's Bot Testing Area, which isn't scored. It
    ignores the contest switches, so no contest question can be picked.
    """

    __test__ = False  # tells pytest this isn't a test
    _chosen: Question | None = None

    async def go(self) -> Report:
        self.switches = replace(self.switches, season_on=False, minibench_round=None)
        report = await super().go()
        if self._chosen is None:
            report.problem("The Bot Testing Area has no open question we haven't answered.", True)
        elif report.answered:
            report.notes.append(f"Posted on {self._chosen.url}. Open it to see the forecast.")
        return report

    async def _find(self) -> list[Question]:
        if self._chosen is None:
            waiting = [
                q
                for q in await self.metaculus.open_questions(settings.TEST_AREA_ID)
                if not q.already_forecast and q.time_left() > timedelta(minutes=30)
            ]
            waiting.sort(key=lambda q: q.kind != BINARY)  # a yes/no question if there is one
            self._chosen = waiting[0] if waiting else None
        return [self._chosen] if self._chosen else []


def record_of(outcome: Outcome, box: ToolBox, setup: str) -> dict:
    """Everything about one forecast, for the encrypted log."""
    question, forecast = outcome.question, outcome.forecast
    return {
        "type": "forecast",
        "time": clock.stamp(),
        "question_id": question.question_id,
        "post_id": question.post_id,
        "contest": question.contest,
        "url": question.url,
        "kind": question.kind,
        "title": question.title,
        "criteria": question.criteria,
        "fine_print": question.fine_print,
        "background": question.background,
        "close_time": question.close_time,
        "resolve_time": question.resolve_time,
        "options": question.options,
        "range": [question.lower, question.upper] if question.is_number else None,
        "zero_point": question.zero_point,
        "setup": setup,
        "how": outcome.how,
        "cost": round(outcome.cost, 6),
        "seconds": outcome.seconds,
        "headline": forecast.headline if forecast else None,
        "probability": forecast.probability if forecast else None,
        "chances": forecast.options if forecast else None,
        "curve": forecast.curve if forecast else None,
        "reasoning": forecast.reasoning if forecast else None,
        "notes": forecast.notes if forecast else None,
        "turns": outcome.turns,
        "tools": outcome.tools,
        "tool_failures": dict(box.failed),
        "tools_refused": dict(box.refused),
        "research_ended": outcome.research_ended,
        "checks": outcome.checks,
        "problems": outcome.problems,
        "sources": outcome.sources,
    }


def public_summary(report: Report, router: OpenRouter, minutes: float) -> str:
    """For the run's page on GitHub, which anyone can read. No forecasts in here."""
    usage = router.usage
    lines = [
        "## Forecasting run",
        f"- Questions answered: **{len(report.answered)}**",
        f"- AI cost: **${usage.cost:.2f}** ({usage.flex_served} replies at half price, "
        f"{usage.normal_calls} at normal prices)",
        f"- Flex was busy {usage.flex_refused} time(s)",
        f"- Time: {minutes:.0f} minutes",
    ]
    if usage.wrong_tier:
        lines.append(f"- Asked for half price but got another tier {usage.wrong_tier} time(s)")
    lines += [f"- {note}" for note in report.notes]
    if report.problems:
        lines += ["", "### Needs a look", *(f"- {text}" for text in report.problems)]
    return "\n".join(lines) + "\n"
