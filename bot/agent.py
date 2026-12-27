"""
Works on one question from start to finish.

Setup D (main): one agent run on GPT-6.1 Sol, which searches, reads pages, runs Python
and hands in a forecast. See docs/agentic_bot_spec.md.
Setup C (backup): a cheap model does the research and writes a memo with quotes, then a
stronger model forecasts from it.
If both fail, a short chain of other models forecasts from whatever was gathered. If
that fails too, nothing is posted. A made-up default scores worse than no forecast.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field, replace
from datetime import timedelta
from functools import partial

from bot import prompts, settings
from bot.answers import SUBMIT, Examiner, Forecast, SendBack, submit_tool
from bot.budget import Plan
from bot.openrouter import (
    BadKey,
    FlexGone,
    ModelError,
    OpenRouter,
    OutOfCredit,
    Reply,
    rough_tokens,
)
from bot.question import Question
from bot.settings import Lane
from bot.toolbox import DATA, PYTHON, RESEARCH_TOOLS, ToolBox, tool_forms

logger = logging.getLogger(__name__)

GATHER_SECONDS = 75
OFFICIAL_CHARACTERS = 4_000
BACKUP_EVIDENCE = 24_000
BACKUP_COST = 0.06
LAST_BACKUP_COST = 0.02  # the cheapest model writes 40,000 tokens for this
KEPT_FOR_LAST_BACKUP = 0.03  # nothing before it may touch this part of a question's maximum
MEMO_RESEARCH_COST, MEMO_HARD_COST = 0.02, 0.03


class GaveUp(ModelError):
    """The model used up its allowance without a usable answer."""


@dataclass
class Shared:
    """Things one question learns that the others need to know."""

    router: OpenRouter
    flex_gone: str = ""  # the reason, once we know
    hurry: bool = False  # the run is ending, so stop waiting for flex


@dataclass
class Outcome:
    question: Question
    forecast: Forecast | None
    cost: float
    how: str
    turns: list[dict]
    tools: list[dict]
    checks: list[str]
    problems: list[str]
    seconds: float
    sources: list[tuple[str, str, str]] = field(default_factory=list)  # marker, title, address
    research_ended: str = ""  # why, in a few words

    @property
    def cut_off(self) -> int:
        """How many replies hit the length limit."""
        return sum(not turn.get("complete", True) for turn in self.turns)


@dataclass
class Forecaster:
    question: Question
    shared: Shared
    box: ToolBox
    plan: Plan
    how: str = ""
    research_ended: str = ""
    turns: list[dict] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.examiner = Examiner(self.question, self.box.evidence)
        self.box.max_calls = min(self.box.max_calls, self.plan.max_tool_calls)

    @property
    def cost(self) -> float:
        """What the question has cost so far, an earlier try included."""
        return self.box.cost

    async def run(self) -> Outcome:
        started = time.monotonic()
        forecast = None
        try:
            if self.question.time_left() > settings.RUSH_WINDOW:
                forecast = await self._main()
        except (OutOfCredit, BadKey):
            raise
        except ModelError as error:
            self._problem(f"{self.how or 'The main model'} failed: {error}")
        if forecast is None:
            forecast = await self._backup()
        return Outcome(
            question=self.question,
            forecast=forecast,
            cost=self.cost,
            how=self.how if forecast else "no forecast",
            turns=self.turns,
            tools=self.box.record,
            checks=self.examiner.raised,
            problems=self.problems,
            seconds=round(time.monotonic() - started, 1),
            sources=[
                (f"S{number}", source.title, source.url)
                for number, source in enumerate(self.box.sources, start=1)
            ],
            research_ended=self.research_ended,
        )

    def _time_left(self) -> timedelta:
        left = self.question.time_left()
        if self.shared.hurry:
            return min(left, settings.FLEX_CUTOFF - timedelta(seconds=1))
        return left

    def _problem(self, text: str) -> None:
        logger.warning("Question %s: %s", self.question.question_id, text)
        self.problems.append(text)

    # ------------------------------------------------------------------
    # Setups
    # ------------------------------------------------------------------

    async def _main(self) -> Forecast:
        # A second try starts from what the first one found.
        gathered = self._evidence() if self.box.record else await self._gather()
        if self.plan.setup == "D" and not self.shared.flex_gone:
            self.how = "setup D"
            try:
                return await self._agent(
                    replace(settings.SOL_FLEX, effort=self.plan.effort),
                    replace(settings.SOL_NORMAL, effort=self.plan.effort),
                    gathered,
                )
            except FlexGone as error:
                self.shared.flex_gone = str(error)
                self._problem("Flex isn't offered at the agreed price any more. Using setup C.")
        if self.plan.setup == "LEAN":
            self.how = "low-budget setup"
            return await self._agent(settings.LUNA_NORMAL, None, gathered)
        self.how = "setup C"
        return await self._memo_then_forecast(gathered)

    async def _agent(self, lane: Lane, normal: Lane | None, gathered: str) -> Forecast:
        forms = tool_forms(self.question)
        result = await self._loop(
            lane,
            normal,
            instructions=prompts.instructions(self.plan.max_tool_calls),
            first=prompts.first_message(self.question, gathered),
            tools=[*forms.values(), submit_tool(self.question)],
            finish=SUBMIT,
            due=prompts.RESEARCH_IS_OVER,
            research_stop=self.plan.research_stop,
            hard_stop=self.plan.hard_stop,
        )
        assert isinstance(result, Forecast)
        return result

    async def _memo_then_forecast(self, gathered: str) -> Forecast:
        forms = tool_forms(self.question)
        memo = "The research step failed. Use the original text below."
        try:
            result = await self._loop(
                settings.LUNA_NORMAL,
                None,
                instructions=prompts.MEMO_INSTRUCTIONS,
                first=prompts.first_message(self.question, gathered),
                tools=[*(forms[name] for name in RESEARCH_TOOLS), prompts.MEMO_TOOL],
                finish=prompts.MEMO,
                due=prompts.MEMO_IS_DUE,
                research_stop=self.cost + MEMO_RESEARCH_COST,
                hard_stop=self.cost + MEMO_HARD_COST,
            )
            memo = str(result)
        except (OutOfCredit, BadKey):
            raise
        except ModelError as error:
            self._problem(f"The research memo failed: {error}")

        self.box.max_calls += 3  # leave room for Python in the second step
        result = await self._loop(
            replace(settings.SOL_62_NORMAL, effort=self.plan.effort),
            None,
            instructions=prompts.instructions(),
            first=prompts.forecast_from_memo(self.question, memo, self._originals(gathered)),
            tools=[forms[PYTHON], submit_tool(self.question)],
            finish=SUBMIT,
            due=prompts.RESEARCH_IS_OVER,
            research_stop=self.plan.research_stop,
            hard_stop=self.plan.hard_stop,
        )
        assert isinstance(result, Forecast)
        return result

    async def _backup(self) -> Forecast | None:
        """Other models, one quick answer each, from whatever has been gathered."""
        evidence = self._evidence()
        lanes = [settings.GEMINI_BACKUP, settings.SOL_62_NORMAL, settings.LUNA_NORMAL]
        if self.question.time_left() <= settings.RUSH_WINDOW:
            lanes.insert(0, replace(settings.SOL_NORMAL, effort="low"))
        for lane in lanes:
            if self.question.time_left().total_seconds() < 45:
                self._problem("Ran out of time before a backup model could answer.")
                return None
            ceiling = settings.MOST_ONE_QUESTION_CAN_COST - KEPT_FOR_LAST_BACKUP
            if lane == settings.LUNA_NORMAL:  # so cheap that it always gets room to answer
                most = self.cost + LAST_BACKUP_COST
                ceiling = settings.MOST_ONE_QUESTION_CAN_COST
            elif self.cost + 0.02 <= settings.ABSOLUTE_STOP_COST:
                most = min(self.cost + BACKUP_COST, settings.ABSOLUTE_STOP_COST + 0.02)
            else:
                continue
            self.how = f"backup: {lane.name}"
            try:
                result = await self._loop(
                    lane,
                    None,
                    instructions=prompts.instructions(),
                    first=prompts.forecast_from_evidence(self.question, evidence),
                    tools=[submit_tool(self.question)],
                    finish=SUBMIT,
                    due=prompts.RESEARCH_IS_OVER,
                    research_stop=0.0,
                    hard_stop=most,
                    ceiling=ceiling,
                )
                assert isinstance(result, Forecast)
                return result
            except (OutOfCredit, BadKey):
                raise
            except ModelError as error:
                self._problem(f"{lane.name} failed: {error}")
        return None

    # ------------------------------------------------------------------
    # The loop
    # ------------------------------------------------------------------

    async def _loop(
        self,
        lane: Lane,
        normal: Lane | None,
        *,
        instructions: str,
        first: str,
        tools: list[dict],
        finish: str,
        due: str,
        research_stop: float,
        hard_stop: float,
        ceiling: float = settings.MOST_ONE_QUESTION_CAN_COST - KEPT_FOR_LAST_BACKUP,
    ) -> Forecast | str:
        """
        Ask, run the tools it asks for, repeat, until it hands in an accepted answer.

        The stops say when to wrap up. The ceiling is absolute: no request goes out if it could
        take the question past it.
        """
        items: list[dict] = [_user(first)]
        must_finish = only_finish = len(tools) == 1
        # Research can use all the money up to the hard stop, so the answer gets a bit more.
        answer_stop = hard_stop
        if not only_finish:
            answer_stop += settings.ANSWER_EXTRA * max(0.0, hard_stop - self.cost)
        lost = 0.0  # what research replies cost that were cut off
        cut_off = nudges = 0
        known = counted = 0  # the conversation in tokens, and how many items that covers
        for call_number in range(1, settings.MAX_MODEL_CALLS + 1):
            left = self.question.time_left()
            if call_number > 1 and self.cost >= answer_stop:
                raise GaveUp(f"reached the cost limit of ${answer_stop:.2f}")
            if left.total_seconds() < 45:
                raise GaveUp("ran out of time")
            if not must_finish:
                why = ""
                if self.box.calls_left == 0:
                    why = "tool-call limit"
                elif self.cost - lost >= research_stop or self.cost >= hard_stop:
                    why = "cost limit"
                elif cut_off > 2:
                    why = "too many cut-off replies"
                elif call_number > settings.MAX_MODEL_CALLS - 4:
                    why = "limit on steps"
                elif left < settings.WRAP_UP_WINDOW:
                    why = "little time left"
                if why:
                    must_finish = True
                    self.research_ended = self.research_ended or why
                    items.append(_user(due))
            # With little money or time left, take the first valid answer.
            self.examiner.lenient = (
                self.cost >= 0.85 * hard_stop
                or left.total_seconds() < 300
                or call_number >= settings.MAX_MODEL_CALLS - 1
                or (only_finish and call_number > 2)
            )

            new = rough_tokens(items[counted:], *([] if known else [instructions, tools]))
            room = partial(
                self._room,
                stop=answer_stop if must_finish else hard_stop,
                ceiling=ceiling,
                text=known + 4 * new // 3,  # tables take more tokens than prose does
            )
            reply = await self._ask(
                lane,
                normal,
                instructions=instructions,
                items=items,
                tools=tools,
                tool_choice={"type": "function", "name": finish} if must_finish else "auto",
                max_output_tokens=room,
                session_id=f"q{self.question.question_id}-{finish}-{lane.model}",
            )
            if reply.complete:
                items += reply.output
            if reply.tokens["input"]:  # OpenRouter's own count, so only what's added is estimated
                written = reply.tokens["output"] if reply.complete else 0
                known, counted = reply.tokens["input"] + written, len(items)

            if not reply.complete:
                # It hit the length limit. Half a reply can't be sent back, so all of it is
                # lost. That bought no research, so research goes on and only the hard stop
                # counts what it cost.
                cut_off += 1
                if not must_finish:
                    lost += reply.cost
                    items.append(_user(prompts.RAN_LONG))
                    continue
                nudges += 1
                if nudges > 2:
                    raise GaveUp("replies kept being cut off")
                items.append(_user(prompts.ANSWER_RAN_LONG))
                continue
            if not reply.calls:
                nudges += 1
                if nudges > 2:
                    raise GaveUp("it didn't hand in an answer")
                must_finish = True
                self.research_ended = self.research_ended or "it had enough"
                items.append(_user(due))
                continue

            answers, accepted = await self._handle(reply.calls, finish)
            if accepted is not None:
                if not must_finish:
                    self.research_ended = self.research_ended or "it had enough"
                return accepted
            items += answers
        raise GaveUp("too many steps without an answer")

    async def _handle(
        self, calls: list[dict], finish: str
    ) -> tuple[list[dict], Forecast | str | None]:
        """Run the requested tools side by side, then judge an answer if there is one."""

        async def one(call: dict) -> tuple[dict, Forecast | str | None]:
            name, arguments = str(call.get("name")), call.get("arguments") or "{}"
            accepted: Forecast | str | None = None
            if name == finish:
                accepted, text = self._judge(finish, arguments)
            else:
                text = await self.box.use(name, arguments)
            return {
                "type": "function_call_output",
                "call_id": call.get("call_id"),
                "output": text,
            }, accepted

        research = [call for call in calls if call.get("name") != finish]
        final = [call for call in calls if call.get("name") == finish]
        done = list(await asyncio.gather(*(one(call) for call in research)))
        for call in final:
            done.append(await one(call))
        accepted = next((a for _, a in done if a is not None), None)
        return [answer for answer, _ in done], accepted

    def _judge(self, finish: str, arguments: str | dict) -> tuple[Forecast | str | None, str]:
        try:
            given = json.loads(arguments) if isinstance(arguments, str) else arguments
            assert isinstance(given, dict)
        except (json.JSONDecodeError, AssertionError):
            return None, "Not accepted: it was cut off or isn't valid. Send it again."
        if finish == prompts.MEMO:
            memo = str(given.get("memo") or "").strip()
            if len(memo) < 100:
                return None, "Not accepted: the memo is empty or too short."
            return memo, "Accepted."
        self.turns[-1]["answer"] = given
        try:
            return self.examiner.examine(given), "Accepted."
        except SendBack as problem:
            self.turns[-1]["sent_back"] = str(problem)
            return None, str(problem)
        except Exception as error:  # a flaw in our own checks mustn't cost the question
            logger.exception("Question %s: checking an answer broke", self.question.question_id)
            self._problem(f"checking an answer broke ({type(error).__name__})")
            return None, "Not accepted: the form couldn't be read. Fill in every field again."

    async def _ask(self, lane: Lane, normal: Lane | None, **parts) -> Reply:
        try:
            reply = await self.shared.router.ask(
                lane, normal, self._time_left, charge=self._charge, **parts
            )
        except ModelError as error:
            self.turns.append({"lane": lane.name, "error": str(error)})
            raise
        self._charge(reply.cost)
        self.turns.append(
            {
                "lane": reply.lane,
                "served_by": reply.model,
                "tier": reply.tier,
                "cost": round(reply.cost, 6),
                "tokens": reply.tokens,
                "seconds": reply.seconds,
                "calls": [call.get("name") for call in reply.calls],
                "text": reply.text,
                "complete": reply.complete,
            }
        )
        return reply

    def _charge(self, cost: float) -> None:
        self.box.cost += cost

    def _room(self, lane: Lane, *, stop: float, ceiling: float, text: int) -> int:
        """
        How long the next reply may be. Up to the ceiling, the text sent with it counts at the
        full price, because the cache can miss, and will when the price tier changes.
        """
        left = ceiling - self.cost - text * lane.input_price / 1e6
        if left < settings.MIN_OUTPUT_TOKENS * lane.output_price / 1e6:
            raise GaveUp("another request might have cost more than one question may")
        affordable = int(min(stop - self.cost, left) / lane.output_price * 1e6)
        return max(settings.MIN_OUTPUT_TOKENS, min(settings.MAX_OUTPUT_TOKENS, affordable))

    # ------------------------------------------------------------------
    # Evidence
    # ------------------------------------------------------------------

    async def _gather(self) -> str:
        """
        A free head start: the source the question names, and one news search. Doing this
        in code means the official page is always read, whatever the model decides.
        """
        sources = self.question.named_sources()[:2]
        jobs = [self.box.read(url, limit=OFFICIAL_CHARACTERS) for url in sources]
        jobs.append(self.box.head_start_search())
        done = await asyncio.gather(
            *(asyncio.wait_for(job, GATHER_SECONDS) for job in jobs), return_exceptions=True
        )
        parts = []
        for url, result in zip([*sources, ""], done):
            label = "The question's own source" if url else "Recent news"
            if isinstance(result, BaseException):
                reason = str(result) or type(result).__name__
                logger.info("%s couldn't be gathered: %s", label, reason)
                if url:
                    parts.append(f"{label}, {url}, couldn't be read: {reason}")
                continue
            parts.append(f"{label}:\n{result}")
        self.box.record.append({"tool": "head_start", "input": sources, "output": parts})
        return "\n\n".join(parts)

    def _originals(self, gathered: str) -> str:
        data = [r["output"] for r in self.box.record if r["tool"] == DATA]
        return "\n\n".join([gathered, *data])[:BACKUP_EVIDENCE]

    def _evidence(self) -> str:
        """
        Everything gathered so far as plain text. When it's too long, that's the head start,
        which holds the question's own source, and then the newest.
        """
        parts = []
        for entry in self.box.record:
            output = entry["output"]
            text = "\n\n".join(output) if isinstance(output, list) else str(output)
            parts.append(f"{entry['tool']} {entry['input']}:\n{text}")
        left = BACKUP_EVIDENCE
        kept: list[str] = []
        for part in reversed(parts[1:]):
            most = left - min(len(parts[0]), BACKUP_EVIDENCE // 2)
            if part := part[: max(0, most)]:
                kept.insert(0, part)
                left -= len(part)
        return "\n\n".join([*(part[:left] for part in parts[:1]), *kept])


def _user(text: str) -> dict:
    return {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": text}],
    }
