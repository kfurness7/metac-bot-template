"""
Keeps the whole season under the limit.

Before each question it works out what's left, how many questions are still to come,
and what this one may cost. When money is short it switches to a cheaper way of working
instead of skipping questions, because a missed question scores zero.

The hard stop isn't here. It's the prepaid credit and the spending limit on the
OpenRouter key, which no bug in this program can get around.
"""

from __future__ import annotations

from dataclasses import dataclass

from bot import settings

FULL_EFFORT_FROM = 0.085  # dollars per question
SMALL_EFFORT_FROM = 0.05
HIGHEST_ALLOWANCE = 0.13
QUESTIONS_ALWAYS_EXPECTED = 25  # even when a season runs past its expected length
SEASON_FAIR_SHARE = 0.10  # kept aside per season question while a rehearsal runs


@dataclass(frozen=True)
class Plan:
    """What one question may use."""

    setup: str  # "D", "C" or "LEAN"
    effort: str
    research_stop: float
    hard_stop: float
    max_tool_calls: int
    allowance: float


def make_plan(allowance: float, setup: str) -> Plan:
    allowance = min(allowance, HIGHEST_ALLOWANCE)
    if allowance >= FULL_EFFORT_FROM:
        stop = min(0.9 * allowance, settings.RESEARCH_STOP_COST)
        return Plan(
            setup, "high", stop, min(1.6 * stop, settings.HARD_STOP_COST),
            settings.MAX_TOOL_CALLS, allowance,
        )  # fmt: skip
    if allowance >= SMALL_EFFORT_FROM:
        return Plan(setup, "medium", 0.8 * allowance, 1.4 * allowance, 8, allowance)
    # The cheapest mode shrinks with the money, so even the very last question gets an answer.
    stop = min(0.02, max(0.004, 0.4 * allowance))
    return Plan("LEAN", "medium", stop, 1.75 * stop, 8, allowance)


class Budget:
    def __init__(self, credit: float, setup: str):
        self.credit = min(credit, settings.DEFAULT_CREDIT)
        self.setup = setup
        self._spent_before = 0.0
        self._key_left: float | None = None
        self._run_cost_then = 0.0
        self._promised: dict[int, float] = {}

    def update(self, key_info: dict, run_cost: float) -> None:
        """Take in what OpenRouter says this key has spent so far."""
        self._spent_before = float(key_info.get("usage") or 0.0)
        left = key_info.get("limit_remaining")
        self._key_left = float(left) if left is not None else None
        self._run_cost_then = run_cost

    def left(self, run_cost: float) -> float:
        since = max(0.0, run_cost - self._run_cost_then)
        left = self.credit - self._spent_before - since
        if self._key_left is not None:
            left = min(left, self._key_left - since)
        return left - sum(self._promised.values())

    def plan(
        self,
        contest: str,
        *,
        run_cost: float,
        season_seen: int,
        minibench_seen: int,
        season_on: bool,
    ) -> Plan:
        usable = self.left(run_cost) - settings.BUDGET_RESERVE
        season_to_come = max(
            QUESTIONS_ALWAYS_EXPECTED, settings.SEASON_EXPECTED_QUESTIONS - season_seen
        )
        if contest == settings.MINIBENCH_ID:
            to_come = max(5, settings.MINIBENCH_EXPECTED_QUESTIONS - minibench_seen)
            spare = usable - season_to_come * SEASON_FAIR_SHARE
            allowance = spare / to_come
            if season_on:
                allowance = min(allowance, SMALL_EFFORT_FROM)  # the season pays far more
        else:
            allowance = usable / season_to_come
        return make_plan(allowance, self.setup)

    def promise(self, question_id: int, plan: Plan) -> None:
        """Set money aside for a question that has started."""
        self._promised[question_id] = plan.allowance

    def release(self, question_id: int) -> None:
        self._promised.pop(question_id, None)
