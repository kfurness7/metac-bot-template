"""
Every number and switch the bot uses, in one place.

Two kinds of settings live here:
  * Fixed choices (models, price ceilings, caps). Change them in a pull request.
  * Switches the owner controls in GitHub, under
    Settings > Secrets and variables > Actions > Variables. Everything that can
    spend money or post a forecast is OFF until its variable is set.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

from bot import clock

# --------------------------------------------------------------------------
# Contests
# --------------------------------------------------------------------------

# The forecasting-tools package still points at the Fall 2026 season, so the
# season is set here by hand and never taken from the package.
SEASON_ID = 33232
SEASON_NAME = "FutureEval Spring 2027"
SEASON_URL = "https://www.metaculus.com/tournament/spring-futureeval-2027/"
SEASON_EXPECTED_QUESTIONS = 350  # Metaculus says 300 to 350; plan for the top end

MINIBENCH_ID = "minibench"
MINIBENCH_ROUND_DAYS = 14
MINIBENCH_EXPECTED_QUESTIONS = 60

TEST_AREA_ID = "bot-testing-area"  # unscored, made for testing


# --------------------------------------------------------------------------
# Models and price ceilings (US dollars per million tokens)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Lane:
    """One way of buying model time: which model, which tier, and the most we'll pay."""

    name: str
    model: str
    tier: str | None  # "flex" or None for the normal tier
    max_input_price: float
    max_output_price: float
    effort: str
    only_provider: str | None = None
    # Used only to estimate cost when a reply doesn't report one.
    input_price: float = 0.0
    cached_price: float = 0.0
    output_price: float = 0.0

    @property
    def is_flex(self) -> bool:
        return self.tier == "flex"


# The price ceilings are the important part. OpenRouter refuses a request rather
# than charge more than the ceiling. Without one, a retired flex tier would keep
# working at double the price and nobody would notice.
SOL_FLEX = Lane(
    name="GPT-6.1 Sol, half-price flex",
    model="openai/gpt-6.1-sol",
    tier="flex",
    max_input_price=1.2,
    max_output_price=6.0,
    effort="high",
    only_provider="openai",
    input_price=1.25,  # fresh prompt text is billed as a cache write
    cached_price=0.05,
    output_price=5.0,
)
SOL_NORMAL = Lane(
    name="GPT-6.1 Sol, normal price",
    model="openai/gpt-6.1-sol",
    tier=None,
    max_input_price=2.4,
    max_output_price=12.0,
    effort="high",
    input_price=2.5,
    cached_price=0.10,
    output_price=10.0,
)
SOL_62_NORMAL = Lane(
    name="GPT-6.2 Sol, normal price",
    model="openai/gpt-6.2-sol",
    tier=None,
    max_input_price=2.4,
    max_output_price=12.0,
    effort="high",
    input_price=2.5,
    cached_price=0.10,
    output_price=10.0,
)
LUNA_NORMAL = Lane(
    name="GPT-6 Luna, normal price",
    model="openai/gpt-6-luna",
    tier=None,
    max_input_price=0.15,
    max_output_price=0.75,
    effort="medium",
    input_price=0.125,
    cached_price=0.01,
    output_price=0.5,
)
# A different company, so an OpenAI outage doesn't cost us a question.
GEMINI_BACKUP = Lane(
    name="Gemini 4 Hydrogen, normal price",
    model="google/gemini-4-hydrogen",
    tier=None,
    max_input_price=1.8,
    max_output_price=9.0,
    effort="medium",
    input_price=1.5,
    cached_price=0.075,
    output_price=7.5,
)

# --------------------------------------------------------------------------
# Setups
# --------------------------------------------------------------------------
# D: GPT-6.1 Sol researches and forecasts in one agent run (docs/agentic_bot_spec.md).
# C: GPT-6 Luna researches cheaply, then GPT-6.2 Sol forecasts. The backup if flex
#    goes away or D averages more than SETUP_D_MAX_AVERAGE in the practice run.

SETUP_D_MAX_AVERAGE = 0.11
# The owner wants questions to average 10 to 11 cents. If the ten practice questions average
# less than this, money is left over, and the owner decides what it should buy.
SPARE_MONEY_BELOW = 0.09

# --------------------------------------------------------------------------
# Flex rules
# --------------------------------------------------------------------------

# With more than this long until a question closes, a refused flex request waits
# and tries again. With less, the bot pays the normal price.
FLEX_CUTOFF = timedelta(hours=1)
FLEX_WAITS_SECONDS = (10, 20, 40, 60, 90, 120, 180)  # the last one repeats
# The longest reply takes about 12 minutes at the 35 tokens a second listed for this model.
# Hanging up on one means paying for it and getting nothing.
FLEX_REQUEST_TIMEOUT = 20 * 60
NORMAL_REQUEST_TIMEOUT = 10 * 60
NORMAL_WAITS_SECONDS = (2, 8, 20, 45)

# With less than this left, stop researching and answer with what we have.
WRAP_UP_WINDOW = timedelta(minutes=20)
# With less than this left, go straight to the quick backup forecast.
RUSH_WINDOW = timedelta(minutes=8)

# --------------------------------------------------------------------------
# Limits per question
# --------------------------------------------------------------------------

# What the bot is told most questions need. This decides how much it researches, because it
# stops when it feels it has enough. In the first practice run it was told 3 to 7 and used
# about 8, at 3 cents a question. About 33 come to 10 or 11 cents.
USUAL_TOOL_CALLS = "25 to 35"
MAX_TOOL_CALLS = 45  # the spec's bots allow 60
MAX_MODEL_CALLS = 28  # research gets all but the last 4
MAX_SEARCHES = 14
MAX_PAGES = 18
MAX_PYTHON_RUNS = 10
MAX_DATA_LOOKUPS = 6
MAX_MARKET_LOOKUPS = 3
RESEARCH_STOP_COST = 0.10  # past this, the model must answer with what it has
HARD_STOP_COST = 0.16  # past this, the main model may only still hand in its answer
ANSWER_EXTRA = 0.3  # and that answer may go this share past the hard stop
ABSOLUTE_STOP_COST = 0.24  # past this, only the cheapest backup may still answer
# No request goes out if it could take a question past this, backups and a second try included.
# A test checks the dearest case there is: long research, no cache, dead requests, no answer.
MOST_ONE_QUESTION_CAN_COST = 0.32
# Per model reply, thinking included. OpenAI advises leaving room for 25,000. A reply this
# long costs 12 cents on flex, so the hard stop allows less once a question has cost 4 cents.
MAX_OUTPUT_TOKENS = 24_000
MIN_OUTPUT_TOKENS = 3_000  # enough to think briefly and still fill in the answer form

# --------------------------------------------------------------------------
# Season budget
# --------------------------------------------------------------------------

HARD_LIMIT = 50.0  # the owner's limit for all AI costs, fees included
# Once the key has spent this much, practice runs and test posts refuse to start. That
# keeps the season's money safe from a stray click or a leaked timer token.
PRACTICE_STOPS_AT = 12.0
# $47 of OpenRouter credit costs $49.59 after its 5.5% fee.
DEFAULT_CREDIT = 47.0
BUDGET_RESERVE = 1.5  # kept back so late questions still get at least a cheap forecast

# --------------------------------------------------------------------------
# Forecast limits
# --------------------------------------------------------------------------

YES_NO_FLOOR, YES_NO_CEILING = 0.02, 0.98
# Used only when the code has checked a quote on the question's official source.
CONFIRMED_FLOOR, CONFIRMED_CEILING = 0.01, 0.99
CHOICE_FLOOR = 0.01
CONFIRMED_CHOICE_FLOOR = 0.003
SURPRISE_SHARE = 0.035  # share of every number forecast given to a much wider spread
EVEN_SHARE = 0.02  # share spread evenly over the whole range (Metaculus requires 1%)

# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------

MAX_QUESTIONS_AT_ONCE = 6
POLL_SECONDS = 180  # while working, look for newly opened questions this often
MAX_RUN_TIME = timedelta(minutes=200)  # then finish up, and let a fresh run take over
MAX_ATTEMPTS = 2  # tries per question, backup models included. They share its maximum cost.
RETRY_AFTER = timedelta(minutes=5)
BOT_USER_AGENT = "Mozilla/5.0 (compatible; forecasting-research-bot/1.0)"

# Never read these. Metaculus asks bots not to scrape its pages, and the rules
# forbid copying its community prediction.
BLOCKED_SITES = ("metaculus.com",)


# --------------------------------------------------------------------------
# Switches (GitHub variables)
# --------------------------------------------------------------------------


def _on(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"on", "true", "yes", "1"}


@dataclass(frozen=True)
class Switches:
    season_on: bool
    minibench_round: date | None
    setup: str  # "D" or "C"
    credit: float
    problems: tuple[str, ...] = ()

    @property
    def anything_on(self) -> bool:
        return self.season_on or self.minibench_window() is not None

    def minibench_window(self) -> tuple[datetime, datetime] | None:
        """When questions of the chosen round open. None once the round is well over."""
        if self.minibench_round is None:
            return None
        start = datetime.combine(self.minibench_round, time(), tzinfo=timezone.utc)
        start -= timedelta(hours=12)  # in case a round opens Sunday evening US time
        end = start + timedelta(days=MINIBENCH_ROUND_DAYS)
        return None if clock.utc_now() > end + timedelta(days=3) else (start, end)


def read_switches() -> Switches:
    """
    ENTER_SEASON     "on" enters the main season. Anything else is off.
    ENTER_MINIBENCH  the Monday a round starts, like 2027-01-11, enters that round
                     only. Later rounds stay off, because entering every round would
                     more than double the cost.
    BOT_SETUP        "D" (default) or "C".
    AI_CREDIT_USD    Leave it unset. It's the OpenRouter credit planned for the whole
                     season ($47), not what has been bought so far. A lower number makes
                     the bot forecast more cheaply from the first question.
    """
    problems: list[str] = []

    minibench_round = None
    raw_round = os.getenv("ENTER_MINIBENCH", "").strip()
    if raw_round and raw_round.lower() not in {"off", "no", "false", "0"}:
        try:
            minibench_round = date.fromisoformat(raw_round)
            if minibench_round.weekday() != 0:
                problems.append(
                    f"ENTER_MINIBENCH is {raw_round}, which isn't a Monday. "
                    "Rounds start on Mondays, so MiniBench stays off."
                )
                minibench_round = None
        except ValueError:
            problems.append(
                f"ENTER_MINIBENCH is '{raw_round}'. It has to be the round's start "
                "date, like 2027-01-11, so MiniBench stays off."
            )

    setup = (os.getenv("BOT_SETUP", "").strip() or "D").upper()
    if setup not in {"C", "D"}:
        problems.append(f"BOT_SETUP is '{setup}'. It has to be C or D, so D is used.")
        setup = "D"

    credit = DEFAULT_CREDIT
    raw_credit = os.getenv("AI_CREDIT_USD", "").strip().lstrip("$")
    if raw_credit:
        try:
            credit = float(raw_credit)
        except ValueError:
            problems.append(f"AI_CREDIT_USD is '{raw_credit}', which isn't a number.")
        if not 0 < credit <= DEFAULT_CREDIT:
            problems.append(
                f"AI_CREDIT_USD has to be between $0 and ${DEFAULT_CREDIT:.0f}, "
                f"so ${DEFAULT_CREDIT:.0f} is used."
            )
            credit = DEFAULT_CREDIT

    return Switches(
        season_on=_on("ENTER_SEASON"),
        minibench_round=minibench_round,
        setup=setup,
        credit=credit,
        problems=tuple(problems),
    )


def posting_allowed() -> bool:
    """Only the workflows that are meant to post set this. The practice run never does."""
    return _on("ALLOW_POSTING")
