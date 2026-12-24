"""The guards: settled questions, units, dates, widths and formats."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from bot import curves
from bot.answers import Evidence, Examiner, SendBack, submit_tool, with_floor
from bot.question import BINARY, CHOICE, DATE, NUMERIC
from bot.tools.data import History
from bot.tools.pages import ReadPage
from tests.pretend import answer_for


def examiner(question, **evidence) -> Examiner:
    return Examiner(question, Evidence(**evidence))


def refused(judge: Examiner, answer: dict) -> str:
    with pytest.raises(SendBack) as caught:
        judge.examine(answer)
    return str(caught.value)


def test_every_kind_has_a_form_it_can_pass(questions):
    for question in questions.values():
        form = submit_tool(question)["parameters"]
        answer = answer_for(question)
        assert set(answer) == set(form["properties"]) == set(form["required"])
        examiner(question).examine(answer)


@pytest.mark.parametrize("percent", [1, 3, 97, 100, 0])
def test_extreme_answers_are_questioned_then_capped(questions, percent):
    judge = examiner(questions[BINARY])
    answer = answer_for(questions[BINARY], probability_percent=percent)
    assert "all but settled" in refused(judge, answer)
    assert 0.02 <= judge.examine(answer).probability <= 0.98


def test_a_fraction_instead_of_a_percent_is_noticed(questions):
    message = refused(examiner(questions[BINARY]), answer_for(questions[BINARY], probability_percent=0.4))
    assert "write 40" in message


QUOTE = "The committee announced the final result on Tuesday."


@pytest.mark.parametrize(
    ("page_url", "page_text", "status", "highest"),
    [
        ("https://www.agency.gov/news", f"Hello. {QUOTE} Bye.", "officially_confirmed", 0.99),
        ("https://www.agency.gov/news", "Something else entirely.", "officially_confirmed", 0.98),
        ("https://blog.example.com/x", f"Hello. {QUOTE} Bye.", "officially_confirmed", 0.98),
        ("https://www.agency.gov/news", f"Hello. {QUOTE} Bye.", "looks_decided", 0.98),
    ],
)
def test_only_a_checked_official_quote_lifts_the_cap(questions, page_url, page_text, status, highest):
    question = replace(questions[BINARY], criteria="Per https://agency.gov/results, resolves Yes if so.")
    judge = examiner(question, pages=[ReadPage(page_url, "News", page_text)])
    answer = answer_for(question, probability_percent=100, status=status, confirmation_url=page_url,
                        confirmation_quote=QUOTE)  # fmt: skip
    refused(judge, answer)
    assert judge.examine(answer).probability == highest


def test_choices_must_match_and_add_up(questions):
    question = questions[CHOICE]
    good = answer_for(question)["probabilities"]
    judge = examiner(question)
    assert "missing" in refused(judge, answer_for(question, probabilities=good[1:]))
    doubled = [{**p, "percent": p["percent"] * 2} for p in good]
    assert "not 100" in refused(judge, answer_for(question, probabilities=doubled))
    wrong = [{**good[0], "option": "Nobody"}, *good[1:]]
    assert "isn't one of the options" in refused(judge, answer_for(question, probabilities=wrong))


def test_no_choice_is_ever_ruled_out(questions):
    question = questions[CHOICE]
    names = question.options
    sure = [{"option": o, "percent": 100 if o == names[0] else 0} for o in names]
    judge = examiner(question)
    refused(judge, answer_for(question, probabilities=sure))
    chances = judge.examine(answer_for(question, probabilities=sure)).options
    assert min(chances.values()) >= 0.0099 and sum(chances.values()) == pytest.approx(1)


def test_floor_never_breaks_the_total():
    for shares in ([1, 0, 0], [0.5, 0.5, 0.0], [0.98, 0.012, 0.008], [0.25] * 4):
        result = with_floor(shares, 0.01)
        assert sum(result) == pytest.approx(1) and min(result) >= 0.0099


def test_a_thousandfold_unit_slip_is_noticed(questions):
    question = replace(questions[NUMERIC], lower=0, upper=1000, open_upper=True, zero_point=None,
                       cdf_size=201, unit="thousands")  # fmt: skip
    points = {f"p{k}": v for k, v in zip((5, 10, 25, 50, 75, 90, 95), (100, 110, 120, 130, 140, 150, 160))}
    message = refused(examiner(question), answer_for(question, percentiles=points, latest_value=130_000))
    assert "units" in message


def test_answers_outside_the_range_are_questioned(questions):
    question = replace(questions[NUMERIC], lower=0, upper=100, open_upper=True, zero_point=None, cdf_size=201)
    points = {f"p{k}": v for k, v in zip((5, 10, 25, 50, 75, 90, 95), (900, 950, 990, 1000, 1010, 1050, 1100))}
    message = refused(examiner(question), answer_for(question, percentiles=points, latest_value=1000))
    assert "outside the question's range" in message


def test_too_narrow_a_range_is_compared_with_history(questions):
    now = date(2026, 6, 1)
    values = 100 + np.cumsum(np.random.default_rng(1).normal(0, 2, 700))
    history = History("FRED", "TEST", [now - timedelta(days=699 - n) for n in range(700)], values)
    last = history.latest
    question = replace(questions[NUMERIC], lower=last - 100, upper=last + 100, zero_point=None, cdf_size=201,
                       open_lower=True, open_upper=True)  # fmt: skip
    question = replace(question, resolve_time=question.now() + timedelta(days=30))
    steps = (-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3)
    narrow = {f"p{k}": last + d for k, d in zip((5, 10, 25, 50, 75, 90, 95), steps)}
    judge = examiner(question, histories=[history])
    assert "9 of 10 past periods" in refused(judge, answer_for(question, percentiles=narrow, latest_value=last))
    judge.examine(answer_for(question, percentiles=narrow, latest_value=last))  # its call the second time


def test_probability_on_past_dates_is_questioned(questions):
    question = questions[DATE]
    middle = curves.value_at(question, 0.6)
    question = replace(question, pretend_now=curves.datetime.fromtimestamp(float(middle), curves.timezone.utc))
    assert "already passed" in refused(examiner(question), answer_for(question))


def test_saved_curve_must_exist_and_agree(questions):
    question = questions[NUMERIC]
    assert "no curve has been saved" in refused(examiner(question), answer_for(question, use_saved_curve=True))
    lopsided = list(np.clip(np.linspace(0, 1, question.cdf_size) * 8, 0, 1))
    judge = examiner(question, saved_curve=lopsided)
    assert "disagree" in refused(judge, answer_for(question, use_saved_curve=True))


def test_junk_is_refused_not_crashed_on(questions):
    for question in questions.values():
        for junk in ({}, {"reasoning": 5}, answer_for(question) | {"reasoning": ""},
                     answer_for(question) | {"percentiles": "x", "probabilities": 3,
                                             "probability_percent": "lots"}):  # fmt: skip
            refused(examiner(question), junk)
