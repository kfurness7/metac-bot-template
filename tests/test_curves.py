"""Number forecasts always follow Metaculus's rules, whatever the model says."""

from __future__ import annotations

import random
from dataclasses import replace

import numpy as np
import pytest

from bot import curves, settings
from bot.question import DATE, NUMERIC
from tests.pretend import answer_for

LEVELS = (5, 10, 25, 50, 75, 90, 95)


def random_question(base, rng: random.Random):
    lower = rng.choice([0, -50, 1, 1000, 2.5])
    upper = lower + rng.choice([1, 10, 250, 1e6])
    log_scaled = rng.random() < 0.3
    return replace(
        base,
        lower=lower,
        upper=upper,
        open_lower=rng.random() < 0.5,
        open_upper=rng.random() < 0.5,
        zero_point=lower - rng.choice([0.5, 5, 100]) if log_scaled else None,
        cdf_size=rng.choice([201, 201, 201, 13, 32, 102]),
        nominal_lower=None,
        nominal_upper=None,
    )


@pytest.mark.parametrize("seed", range(4))
def test_random_forecasts_come_out_valid(questions, seed):
    rng = random.Random(seed)
    good = 0
    for _ in range(250):
        question = random_question(questions[NUMERIC], rng)
        places = sorted(rng.uniform(-0.2, 1.2) for _ in LEVELS)
        points = {k: float(curves.value_at(question, p)) for k, p in zip(LEVELS, places)}
        try:
            curve = curves.finish(question, curves.from_percentiles(question, points))
        except curves.BadCurve as error:
            assert "outside the range" in str(error)
            continue
        good += 1
        steps = np.diff(curve)
        assert steps.min() >= 5e-05 - 1e-12
        assert steps.max() <= 0.2 * 200 / (question.cdf_size - 1) + 1e-9
        assert question.open_lower or curve[0] == 0
        assert question.open_upper or curve[-1] == pytest.approx(1)
    assert good > 150


def test_the_middle_stays_where_the_model_put_it(questions):
    question = replace(questions[NUMERIC], lower=0, upper=100, zero_point=None, cdf_size=201)
    points = dict(zip(LEVELS, (30, 34, 40, 47, 55, 63, 70)))
    curve = curves.finish(question, curves.from_percentiles(question, points))
    low, middle, high = curves.quantiles(question, curve, (0.05, 0.5, 0.95))
    assert middle == pytest.approx(47, abs=0.6)
    assert 24 < low < 30 and 70 < high < 78  # a little wider, never narrower


def test_there_is_always_room_for_surprises(questions):
    question = replace(questions[NUMERIC], lower=0, upper=100, open_lower=True, open_upper=True,
                       zero_point=None, cdf_size=201)  # fmt: skip
    points = dict(zip(LEVELS, (49.7, 49.8, 49.9, 50, 50.1, 50.2, 50.3)))
    curve = np.array(curves.finish(question, curves.from_percentiles(question, points)))
    x = np.array(curves.grid(question))
    assert curve[x <= 40][-1] > 0.008 and 1 - curve[x >= 60][0] > 0.008
    assert settings.EVEN_SHARE >= 0.01


def test_dates_work(questions):
    question = questions[DATE]
    points = {k: curves.datetime.fromisoformat(answer_for(question)["percentiles"][f"p{k}"])
              .replace(tzinfo=curves.timezone.utc).timestamp() for k in LEVELS}  # fmt: skip
    curve = curves.finish(question, curves.from_percentiles(question, points))
    assert "Percentiles" in curves.describe(question, curve)


@pytest.mark.parametrize("raw", [[0.5] * 201, [float("nan")] * 201, [0, 1], [1.0] * 201])
def test_broken_curves_are_refused(questions, raw):
    question = replace(questions[NUMERIC], open_lower=False, open_upper=False, zero_point=None,
                       lower=0, upper=1, cdf_size=201)  # fmt: skip
    with pytest.raises(curves.BadCurve):
        curves.finish(question, raw)
