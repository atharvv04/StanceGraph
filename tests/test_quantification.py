from itertools import product
from math import fsum

import pytest

from stancegraph.quantification import (
    Prediction, before_pooling, calibrate, change_bounds, classify_change, conditioning, conditional_bounds,
    finite_bounds, quantify, roster_bounds, shapley_effects, simplex_adjustment,
)


def test_binary_adjustment_matches_analytic_inversion_and_boundary():
    matrix = ((.8, .2), (.25, .75))
    assert simplex_adjustment((.58, .42), matrix) == pytest.approx((.6, .4))
    assert simplex_adjustment((0., 1.), matrix) == (0., 1.)
    assert simplex_adjustment((.7, .3), ((.5, .5), (.5, .5))) is None


def test_three_class_adjustment_preserves_irrelevance_and_detects_rank_loss():
    matrix = ((.7, .2, .1), (.1, .8, .1), (.1, .3, .6))
    reference = (.25, .5, .25)
    observed = tuple(fsum(x*w for x, w in zip(col, reference)) for col in zip(*matrix))
    assert simplex_adjustment(observed, matrix) == pytest.approx(reference)
    outside = simplex_adjustment((1., 0., 0.), matrix)
    assert outside == (1., 0., 0.)
    almost_singular = ((.6, .3, .1), (.3, .6, .1), (.3, .5999, .1001))
    assert conditioning(almost_singular)["condition"] > 30
    assert simplex_adjustment(observed, almost_singular) is None


def test_aggregation_and_clipping_do_not_commute():
    rows = [
        Prediction("1", "large", (1., 0.), weight=9.),
        Prediction("2", "small", (0., 1.)),
    ]
    training = [Prediction(str(i), str(i), (float(p == 0), float(p == 1)))
                for i, p in enumerate([0, 0, 1, 0, 1, 1, 1, 1])]
    fit = calibrate(training, [0]*4 + [1]*4, 2)
    assert quantify(rows, fit, policy="statement")["cc"] == pytest.approx((.9, .1))
    assert quantify(rows, fit, policy="equal_actor")["cc"] == (.5, .5)
    assert quantify(rows, fit, policy="equal_actor")["acc"] != before_pooling(rows, fit)


def test_known_population_weighted_bounds_are_sharp_by_enumeration():
    baseline = [(0.3, True), (0.2, True), (0.4, False)]
    feasible = [
        sum(value*weight for value, weight in zip(y, [.3, .2, .4])) + residual
        for y in product((False, True), repeat=3)
        if sum(flag != recorded for flag, (_, recorded) in zip(y, baseline)) <= 1
        for residual in (0., .1)
    ]
    assert finite_bounds(baseline, error_budget=1) == pytest.approx((min(feasible), max(feasible)))
    assert finite_bounds([], error_budget=0) == (0., 1.)
    assert change_bounds((.25, .5), (.45, .55)) == pytest.approx((-.05, .30))
    assert classify_change((-.05, .30), .15) is None
    assert classify_change((.16, .30), .15) is True
    assert classify_change((-.10, .10), .15) is False


def test_known_roster_without_counts_requires_within_actor_assumption():
    assert conditional_bounds(.5, .25) == (.375, .625)
    assert roster_bounds({"a", "b"}, {"a": 1.}, .25) == (.375, 1.)
    assert roster_bounds({"a", "b"}, {}, .25) == (0., 1.)
    with pytest.raises(ValueError):
        roster_bounds({"a"}, {"hidden_actor": 1.}, .25)


def test_shapley_allocates_interaction_and_reconstructs():
    name_a, name_b = "actor", "correction"
    effects = shapley_effects((name_a, name_b), {
        frozenset(): 0., frozenset({name_a}): .10, frozenset({name_b}): .20,
        frozenset({name_a, name_b}): .50,
    })
    assert effects["effects"] == pytest.approx({name_a: .20, name_b: .30})
    assert effects["residual"] == pytest.approx(0.)


def test_missing_dev_class_remains_unavailable():
    rows = [Prediction("1", "a", (.9, .1))]
    fit = calibrate(rows, [0], 2)
    output = quantify(rows, fit, soft_available=False)
    assert output["cc"] == (1., 0.)
    assert all(output[k] is None for k in ("pcc", "acc", "pacc", "emq"))
