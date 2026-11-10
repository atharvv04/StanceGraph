"""Native-label prevalence, finite-population sensitivity, and pipeline attribution."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import ceil, comb, fsum, hypot, isfinite, sqrt
from statistics import mean


@dataclass(frozen=True, slots=True)
class Prediction:
    key: str
    actor: str
    scores: tuple[float, ...]
    publisher: str | None = None
    weight: float = 1.

    def __post_init__(self):
        if (len(self.scores) not in (2, 3) or any(not isfinite(x) or x < 0 for x in self.scores)
                or abs(fsum(self.scores) - 1.) > 1e-7 or not isfinite(self.weight) or self.weight <= 0):
            raise ValueError("require two or three native probabilities and a positive finite weight")

    @property
    def hard(self):
        return max(range(len(self.scores)), key=self.scores.__getitem__)


def weighted_rows(rows, policy):
    """Normalize contribution weights by actor when estimating an equal-actor mean."""
    if policy not in {"statement", "equal_actor"}:
        raise ValueError("unknown prevalence weighting")
    if policy == "statement":
        return [row.weight for row in rows]
    mass = defaultdict(float)
    for row in rows:
        mass[row.actor] += row.weight
    return [row.weight / mass[row.actor] for row in rows]


def observed_vector(rows, weights, *, soft):
    total = fsum(weights)
    return tuple(fsum(w * (r.scores[k] if soft else r.hard == k) for r, w in zip(rows, weights)) / total
                 for k in range(len(rows[0].scores)))


@dataclass(frozen=True, slots=True)
class Calibration:
    counts: tuple[int, ...]
    # Row j is E[prediction vector | published native class j].
    hard: tuple[tuple[float, ...], ...] | None
    soft: tuple[tuple[float, ...], ...] | None
    priors: tuple[float, ...] | None
    support_error: float | None


def calibrate(rows, gold, classes, *, support=1, policy="statement"):
    if len(rows) != len(gold) or classes not in (2, 3):
        raise ValueError("pair every calibration prediction with a native label")
    if any(len(r.scores) != classes for r in rows) or any(not 0 <= y < classes for y in gold):
        raise ValueError("calibration label inventory mismatch")
    count = Counter(gold)
    weights = weighted_rows(rows, policy)
    if not rows:
        return Calibration((0,) * classes, None, None, None, None)
    error = fsum(w for row, y, w in zip(rows, gold, weights) if (row.hard == support) != (y == support))
    error /= fsum(weights)
    if len(count) < classes:
        return Calibration(tuple(count[k] for k in range(classes)), None, None, None, error)
    by_class = [[(r, w) for r, y, w in zip(rows, gold, weights) if y == k] for k in range(classes)]
    priors = tuple(fsum(w for _, w in items) / fsum(weights) for items in by_class)
    matrices = [tuple(observed_vector(*map(list, zip(*items)), soft=soft) for items in by_class)
                for soft in (False, True)]
    return Calibration(tuple(count[k] for k in range(classes)), *matrices, priors, error)


def _dot(a, b):
    return fsum(x*y for x, y in zip(a, b))


def _difference(a, b):
    return tuple(x-y for x, y in zip(a, b))


def _design(matrix):
    return [_difference(m, matrix[0]) for m in matrix[1:]]


def conditioning(matrix):
    if matrix is None:
        return {"condition": None, "min_contrast_separation": None}
    design = _design(matrix)
    a = _dot(design[0], design[0])
    if len(design) == 1:
        return {"condition": 1. if a > 1e-16 else None, "min_contrast_separation": sqrt(a)}
    b, c = _dot(design[0], design[1]), _dot(design[1], design[1])
    high = (a+c + hypot(a-c, 2*b))/2
    low = max(0., (a*c-b*b)/high) if high else 0.
    return {"condition": sqrt(high/low) if low > 1e-16 else None,
            "min_contrast_separation": sqrt(low)}


def simplex_adjustment(observed, matrix, *, max_condition=30):
    """ACC/PACC via minimum squared residual on the two- or three-class simplex."""
    diag = conditioning(matrix)
    if diag["condition"] is None or diag["condition"] > max_condition:
        return None
    columns = _design(matrix)
    y = _difference(observed, matrix[0])
    if len(matrix) == 2:
        p = min(1., max(0., _dot(columns[0], y)/_dot(columns[0], columns[0])))
        return 1-p, p
    u, v = columns
    aa, ab, bb, ay, by = _dot(u, u), _dot(u, v), _dot(v, v), _dot(u, y), _dot(v, y)
    determinant = aa*bb-ab*ab
    first, second = (bb*ay-ab*by)/determinant, (aa*by-ab*ay)/determinant
    if min(first, second, 1-first-second) >= 0:
        return 1-first-second, first, second
    candidates = []
    for i, j in combinations(range(3), 2):
        direction = _difference(matrix[j], matrix[i])
        p = min(1., max(0., _dot(direction, _difference(observed, matrix[i]))/_dot(direction, direction)))
        fitted = [(1-p)*a+p*b for a, b in zip(matrix[i], matrix[j])]
        candidates.append((_dot(_difference(observed, fitted), _difference(observed, fitted)),
                           tuple(1-p if k == i else p if k == j else 0. for k in range(3))))
    return min(candidates)[1]


def emq(rows, weights, priors):
    """Saerens et al. EM on classifier posteriors with prior reweighting."""
    if priors is None:
        return None
    value = priors
    total = fsum(weights)
    for _ in range(1000):
        shifted = defaultdict(float)
        for row, weight in zip(rows, weights):
            scores = [max(1e-10, raw)*p/old for raw, p, old in zip(row.scores, value, priors)]
            norm = fsum(scores)
            for k, probability in enumerate(scores):
                shifted[k] += weight * probability / norm
        revised = tuple(shifted[k]/total for k in range(len(priors)))
        if max(abs(a-b) for a, b in zip(value, revised)) < 1e-8:
            return revised
        value = revised
    return None


def quantify(rows, calibration, *, policy="statement", soft_available=True):
    if not rows:
        return dict.fromkeys(("cc", "pcc", "acc", "pacc", "emq"))
    weights = weighted_rows(rows, policy)
    hard = observed_vector(rows, weights, soft=False)
    soft = observed_vector(rows, weights, soft=True) if soft_available else None
    return {
        "cc": hard, "pcc": soft, "acc": simplex_adjustment(hard, calibration.hard),
        "pacc": simplex_adjustment(soft, calibration.soft) if soft is not None else None,
        "emq": emq(rows, weights, calibration.priors) if soft_available else None,
    }


def before_pooling(rows, calibration, *, publisher_calibrations=None):
    """Correct actor groups, optionally within publisher, then average with actor mass."""
    buckets = defaultdict(list)
    for row in rows:
        buckets[row.actor, row.publisher if publisher_calibrations else None].append(row)
    by_actor = defaultdict(list)
    for (actor, publisher), group in buckets.items():
        fit = (publisher_calibrations or {}).get(publisher, calibration)
        adjusted = quantify(group, fit, soft_available=False)["acc"]
        if adjusted is None:
            return None
        by_actor[actor].append((fsum(r.weight for r in group), adjusted))
    if not by_actor:
        return None
    return tuple(mean(fsum(w*p[k] for w, p in group)/fsum(w for w, _ in group)
                      for group in by_actor.values())
                 for k in range(len(next(iter(by_actor.values()))[0][1])))


def finite_bounds(observed_mass, *, error_budget=0):
    """Sharp weighted binary bounds with known total mass one and a capped number of flips."""
    pairs = list(observed_mass)
    total = fsum(w for w, _ in pairs)
    if (type(error_budget) is not int or error_budget < 0 or total > 1 + 1e-9
            or any(w < 0 or not isfinite(w) or type(y) is not bool for w, y in pairs)):
        raise ValueError("invalid population mass or error budget")
    positive = sorted((w for w, y in pairs if y), reverse=True)
    negative = sorted((w for w, y in pairs if not y), reverse=True)
    coded = fsum(positive)
    return max(0., coded-fsum(positive[:error_budget])), min(1., coded+max(0., 1-total)+fsum(negative[:error_budget]))


def conditional_bounds(share, missing_mass):
    if not 0 <= share <= 1 or not 0 <= missing_mass <= 1:
        raise ValueError("share and conditional missing mass must be probabilities")
    return finite_bounds(((share*(1-missing_mass), True), ((1-share)*(1-missing_mass), False)))


def roster_bounds(roster, verified_actor_shares, within_actor_missing_mass):
    """Known roster with unknown actor volumes under a declared within-actor mass cap."""
    roster = set(roster)
    if not roster or not verified_actor_shares.keys() <= roster:
        raise ValueError("verified actor rates must belong to a nonempty roster")
    intervals = [conditional_bounds(verified_actor_shares[k], within_actor_missing_mass)
                 if k in verified_actor_shares else (0., 1.) for k in sorted(roster)]
    return mean(i[0] for i in intervals), mean(i[1] for i in intervals)


def change_bounds(first, second):
    return second[0]-first[1], second[1]-first[0]


def error_budget(n, rate):
    if n < 0 or not 0 <= rate <= 1:
        raise ValueError("invalid error-budget denominator or rate")
    return min(n, ceil(n*(rate+.10)))


def classify_change(interval, margin):
    a, b = interval
    if a >= margin or b <= -margin:
        return True
    if a > -margin and b < margin:
        return False
    return None


def shapley_effects(factors, evaluations):
    """Order-averaged contributions to a pipeline contrast, with an exact residual check."""
    full, empty = frozenset(factors), frozenset()
    n = len(full)
    if not n or len(evaluations) != 2**n:
        raise ValueError("provide each subset of distinct factors")
    values = {}
    for factor in factors:
        effects = ((evaluations[subset | {factor}]-value)/(n*comb(n-1, len(subset)))
                   for subset, value in evaluations.items() if factor not in subset)
        values[factor] = fsum(effects)
    delta = evaluations[full]-evaluations[empty]
    return {"delta": delta, "effects": values, "residual": delta-fsum(values.values())}
