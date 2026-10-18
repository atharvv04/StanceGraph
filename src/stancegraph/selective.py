"""Coverage-matched evaluation against latent, independently simulated stance changes."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date
from math import exp, sqrt
from random import Random
from statistics import mean

from .change import TransitionSettings, decompose, transition
from .measurement import Measurement
from .robustness import wilson


DEVELOPMENT_SEED = 31819
TEST_SEED = 78109
REFERENCE_MARGIN = .15
DECISION_MARGINS = (.10, .15, .20, .25)


@dataclass(frozen=True)
class Trial:
    id: int
    overlap: int
    volume: int
    source_bias: float
    rating_noise: float
    intensity: float
    shift_profile: str
    reference_change: float
    statement_estimate: float
    equal_actor_estimate: float
    matched_estimate: float
    evidence_estimate: float | None
    assurance: tuple[float, float] | None


def sigmoid(x):
    return 1 / (1 + exp(-x))


def simulate(rng, trial, *, evaluation):
    actors = tuple(range(12))
    overlap = rng.choice((3, 5, 7))
    volume = rng.choice((2, 4, 8))
    bias = rng.choice((0., .45, .95))
    noise = rng.choice((0., .10, .25))
    intensity = rng.choice((0., .40, .80, 1.35, 2.0))
    direction = rng.choice((-1, 1))
    # Evaluation reserves a different assignment pattern and heterogeneous group responses.
    profile = rng.choice(("diffuse", "concentrated", "polarizing") if evaluation
                         else ("diffuse", "concentrated"))
    strengths = [rng.gauss(-.15, .95) for _ in actors]
    affected = set(rng.sample(actors, 5))
    shifts = [
        direction * intensity * (rng.uniform(.7, 1.3) if profile == "diffuse" else
                                 1.7 if i in affected else -.8 if profile == "polarizing" else 0.)
        for i in actors
    ]
    reference = mean(sigmoid(x + shift) - sigmoid(x) for x, shift in zip(strengths, shifts))
    observed0 = set(rng.sample(actors, 7))
    observed1 = set(rng.sample(sorted(observed0), overlap)) | set(
        rng.sample(sorted(set(actors) - observed0), 7 - overlap))
    outlet_bias = [-.8, -.25, .3, .75]
    # Shared document shocks make evidence dependent across actors in the same outlet/round.
    shocks = [[[rng.gauss(0, .55) for _ in outlet_bias] for _ in range(volume + 2)] for _ in range(2)]
    periods = []
    for period, observed in enumerate((observed0, observed1)):
        day = date(2001, period + 1, 15)
        evidence = []
        for actor in sorted(observed):
            contributions = max(1, volume + rng.choice((-1, 0, 0, 1, 2)))
            for index in range(contributions):
                weights = [exp((bias if period else -bias / 2) * x) for x in outlet_bias]
                outlet = rng.choices(range(4), weights=weights)[0]
                logit = strengths[actor] + period * shifts[actor] + outlet_bias[outlet] + shocks[period][index][outlet]
                favorable = rng.random() < sigmoid(logit)
                rating = rng.choice((1, 1, 2)) if favorable else rng.choice((-2, -1, -1, 0))
                if rng.random() < noise:
                    rating = rng.choice(tuple(item for item in (-2, -1, 0, 1, 2) if item != rating))
                key = f"controlled-{trial}-{period}-{actor}-{index}"
                evidence.append(Measurement(key, key, "controlled", f"sim-{actor}", "sim-issue",
                                            day, rating, "ai", f"outlet-{outlet}", f"doc-{period}-{index}-{outlet}"))
        periods.append(evidence)
    return periods, (overlap, volume, bias, noise, intensity, profile, reference)


def generate(n, seed, *, evaluation):
    rng = Random(seed)
    curves = []
    settings = TransitionSettings(margin=REFERENCE_MARGIN, bootstrap_trials=200, seed=seed)
    for k in range(n):
        (first, second), specification = simulate(rng, k, evaluation=evaluation)
        metric = decompose(first, second)["metrics"]["p_ge_1"]
        equal = decompose(first, second, "equal_actor")["metrics"]["p_ge_1"]
        assessed = transition(first, second, settings)
        envelope = assessed.get("sensitivity_envelope")
        curves.append(Trial(k, *specification, metric["observed_change"], equal["observed_change"],
                            metric["matched_equal_change"], assessed["estimate"],
                            tuple(envelope) if envelope is not None else None))
    return curves


def interval_decision(bounds, margin):
    if bounds is None:
        return None
    low, high = bounds
    if low > margin or high < -margin:
        return True
    if -margin < low <= high < margin:
        return False
    return None


def outcomes(trials, decisions, reference_margin=REFERENCE_MARGIN):
    if len(trials) != len(decisions) or not trials:
        raise ValueError("each trial requires one decision or abstention")
    truth = [abs(row.reference_change) >= reference_margin for row in trials]
    pairs = list(zip(truth, decisions))
    tp = sum(positive and decision is True for positive, decision in pairs)
    tn = sum(not positive and decision is False for positive, decision in pairs)
    fp = sum(not positive and decision is True for positive, decision in pairs)
    fn = sum(positive and decision is False for positive, decision in pairs)
    abstain_pos = sum(positive and decision is None for positive, decision in pairs)
    abstain_neg = sum(not positive and decision is None for positive, decision in pairs)
    n_pos = tp + fn + abstain_pos
    n_neg = tn + fp + abstain_neg
    accepted = tp + tn + fp + fn
    divide = lambda x, y: x / y if y else None
    return {
        "total": len(pairs), "positives": n_pos, "negatives": n_neg, "accepted": accepted,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn, "abstained_positives": abstain_pos,
        "abstained_negatives": abstain_neg, "coverage": accepted / len(pairs),
        "accepted_error_rate": divide(fp + fn, accepted),
        "accepted_error_rate_wilson_95": wilson(fp + fn, accepted) if accepted else None,
        "false_alert_rate_all_negatives": divide(fp, n_neg),
        "false_alert_rate_accepted_negatives": divide(fp, fp + tn),
        "recall_all_positives": divide(tp, n_pos),
        "recall_accepted_positives": divide(tp, tp + fn),
        "missed_or_abstained_rate_all_positives": divide(fn + abstain_pos, n_pos),
        "precision": divide(tp, tp + fp),
    }


def point_rule(estimate, margin):
    return abs(estimate) > margin if estimate is not None else None


def decisions(trials, method, margin):
    if method == "abstain_all":
        return [None] * len(trials)
    if method == "uncertainty_gate":
        return [interval_decision(trial.assurance, margin) for trial in trials]
    field = {"statement": "statement_estimate", "equal_actor": "equal_actor_estimate",
             "composition_no_abstention": "matched_estimate", "minimum_evidence": "evidence_estimate"}[method]
    return [point_rule(getattr(trial, field), margin) for trial in trials]


def confidence_order(trials, method, margin):
    field = {"statement": "statement_estimate", "equal_actor": "equal_actor_estimate",
             "composition_no_abstention": "matched_estimate", "minimum_evidence": "evidence_estimate"}[method]
    ranking = []
    for i, row in enumerate(trials):
        estimate = getattr(row, field)
        if estimate is not None:
            confidence = abs(abs(estimate) - margin) * sqrt(row.overlap * row.volume)
            ranking.append((confidence, i))
    return sorted(ranking, key=lambda value: (-value[0], value[1]))


def interval_order(trials, margin):
    ranked = []
    for index, row in enumerate(trials):
        if row.assurance is None:
            continue
        lo, hi = row.assurance
        distance = max(lo - margin, -margin - hi, min(lo + margin, margin - hi))
        ranked.append((distance, index))
    return sorted(ranked, key=lambda value: (-value[0], value[1]))


BASELINES = ("statement", "equal_actor", "composition_no_abstention", "minimum_evidence")


def ranked_decisions(predictions, order, count):
    chosen = {index for _, index in order[:count]}
    return [decision if i in chosen else None for i, decision in enumerate(predictions)]


def compare(trials, margin):
    strict = outcomes(trials, decisions(trials, "uncertainty_gate", margin))
    full = {name: outcomes(trials, decisions(trials, name, margin))
            for name in (*BASELINES, "abstain_all", "uncertainty_gate")}
    matched = {"uncertainty_gate": strict}
    curves = {"uncertainty_gate": [strict]}
    counts = sorted({round(len(trials) * rate) for rate in (0., .10, .25, .40, .55, .70, .85, 1.)}
                    | {strict["accepted"]})
    for name in BASELINES:
        ranking = confidence_order(trials, name, margin)
        predictions = decisions(trials, name, margin)
        curves[name] = [outcomes(trials, ranked_decisions(predictions, ranking, n)) for n in counts]
        matched[name] = outcomes(trials, ranked_decisions(predictions, ranking, strict["accepted"]))
    assured_order = interval_order(trials, margin)
    minimum_predictions = decisions(trials, "minimum_evidence", margin)
    curves["interval_rank_diagnostic"] = [
        outcomes(trials, ranked_decisions(minimum_predictions, assured_order, n)) for n in counts
    ]
    return {"decision_margin": margin, "unfiltered": full, "matched_coverage": matched, "curves": curves}


def run_selective(development_n=400, test_n=1600):
    if min(development_n, test_n) < 1:
        raise ValueError("run both independent simulation sets")
    dev = generate(development_n, DEVELOPMENT_SEED, evaluation=False)
    test = generate(test_n, TEST_SEED, evaluation=True)
    groups = defaultdict(list)
    for row in test:
        for field in ("overlap", "volume", "source_bias", "rating_noise", "intensity", "shift_profile"):
            groups[(field, getattr(row, field))].append(row)
    return {
        "data_kind": "controlled_latent_reference_simulation", "schema_version": "1.1",
        "settings": {"reference_margin": REFERENCE_MARGIN, "decision_margins": DECISION_MARGINS,
                     "development_seed": DEVELOPMENT_SEED, "evaluation_seed": TEST_SEED,
                     "evaluation_holdout_pattern": "polarizing latent shifts",
                     "reference": "equal probability change over the 12-member latent continuing roster",
                     "missingness": "changes in observed speakers; the simulated roster does not change",
                     "confidence": "absolute distance from boundary times sqrt of nominal matched evidence",
                     "interval_rank_diagnostic": "rank by worst-case signed distance; diagnostic above strict coverage, not a relaxed operational gate",
                     "decision_threshold": "strict comparison with the margin"},
        "development": compare(dev, REFERENCE_MARGIN),
        "evaluation": [compare(test, margin) for margin in DECISION_MARGINS],
        "subgroups": [{"factor": k, "level": level, "results": compare(rows, REFERENCE_MARGIN)["matched_coverage"]}
                      for (k, level), rows in sorted(groups.items())],
        "evaluation_trials": [asdict(row) for row in test],
    }
