"""Repeated controlled experiments bootstrapped from real annotated rating profiles."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import date, timedelta
from random import Random
from statistics import mean

from .change import TransitionSettings, decompose, percentile, transition
from .measurement import Measurement, canonicalize


SCENARIOS = {
    "unaltered": "Equivalent continuing actors and source composition.",
    "duplicate_injection": "Repeated canonical IDs may shift statement weighting; deduplication preserves the estimate.",
    "entry_exit": "Changed actor roster with stable continuing actors; measured aggregate may shift.",
    "contribution_weights": "Different numbers of new statements for selected actors; equal-actor estimates should resist.",
    "issue_attention": "An increase in speech on another issue leaves the selected issue unchanged.",
    "random_removal": "Less evidence should increase abstention or sampling sensitivity.",
    "source_mix": "Selective source reweighting can mimic change even among matched actors.",
    "known_within_change": "Controlled actor labels cross the support threshold in the later period.",
    "known_small_change": "Two of eight actors cross the support threshold; assess the cost of conservative gates.",
    "label_noise": "Rating sign flips introduce measurement error without changing the underlying profiles.",
    "window_shift": "Moved occurrence dates alter window counts and may increase abstention.",
}


def synthetic_periods(profiles, rng, trial):
    days = (date(2000, 1, 25), date(2000, 2, 25))
    periods = [[], []]
    keys = sorted(profiles)
    for actor in range(8):
        key = keys[actor % len(keys)]
        ratings = rng.choices(profiles[key], k=3)
        # Cross three controlled publishers with one rating sample per publisher.
        for window, day in enumerate(days):
            for i, rating in enumerate(ratings):
                statement = f"sim-{trial}-{window}-{actor}-{i}"
                periods[window].append(Measurement(
                    observation_id=statement, statement_id=statement, organization_id="sim-organization",
                    actor_id=f"sim-actor-{actor}", issue_id="selected-issue", day=day,
                    rating=rating, origin="ai", publisher=f"sim-publisher-{i}", document_id=statement,
                ))
    return periods


def perturb(name, first, second, rng):
    selected = second[:]
    truth = 0.0
    if name == "duplicate_injection":
        subset = [row for row in second if row.rating > 0] or second[:3]
        selected += [replace(row, observation_id=f"{row.observation_id}-repeat-{i}")
                     for row in subset for i in range(4)]
    elif name == "entry_exit":
        replacing = {f"sim-actor-{i}" for i in rng.sample(range(8), 3)}
        selected = [row if row.actor_id not in replacing else
                    replace(row, actor_id=f"{row.actor_id}-new", rating=-2)
                    for row in second]
    elif name == "contribution_weights":
        per_actor = defaultdict(list)
        for row in second:
            per_actor[row.actor_id].append(row)
        high = sorted(per_actor, key=lambda k: (mean(row.rating for row in per_actor[k]), k))[-2:]
        selected += [replace(row, statement_id=f"{row.statement_id}-new-{i}",
                             observation_id=f"{row.observation_id}-new-{i}",
                             document_id=f"{row.document_id}-new-{i}")
                     for actor in high for row in per_actor[actor] for i in range(3)]
    elif name == "issue_attention":
        selected += [replace(row, statement_id=f"{row.statement_id}-other-{i}",
                             observation_id=f"{row.observation_id}-other-{i}",
                             issue_id="another-issue", rating=-2)
                     for row in second for i in range(3)]
    elif name == "random_removal":
        selected = [row for row in second if rng.random() >= .45]
    elif name == "source_mix":
        # Correlate the surviving outlets with reported stance in the perturbed period.
        selected = [row for row in second if row.rating > 0 or row.publisher != "sim-publisher-2"]
        selected += [replace(row, statement_id=f"{row.statement_id}-source-extra-{i}",
                             observation_id=f"{row.observation_id}-source-extra-{i}",
                             publisher="sim-selected-publisher", document_id=f"{row.document_id}-source-extra-{i}")
                     for row in second if row.rating < 0 for i in range(4)]
    elif name in {"known_within_change", "known_small_change"}:
        first = [replace(row, rating=-1) for row in first]
        affected = 6 if name == "known_within_change" else 2
        selected = [replace(row, rating=1) if int(row.actor_id.rsplit("-", 1)[1]) < affected else
                    replace(row, rating=-1) for row in second]
        truth = affected / 8
    elif name == "label_noise":
        selected = [replace(row, rating=-row.rating) if rng.random() < .22 else row for row in second]
    elif name == "window_shift":
        selected = [replace(row, day=row.day + timedelta(days=7))
                    if rng.random() < .32 else row for row in second]
    elif name != "unaltered":
        raise ValueError(f"unknown perturbation {name}")
    return first, selected, truth


def evaluate_trial(first, second, truth, settings):
    pooled = [
        [replace(row, issue_id="pooled-issues") for row in rows if row.day.month == month]
        for month, rows in enumerate((first, second), 1)
    ]
    pooled_naive = decompose(*pooled)["metrics"]["p_ge_1"]
    first = [row for row in first if row.issue_id == "selected-issue" and row.day.month == 1]
    second = [row for row in second if row.issue_id == "selected-issue" and row.day.month == 2]
    dedup_first, _ = canonicalize(first)
    dedup_second, _ = canonicalize(second)
    raw = decompose(first, second)["metrics"]["p_ge_1"]
    decomposed = decompose(dedup_first, dedup_second)["metrics"]["p_ge_1"]
    equal = decompose(dedup_first, dedup_second, "equal_actor")["metrics"]["p_ge_1"]
    assessed = transition(dedup_first, dedup_second, settings)
    alert = "evidence_supported_change"
    estimates = {
        "raw_statement": raw["observed_change"] if raw else None,
        "raw_pooled_issues": pooled_naive["observed_change"] if pooled_naive else None,
        "canonical_statement": decomposed["observed_change"] if decomposed else None,
        "equal_actor": equal["observed_change"] if equal else None,
        "matched_actor": decomposed["matched_equal_change"] if decomposed else None,
        "fixed_composition": decomposed["fixed_baseline_change"] if decomposed else None,
        "composition_within": decomposed["within_overlap"] if decomposed else None,
        "uncertainty_gate": assessed["estimate"],
    }
    statuses = {
        key: ("abstain" if estimate is None else "change" if abs(estimate) > settings.margin else "no_alert")
        for key, estimate in estimates.items()
    }
    statuses["uncertainty_gate"] = ("change" if assessed["status"] == alert else
                                    "abstain" if assessed["status"] == "insufficient_evidence" else "no_alert")
    return {
        "truth": truth, "estimates": estimates, "alerts": statuses,
        "gated_status": assessed["status"],
        "residual": abs(decomposed["reconstruction_residual"]) if decomposed else None,
    }


def wilson(successes, total):
    z = 1.959964
    p = successes / total
    center = (p + z*z / (2 * total)) / (1 + z*z / total)
    half = z * (p * (1 - p) / total + z*z / (4 * total**2))**.5 / (1 + z*z / total)
    return [max(0.0, center - half), min(1.0, center + half)]


def run_robustness(rows, *, trials=200, seed=617):
    if trials < 1:
        raise ValueError("choose at least one controlled trial")
    profiles = defaultdict(list)
    for row in rows:
        profiles[row.actor_id].append(row.rating)
    if len(profiles) < 2:
        raise ValueError("need at least two observed actor rating profiles for a seeded benchmark")
    settings = TransitionSettings(bootstrap_trials=200, seed=seed)
    results = {}
    for name, expectation in SCENARIOS.items():
        simulations = []
        for trial in range(trials):
            rng = Random(seed + trial)
            first, second = synthetic_periods(profiles, rng, trial)
            simulations.append(evaluate_trial(*perturb(name, first, second, rng), settings))
        method_results = {}
        for method in simulations[0]["estimates"]:
            estimates = [abs(row["estimates"][method] - row["truth"]) for row in simulations
                         if row["estimates"][method] is not None and row["alerts"][method] != "abstain"]
            alerts = Counter(row["alerts"][method] for row in simulations)
            method_results[method] = {
                "absolute_error_mean_among_answered": mean(estimates) if estimates else None,
                "absolute_error_trial_p025_p975": [percentile(estimates, q) for q in (.025, .975)]
                if estimates else None,
                "alert_rate": alerts["change"] / trials, "alert_rate_wilson_95": wilson(alerts["change"], trials),
                "abstention_rate": alerts["abstain"] / trials,
                "abstention_rate_wilson_95": wilson(alerts["abstain"], trials),
            }
        results[name] = {
            "expected_behavior": expectation, "true_within_actor_change": simulations[0]["truth"],
            "methods": method_results,
            "transition_statuses": dict(Counter(row["gated_status"] for row in simulations)),
            "max_reconstruction_residual": max(row["residual"] or 0 for row in simulations),
        }
    return {
        "schema_version": "1.0", "data_kind": "controlled_simulation_real_ai_rating_profiles",
        "settings": {"trials_per_scenario": trials, "seed": seed, "transition": asdict(settings),
                     "simulation_actors": 8, "simulation_publishers": 3},
        "seed_actors": sorted(profiles), "seed_ratings": sum(map(len, profiles.values())), "results": results,
    }
