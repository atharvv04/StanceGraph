"""Observed change accounting and minimum-evidence transition assessment."""

from dataclasses import asdict, dataclass
from datetime import date
from math import fsum, isfinite
from random import Random
from statistics import mean
from typing import Iterable, Mapping

from .corpus import Corpus
from .measurement import (
    RATINGS, THRESHOLDS, Measurement, Policy, actor_profiles,
)


def contrasts(distribution, threshold):
    """Average score, or probability of a rating at or above the ordinal threshold."""
    if threshold is None:
        return fsum(rating * value for rating, value in zip(RATINGS, distribution))
    return fsum(value for rating, value in zip(RATINGS, distribution) if rating >= threshold)


def decompose_contrast(
    first: Mapping[str, float], second: Mapping[str, float],
    first_weights: Mapping[str, float], second_weights: Mapping[str, float],
):
    """Account for a scalar contrast using only each window's observed actors."""
    if not first or not second:
        return None
    matched = sorted(first.keys() & second.keys())
    entrants = sorted(second.keys() - first.keys())
    exits = sorted(first.keys() - second.keys())
    total_a, total_b = fsum(first_weights.values()), fsum(second_weights.values())
    wa = {actor: first_weights[actor] / total_a for actor in first}
    wb = {actor: second_weights[actor] / total_b for actor in second}
    level_a = fsum(wa[actor] * first[actor] for actor in first)
    level_b = fsum(wb[actor] * second[actor] for actor in second)
    within = fsum((wa[k] + wb[k]) / 2 * (second[k] - first[k]) for k in matched)
    weight = fsum((first[k] + second[k]) / 2 * (wb[k] - wa[k]) for k in matched)
    entry = fsum(wb[k] * second[k] for k in entrants)
    exit_ = -fsum(wa[k] * first[k] for k in exits)
    fixed_total = fsum(wa[k] for k in matched)
    return {
        "first": level_a, "second": level_b, "observed_change": level_b - level_a,
        "within_overlap": within, "weight_overlap": weight, "newly_observed": entry,
        "no_longer_observed": exit_,
        "matched_equal_change": mean(second[k] - first[k] for k in matched) if matched else None,
        "fixed_baseline_change": (
            fsum(wa[k] * (second[k] - first[k]) for k in matched) / fixed_total if matched else None),
        "reconstruction_residual": level_b - level_a - fsum((within, weight, entry, exit_)),
    }


def decompose(first: Iterable[Measurement], second: Iterable[Measurement],
              policy: Policy = "statement", role_factors: Mapping[str, float] | None = None):
    first, second = list(first), list(second)
    if len({(r.organization_id, r.issue_id, r.origin) for r in first + second}) > 1:
        raise ValueError("compare the same organization, issue and label origin")
    a, b = (actor_profiles(rows, policy, role_factors) for rows in (first, second))
    matched = sorted(a.keys() & b.keys())
    entrants = sorted(b.keys() - a.keys())
    exits = sorted(a.keys() - b.keys())
    wa, wb = ({actor: item["weight"] for actor, item in group.items()} for group in (a, b))
    metrics = {}
    for threshold in (None, *THRESHOLDS):
        name = "score_mean" if threshold is None else f"p_ge_{threshold}"
        if not a or not b:
            metrics[name] = None
            continue
        x = {actor: contrasts(p["distribution"], threshold) for actor, p in a.items()}
        y = {actor: contrasts(p["distribution"], threshold) for actor, p in b.items()}
        metrics[name] = decompose_contrast(x, y, wa, wb)
    return {
        "policy": policy, "continuing": matched, "newly_observed": entrants,
        "no_longer_observed": exits, "profiles_first": a, "profiles_second": b,
        "continuing_observed_role_coverage": {
            actor: {"first": a[actor]["roles"], "second": b[actor]["roles"]} for actor in matched
        },
        "metrics": metrics,
    }


@dataclass(frozen=True, slots=True)
class TransitionSettings:
    min_matched: int = 4
    min_evidence_per_actor_window: int = 2
    min_source_documents_per_actor_window: int = 2
    min_publishers_per_window: int = 2
    margin: float = 0.20
    bootstrap_trials: int = 1000
    seed: int = 617
    threshold: int = 1

    def __post_init__(self):
        if (min(self.min_matched, self.min_evidence_per_actor_window,
                self.min_source_documents_per_actor_window, self.min_publishers_per_window) < 1
                or self.bootstrap_trials < 100 or not isfinite(self.margin)
                or not 0 < self.margin < 1 or self.threshold not in THRESHOLDS):
            raise ValueError("invalid transition gates, threshold, bootstrap budget or margin")


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = int(index)
    return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (index - lower)


def sensitivity_interval(shifts: Mapping[str, float], removals, config: TransitionSettings):
    """Return the conditional actor bootstrap and publisher/actor sensitivity envelope."""
    rng = Random(config.seed)
    values = list(shifts.values())
    samples = [mean(rng.choices(values, k=len(values))) for _ in range(config.bootstrap_trials)]
    lo, hi = (percentile(samples, level) for level in (0.025, 0.975))
    influence = [mean(value for key, value in shifts.items() if key != actor)
                 for actor in shifts] if len(shifts) > 1 else []
    possible = [value for count, value in removals if count >= config.min_matched]
    envelope = [min(lo, *possible, *influence), max(hi, *possible, *influence)]
    return [lo, hi], influence, envelope if possible and len(possible) == len(removals) else None


def transition(first: Iterable[Measurement], second: Iterable[Measurement],
               config: TransitionSettings = TransitionSettings()):
    a, b = list(first), list(second)
    decomposition = decompose(a, b)
    fields = decomposition["metrics"][f"p_ge_{config.threshold}"]
    p0, p1 = decomposition["profiles_first"], decomposition["profiles_second"]
    eligible = [
        actor for actor in decomposition["continuing"] if all(
            profile["evidence"] >= config.min_evidence_per_actor_window and
            len(profile["documents"]) >= config.min_source_documents_per_actor_window
            for profile in (p0[actor], p1[actor])
        )
    ]
    published = [len({row.publisher for row in items if row.actor_id in eligible}) for items in (a, b)]
    result = {
        "status": "insufficient_evidence", "eligible_actors": eligible,
        "matched_actors": len(decomposition["continuing"]), "publishers_by_window": published,
        "settings": asdict(config), "contrast": f"p_ge_{config.threshold}", "estimate": None,
        "interval": None, "observed_change": fields["observed_change"] if fields else None,
        "source_sensitivity": [], "claim_scope": "observed discourse; conditional on assessed records",
    }
    if len(eligible) < config.min_matched or min(published) < config.min_publishers_per_window:
        result["reason"] = "matched_actor_evidence_or_publisher_gate"
        return result
    shifts = {
        actor: contrasts(p1[actor]["distribution"], config.threshold)
               - contrasts(p0[actor]["distribution"], config.threshold) for actor in eligible
    }
    # Publisher-cluster removal and actor influence are distinct from the conditional bootstrap.
    all_publishers = sorted({row.publisher for row in a + b if row.actor_id in shifts})
    decreased = []
    for publisher in all_publishers:
        filtered = [actor_profiles(row for row in rows if row.publisher != publisher)
                    for rows in (a, b)]
        x, y = filtered
        cohort = sorted(set(eligible) & x.keys() & y.keys())
        estimate = mean(contrasts(y[k]["distribution"], config.threshold)
                        - contrasts(x[k]["distribution"], config.threshold) for k in cohort) if cohort else None
        decreased.append({"omitted_publisher": publisher, "matched": len(cohort), "estimate": estimate})
    interval, actor_influence, envelope = sensitivity_interval(
        shifts, [(row["matched"], row["estimate"]) for row in decreased], config)
    result.update(estimate=mean(shifts.values()), interval=interval, source_sensitivity=decreased,
                  actor_leave_one_out=actor_influence)
    if envelope is None:
        result["reason"] = "publisher_sensitivity_underdetermined"
        return result
    lower, upper = result["sensitivity_envelope"] = envelope
    margin = config.margin
    if lower > margin or upper < -margin:
        result.update(status="evidence_supported_change", reason="conditional_interval_excludes_margin")
    elif -margin < lower <= upper < margin:
        composition = fields["weight_overlap"] + fields["newly_observed"] + fields["no_longer_observed"]
        if abs(fields["observed_change"]) > margin and abs(composition) > margin:
            result.update(status="composition_associated_change", reason="stable_overlap_material_aggregate_shift")
        else:
            result.update(status="evidence_supported_stability", reason="conditional_equivalence_within_margin")
    else:
        result["reason"] = "uncertainty_overlaps_equivalence_margin"
    return result


def events_near(corpus: Corpus, issue_id: str, day: date, *, as_of: date, days: int = 14):
    if days < 0 or issue_id not in corpus.tables()["issues"]:
        raise ValueError("choose a known issue and a nonnegative window")
    snapshot = corpus.snapshot_ids(as_of)
    available = set(snapshot["evidence"])
    events = set(snapshot["external_events"])
    return [
        {"event_id": row.id, "occurred_on": row.occurred_on.isoformat(), "title": row.title,
         "evidence_ids": sorted(set(row.evidence_ids) & available), "association": "temporal_context"}
        for row in sorted(corpus.external_events, key=lambda r: (r.occurred_on or date.max, r.id))
        if row.id in events and issue_id in row.issue_ids and abs((row.occurred_on - day).days) <= days
    ]
