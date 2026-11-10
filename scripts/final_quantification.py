"""Evaluate joint classifier-error and composition adjustment on frozen reference panels."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random
from statistics import mean

from stancegraph.change import decompose_contrast, percentile
from stancegraph.cli import write_json
from stancegraph.quantification import (
    Prediction, before_pooling, calibrate, change_bounds, classify_change, conditioning,
    conditional_bounds, error_budget, finite_bounds, quantify, roster_bounds, shapley_effects,
)
from stancegraph.reference import ReferenceCorpus


PROTOCOL_SHA256 = "3903d0c21e60459aad3ca06f5672dda86ed27ec8f839f7aacf558fadf97d7eb8"
MARGIN, TRIALS, SEED = .15, 12, 60913
SCENARIOS = ("uniform_removal", "actor_thinning", "support_thinning", "duplicate_replay",
             "contribution_reweighting", "label_error", "label_drift", "combined")
METHODS = ("raw_cc", "statement_cc", "statement_pcc", "statement_acc", "statement_pacc", "statement_emq",
           "equal_actor_cc", "joint_acc", "joint_pacc", "joint_acc_shared_matrix", "actor_then_acc", "publisher_actor_acc",
           "matched_cc", "joint_matched_acc", "smoothed_actor_cc")


@dataclass(frozen=True, slots=True)
class Unit:
    id: str
    actor: str
    claim: str
    day: date
    gold: int
    actor_kind: str
    publisher: str | None
    document: str | None
    affiliation: str | None = None
    scores: tuple[float, ...] | None = None

    def prediction(self, scores):
        return Prediction(self.id, self.actor, scores, self.publisher)


def load_angst(path):
    raw = json.loads(path.read_bytes())
    labels = raw["native_labels"]
    return [
        Unit(x["id"], x["actor"], x["belief"], date.fromisoformat(x["day"]),
             labels.index(x["gold"]), x["actor_kind"], x["publisher"], x["article"],
             scores=one_hot(labels.index(x["prediction"]), len(labels)) if x["prediction"] is not None else None)
        for x in raw["records"]
    ]


def load_reference(path):
    raw = ReferenceCorpus.model_validate_json(path.read_bytes())
    return [
        Unit(r.id, r.actor_id, r.claim_id, r.day, int(raw.labels[r.native_label] == "support"),
             r.actor_kind, r.publisher, r.document_id, r.organization) for r in raw.records
    ], [(w.start, w.stop) for w in raw.windows]


def one_hot(label, classes):
    return tuple(float(i == label) for i in range(classes))


def fit(units, classes):
    available = [u for u in units if u.scores is not None]
    rows, gold = [u.prediction(u.scores) for u in available], [u.gold for u in available]
    pooled = calibrate(rows, gold, classes)
    weighted = calibrate(rows, gold, classes, policy="equal_actor")
    by_publisher = defaultdict(list)
    for row, label in zip(rows, gold):
        by_publisher[row.publisher].append((row, label))
    publishers = {}
    for name, rows_labels in by_publisher.items():
        x, y = map(list, zip(*rows_labels))
        if name is not None and min(y.count(i) for i in range(classes)) >= 8:
            publishers[name] = calibrate(x, y, classes)
    return pooled, weighted, publishers


def score_window(rows, fitted, soft_available):
    pool, actor_fit, publisher_fit = fitted
    canonical = list({r.key: r for r in rows}.values())
    simple = quantify(canonical, pool, soft_available=soft_available)
    joint = quantify(canonical, actor_fit, policy="equal_actor", soft_available=soft_available)
    raw_cc = quantify(rows, pool, soft_available=False)["cc"]
    return {
        "raw_cc": raw_cc,
        **{f"statement_{key}": value for key, value in simple.items()},
        "equal_actor_cc": joint["cc"], "joint_acc": joint["acc"], "joint_pacc": joint["pacc"],
        "joint_acc_shared_matrix": quantify(canonical, pool, policy="equal_actor", soft_available=False)["acc"],
        "actor_then_acc": before_pooling(canonical, actor_fit),
        "publisher_actor_acc": before_pooling(canonical, pool, publisher_calibrations=publisher_fit),
    }


def _support(vector):
    return vector[1] if vector is not None else None


def estimate_pair(windows, fitted, soft_available):
    casts = [score_window(rows, fitted, soft_available) for rows in windows]
    cohort = set.intersection(*[{r.actor for r in rows} for rows in windows])
    metrics = {}
    for method in METHODS:
        if method in {"matched_cc", "joint_matched_acc"}:
            levels = [_support(quantify(list({r.key: r for r in rows if r.actor in cohort}.values()),
                                        fitted[1], policy="equal_actor", soft_available=False)
                               ["cc" if method == "matched_cc" else "acc"]) for rows in windows]
        elif method == "smoothed_actor_cc":
            a, b = [_support(r["equal_actor_cc"]) for r in casts]
            levels = [a, .25*a+.75*b if a is not None and b is not None else b]
        else:
            levels = [_support(value[method]) for value in casts]
        a, b = levels
        metrics[method] = {"levels": levels, "change": b-a if a is not None and b is not None else None}
    return metrics


def clean_reference(windows):
    people = [{r.actor for r in w} for w in windows]
    common = people[0] & people[1]
    profiles = [human_profiles(w) for w in windows]
    return {
        "statement": [mean(r.gold == 1 for r in w) if w else None for w in windows],
        "fixed_clean_roster": [mean(value for value in p.values()) if p else None for p in profiles],
        "continuing": [mean(p[k] for k in sorted(common)) if common else None for p in profiles],
    }


def human_profiles(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row.actor].append(row.gold == 1)
    return {actor: mean(values) for actor, values in groups.items()}


def unit_panels(rows, time_ranges, minimum_rows=5):
    groups = defaultdict(list)
    for row in rows:
        for k, (start, stop) in enumerate(time_ranges):
            if start <= row.day < stop:
                groups[row.claim, k].append(row)
                break
    topics = sorted({claim for claim, _ in groups})
    return [
        (claim, i, [groups[claim, i], groups[claim, i+1]])
        for claim in topics for i in range(len(time_ranges)-1)
        if all(len(groups[claim, j]) >= minimum_rows and len({r.actor for r in groups[claim, j]}) >= 2
               for j in (i, i+1))
    ]


def _rng(*inputs):
    return Random(int.from_bytes(sha256(repr((SEED, *inputs)).encode()).digest()[:8]))


def controlled(rows, scenario, rng, fit_record, classes):
    unknown_roster = sorted({r.actor for group in rows for r in group})
    target = set(rng.sample(unknown_roster, max(1, len(unknown_roster)//3)))
    result = []
    for t, group in enumerate(rows):
        records = []
        for item in group:
            if scenario == "uniform_removal" and rng.random() < .30:
                continue
            if scenario in ("actor_thinning", "combined") and rng.random() < (.70 if item.actor in target else .10):
                continue
            if scenario == "support_thinning" and rng.random() < (.65 if item.gold == 1 else .15):
                continue
            code = item.gold
            if scenario in ("label_error", "label_drift", "combined") and fit_record.hard is not None:
                weights = list(fit_record.hard[code])
                if scenario == "label_drift" and t == 1:
                    weights = [.70*w for w in weights]
                    weights[1 if code != 1 else 0] += .30
                code = rng.choices(range(classes), weights=weights)[0]
            row = item.prediction(one_hot(code, classes))
            if scenario in ("contribution_reweighting", "combined") and item.actor in target and t == 1:
                row = replace(row, weight=4.)
            records.extend([row]*4 if scenario in ("duplicate_replay", "combined")
                           and item.actor in target and t == 1 else [row])
        result.append(records)
    return result


def _known_population(counts, observed, source, *, actor):
    """The counts are provided only in the explicitly known-population analysis."""
    coded = [source[row.key][1] if source else row.hard == 1 for row in observed]
    if actor:
        return [(1/(len(counts)*counts[row.actor]), value) for row, value in zip(observed, coded)]
    return [(1/sum(counts.values()), value) for value in coded]


def bounds_for_pair(clean, observed, development_error):
    result, misses = defaultdict(list), []
    for sample, rows_ in zip(clean, observed):
        rows = list({r.key: r for r in rows_}.values())
        counts = Counter(r.actor for r in sample)
        gold = {r.id: (r.actor, r.gold == 1) for r in sample}
        n = len(rows)
        cap = error_budget(n, development_error) if development_error is not None else n
        misses.append(sum((r.hard == 1) != gold[r.key][1] for r in rows) > cap)
        for policy in ("statement", "fixed_clean_roster"):
            known = _known_population(counts, rows, None, actor=policy=="fixed_clean_roster")
            oracle = _known_population(counts, rows, gold, actor=policy=="fixed_clean_roster")
            result[f"{policy}_known_gold"].append(finite_bounds(oracle))
            result[f"{policy}_known_classification_budget"].append(finite_bounds(known, error_budget=cap))
        actor_groups = defaultdict(list)
        verified_groups = defaultdict(list)
        for row in rows:
            actor_groups[row.actor].append(row.hard == 1)
            verified_groups[row.actor].append(gold[row.key][1])
        p = mean(mean(values) for values in actor_groups.values()) if actor_groups else None
        for m in (0., .25, .50):
            result[f"conditional_actor_missing_mass_{m:g}"].append(
                conditional_bounds(p, m) if p is not None else (0., 1.))
            result[f"known_roster_conditional_within_actor_mass_{m:g}"].append(
                roster_bounds(counts, {k: mean(v) for k, v in verified_groups.items()}, m))
    return {name: {"levels": levels, "change": change_bounds(*levels), "error_budget_exceeded": any(misses)}
            for name, levels in result.items()}


def signed_metrics(clean, test):
    expected = {(j, r.actor, r.gold) for j, group in enumerate(clean) for r in group if r.gold != 2}
    measured = {(j, r.actor, r.hard) for j, group in enumerate(test) for r in group if r.hard != 2}
    return {"common": len(expected & measured), "measured": len(measured), "expected": len(expected)}


def _obs_decomposition(before, after):
    def count_actor(rows):
        weights, positives = Counter(), Counter()
        for r in {r.key: r for r in rows}.values():
            weights[r.actor] += r.weight
            positives[r.actor] += r.weight * (r.hard == 1)
        return {k: positives[k]/weights[k] for k in weights}, weights
    x, a = count_actor(before)
    y, b = count_actor(after)
    return decompose_contrast(x, y, a, b)


def make_trial(claim, window, scenario, clean, scored, fit_record, *, soft=False):
    reference = clean_reference(clean)
    seen = [{r.key for r in w} for w in scored]
    reference["equal_observed_actor"] = clean_reference(
        [[r for r in w if r.id in keys] for w, keys in zip(clean, seen)])["fixed_clean_roster"]
    return {
        "claim": claim, "window": window, "scenario": scenario,
        "reference": reference, "metrics": estimate_pair(scored, fit_record, soft),
        "bounds": bounds_for_pair(clean, scored, fit_record[0].support_error),
        "signed_edges": signed_metrics(clean, scored),
        "counts": {"clean": list(map(len, clean)), "raw": list(map(len, scored)),
                   "covered": [len({r.key for r in rows}) for rows in scored]},
        "decomposition": _obs_decomposition(*scored),
    }


def _change(levels):
    a, b = levels
    return b-a if a is not None and b is not None else None


def _classification(references, predictions):
    outcomes = Counter((abs(ref) >= MARGIN, pred) for ref, pred in zip(references, predictions))
    fp, tp, fn = outcomes[False, True], outcomes[True, True], outcomes[True, False]
    positives = sum(abs(r) >= MARGIN for r in references)
    accepted = sum(outcomes[y, pred] for y in (False, True) for pred in (False, True))
    return {"total": len(references), "accepted": accepted, "coverage": accepted/len(references) if references else None,
            "reference_positive": positives, "reference_negative": len(references)-positives,
            "fp": fp, "tp": tp, "fn_among_accepted": fn, "missed_including_abstention": positives-tp,
            "error_among_accepted": (fp+fn)/accepted if accepted else None}


def _bootstrap_effect(groups):
    rows = [(sum(v), len(v)) for _, v in sorted(groups.items()) if v]
    size = sum(n for _, n in rows)
    if not size:
        return {"paired_n": 0, "claim_blocks": 0, "difference": None, "interval95_descriptive": None}
    values = []
    if len(rows) > 1:
        rng = _rng("claim-block")
        for _ in range(600):
            sample = rng.choices(rows, k=len(rows))
            values.append(sum(a for a, _ in sample)/sum(n for _, n in sample))
    return {"paired_n": size, "claim_blocks": len(rows), "difference": sum(s for s, _ in rows)/size,
            "interval95_descriptive": [percentile(values, .025), percentile(values, .975)] if values else None}


def summary(trials):
    scores = {}
    for target in ("statement", "equal_observed_actor", "fixed_clean_roster", "continuing"):
        levels = [t["reference"][target] for t in trials]
        deltas = [_change(values) for values in levels]
        scores[target] = {}
        for method in METHODS:
            estimates = [t["metrics"][method] for t in trials]
            pairs = [(a, b) for a, b in zip(deltas, estimates) if a is not None]
            changes = [abs(x-y["change"]) for x, y in pairs if y["change"] is not None]
            errors = [abs(x-y) for expected, actual in zip(levels, estimates)
                      for x, y in zip(expected, actual["levels"]) if x is not None and y is not None]
            result = {"level_mae": mean(errors) if errors else None, "level_n": len(errors),
                      "change_mae": mean(changes) if changes else None, "change_n": len(changes),
                      "boundary_level_estimates": sum(y in (0., 1.) for e in estimates for y in e["levels"])}
            refs = [x for x, _ in pairs]
            result["decisions"] = {
                str(m): _classification(refs, [abs(y["change"]) >= m if y["change"] is not None else None
                                               for _, y in pairs]) for m in (.10, .15, .20)}
            ranking = sorted(((-abs(abs(y["change"])-MARGIN), i) for i, (_, y) in enumerate(pairs)
                              if y["change"] is not None))
            result["risk_coverage"] = []
            for coverage in (0., .25, .5, .75, 1.):
                selected = {i for _, i in ranking[:round(len(refs)*coverage)]}
                result["risk_coverage"].append({"requested_fraction": coverage, **_classification(
                    refs, [abs(y["change"]) >= MARGIN if i in selected else None for i, (_, y) in enumerate(pairs)])})
            scores[target][method] = result
    edges = {key: sum(t["signed_edges"][key] for t in trials) for key in ("common", "measured", "expected")}
    edges.update(precision=edges["common"]/edges["measured"] if edges["measured"] else None,
                 recall=edges["common"]/edges["expected"] if edges["expected"] else None)
    intervals = {}
    for name in next((row["bounds"] for row in trials), {}):
        target = "statement" if name.startswith("statement") else "fixed_clean_roster"
        expected = [_change(t["reference"][target]) for t in trials]
        regions = [t["bounds"][name]["change"] for t in trials]
        intervals[name] = {"n": len(regions), "contains_reference": sum(lo-1e-12 <= ref <= hi+1e-12
                            for ref, (lo, hi) in zip(expected, regions)),
                           "mean_width": mean(hi-lo for lo, hi in regions),
                           "support_budget_exceedances": sum(t["bounds"][name]["error_budget_exceeded"] for t in trials),
                           "transition": _classification(expected, [classify_change(i, MARGIN) for i in regions]),
                           "level_coverage": {
                               "covered": sum(lo-1e-12 <= value <= hi+1e-12 for t in trials
                                              for value, (lo, hi) in zip(t["reference"][target],
                                                                         t["bounds"][name]["levels"])),
                               "n": 2*len(trials),
                               "mean_width": mean(hi-lo for t in trials for lo, hi in t["bounds"][name]["levels"]),
                           }}
    paired = {}
    for target, better, baseline in (
            ("fixed_clean_roster", "joint_acc", "equal_actor_cc"),
            ("fixed_clean_roster", "joint_acc", "statement_acc"),
            ("fixed_clean_roster", "joint_acc", "statement_cc"),
            ("continuing", "joint_matched_acc", "matched_cc")):
        blocks = defaultdict(list)
        for t in trials:
            truth = _change(t["reference"][target])
            a, b = (t["metrics"][key]["change"] for key in (better, baseline))
            if None not in (truth, a, b):
                blocks[t["claim"]].append(abs(a-truth)-abs(b-truth))
        paired[f"{target}:{better}-{baseline}"] = _bootstrap_effect(blocks)
    return {"n": len(trials), "claim_blocks": len({x["claim"] for x in trials}),
            "claim_window_comparisons": len({(x["claim"], x["window"]) for x in trials}),
            "errors": scores, "bounds": intervals, "signed_edges": edges, "paired_change_mae": paired}


FACTORS = ("canonical_duplicates", "equal_actor", "continuing_cohort", "classifier_correction",
           "known_count_midpoint", "temporal_smoothing")


def factorial(clean, observed, fitted):
    """One declared known-count sensitivity replay; the midpoint is a scenario, not an observed value."""
    evaluations = {}
    for n in range(len(FACTORS)+1):
        for combination in combinations(FACTORS, n):
            enabled = frozenset(combination)
            canonical = "canonical_duplicates" in enabled
            rows = [list({r.key: r for r in w}.values()) if canonical else w for w in observed]
            common = {r.actor for r in rows[0]} & {r.actor for r in rows[1]}
            clean_windows = clean
            if "continuing_cohort" in enabled:
                rows = [[r for r in w if r.actor in common] for w in rows]
                clean_windows = [[r for r in w if r.actor in common] for w in clean]
            if not all(rows):
                return None
            actor = "equal_actor" in enabled
            policy = "equal_actor" if actor else "statement"
            correction = "acc" if "classifier_correction" in enabled else "cc"
            estimates = [_support(quantify(w, fitted[int(actor)], policy=policy, soft_available=False)[correction])
                         for w in rows]
            if None in estimates:
                return None
            if "known_count_midpoint" in enabled:
                for i, (c, w) in enumerate(zip(clean_windows, rows)):
                    counts = Counter(r.actor for r in c)
                    canonical_w = list({r.key: r for r in w}.values())
                    observed_mass = sum(weight for weight, _ in _known_population(counts, canonical_w, None,
                                                                                  actor=actor))
                    estimates[i] = estimated_missing_midpoint(estimates[i], observed_mass)
            if "temporal_smoothing" in enabled:
                estimates[1] = .25*estimates[0]+.75*estimates[1]
            evaluations[enabled] = estimates[1]-estimates[0]
    attributed = shapley_effects(FACTORS, evaluations)
    return {**attributed, "baseline": evaluations[frozenset()], "full": evaluations[frozenset(FACTORS)],
            "subset_count": len(evaluations)}


def estimated_missing_midpoint(predicted_share, observed_mass):
    return observed_mass*predicted_share + (1-observed_mass)*.5


def _calendar(start, stop):
    return [(date(year, 1, 1), date(year+1, 1, 1)) for year in range(start, stop)]


def _actual(panels, fitted, *, soft, conditional):
    trials = []
    for claim, index, full in panels:
        available = [[row for row in w if row.scores is not None] for w in full]
        clean = available if conditional else full
        if conditional and not all(len(w) >= 5 and len({r.actor for r in w}) >= 2 for w in clean):
            continue
        scored = [[row.prediction(row.scores) for row in w] for w in available]
        trials.append(make_trial(claim, index, "actual_prediction", clean, scored, fitted, soft=soft))
    return {"summary": summary(trials), "trials": trials}


def _stress(dataset, panels, fitted, classes):
    all_trials, ablations = [], []
    for claim, index, clean in panels:
        for scenario in SCENARIOS:
            for iteration in range(TRIALS):
                observed = controlled(clean, scenario, _rng(dataset, claim, index, scenario, iteration),
                                      fitted[0], classes)
                all_trials.append(make_trial(claim, index, scenario, clean, observed, fitted))
                if iteration == 0 and scenario == "combined":
                    result = factorial(clean, observed, fitted)
                    ablations.append({"claim": claim, "window": index, "result": result})
    return {
        "scenarios": {s: summary([t for t in all_trials if t["scenario"] == s]) for s in SCENARIOS},
        "overall": summary(all_trials), "trials": all_trials, "ablation": ablations,
        "max_midpoint_identity_residual": max(
            (abs(t["decomposition"]["reconstruction_residual"]) for t in all_trials if t["decomposition"]),
            default=None),
    }


def _trailing_start(scored, endpoint, policy, reference_lower):
    if policy == "fixed_calendar":
        return reference_lower
    floor = endpoint-timedelta(days=730)
    if policy == "rolling_730":
        return floor
    previous = [row for row in scored if row.day < endpoint
                and (policy == "evidence_count_15" or row.day >= floor)]
    if policy == "evidence_count_15":
        return previous[max(0, len(previous)-15)].day if previous else endpoint
    actors = set()
    for i, row in enumerate(reversed(previous), start=1):
        actors.add(row.actor)
        if i >= 12 and len(actors) >= 4:
            return row.day
    return floor


def temporal(rows, time_ranges, fitted):
    policies = ("fixed_calendar", "rolling_730", "evidence_count_15", "adaptive_730")
    panels = []
    groups = defaultdict(list)
    for item in rows:
        groups[item.claim].append(item)
    for claim, history in sorted(groups.items()):
        history.sort(key=lambda row: (row.day, row.id))
        scored = [r for r in history if r.scores is not None]
        for annual_start, endpoint in time_ranges:
            annual = [r for r in history if annual_start <= r.day < endpoint]
            if len(annual) < 5 or len({r.actor for r in annual}) < 2:
                continue
            calendar = mean(human_profiles(annual).values())
            for policy in policies:
                start = _trailing_start(scored, endpoint, policy, annual_start)
                w = [r for r in history if start <= r.day < endpoint]
                x = [r.prediction(r.scores) for r in scored if start <= r.day < endpoint]
                reference = mean(human_profiles(w).values()) if w else None
                model = score_window(x, fitted, False)
                panels.append({"claim": claim, "endpoint": endpoint.isoformat(), "start": start.isoformat(),
                               "policy": policy, "duration_days": (endpoint-start).days,
                               "scored_n": len(x), "scored_actors": len({r.actor for r in x}),
                               "own_reference": reference, "calendar_reference": calendar,
                               "cc": _support(model["equal_actor_cc"]), "joint": _support(model["joint_acc"])})
    summaries = {}
    for policy in policies:
        points = [p for p in panels if p["policy"] == policy]
        result = {"points": len(points), "mean_days": mean(p["duration_days"] for p in points),
                  "mean_codes": mean(p["scored_n"] for p in points), "evidence_sufficient_points": sum(
                      p["scored_n"] >= 12 and p["scored_actors"] >= 4 for p in points)}
        for method in ("cc", "joint"):
            result[method] = {}
            for target in ("own_reference", "calendar_reference"):
                errors = [abs(p[method]-p[target]) for p in points if None not in (p[method], p[target])]
                result[method][target] = {"mae": mean(errors) if errors else None, "n": len(errors)}
        pairs = [(a, b) for a, b in zip(points, points[1:]) if a["claim"] == b["claim"] and
                 date.fromisoformat(b["endpoint"]).year - date.fromisoformat(a["endpoint"]).year == 1]
        changes = [(b["calendar_reference"]-a["calendar_reference"], b["own_reference"]-a["own_reference"])
                   for a, b in pairs if None not in (a["own_reference"], b["own_reference"])]
        result["calendar_comparisons"] = len(changes)
        result["material_calendar_changes"] = sum(abs(a) >= MARGIN for a, _ in changes)
        result["attenuated_below_margin"] = sum(abs(a) >= MARGIN and abs(b) < MARGIN for a, b in changes)
        summaries[policy] = result
    return {"summary": summaries, "points": panels}


def _diag(fitted):
    return {
        name: {**asdict(model), "hard_conditioning": conditioning(model.hard),
               "soft_conditioning": conditioning(model.soft)}
        for name, model in (("statement", fitted[0]), ("actor_weighted", fitted[1]), *sorted(fitted[2].items()))
    }


def error_diagnostics(units, classes):
    scored = [r for r in units if r.scores is not None]
    exposure = Counter(r.actor for r in units)
    groups = defaultdict(list)
    for u in scored:
        rows = [groups["all"], groups[f"year:{u.day.year}"],
                groups["actor_at_most_five_codes" if exposure[u.actor] <= 5 else "actor_over_five_codes"]]
        if u.publisher is not None:
            rows.append(groups[f"publisher:{u.publisher}"])
        for group in rows:
            group.append(u)
    result = {}
    for name, group in sorted(groups.items()):
        labels = [u.gold for u in group]
        predicted = [u.prediction(u.scores).hard for u in group]
        pairs = Counter(zip(labels, predicted))
        result[name] = {"n": len(group), "hard_confusion": [
            [pairs[i, j] for j in range(classes)] for i in range(classes)]}
    clusters = defaultdict(list)
    for u in scored:
        clusters[u.publisher, u.document or u.id].append((u.gold == 1) != (u.prediction(u.scores).hard == 1))
    values = [(sum(v), len(v)) for v in clusters.values()]
    spread = None
    if len(values) > 1:
        rng = _rng("calibration-document-spread")
        reps = []
        for _ in range(500):
            sample = rng.choices(values, k=len(values))
            reps.append(sum(hits for hits, _ in sample)/sum(n for _, n in sample))
        spread = [percentile(reps, .025), percentile(reps, .975)]
    return {"groups": result, "document_clusters": len(values),
            "support_indicator_error_spread_95_descriptive": spread}


def nuclear_overlap(rows, windows):
    collocated = []
    for start, stop in windows:
        group = [r for r in rows if start <= r.day < stop]
        organizations = {(r.actor, r.claim) for r in group if r.actor_kind == "organization"}
        collocated.extend(r for r in group if r.actor_kind == "person" and
                          (r.affiliation, r.claim) in organizations)
    return {"formal_actor_rows": len(rows), "person_rows": sum(r.actor_kind == "person" for r in rows),
            "organization_actor_rows": sum(r.actor_kind == "organization" for r in rows),
            "persons": len({r.actor for r in rows if r.actor_kind == "person"}),
            "organizations": len({r.actor for r in rows if r.actor_kind == "organization"}),
            "person_records_with_affiliated_org_same_claim_window": len(collocated),
            "people_with_such_overlap": len({r.actor for r in collocated}),
            "note": "Exact attributed organization name, not a duplicate or membership-interval assertion."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--protocol", type=Path, default=Path("docs/FINAL_RESEARCH_PROTOCOL.md"))
    opts = parser.parse_args()
    protocol = sha256(opts.protocol.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if protocol != PROTOCOL_SHA256:
        raise ValueError("frozen quantification protocol has changed")
    base = {"protocol_sha256": protocol, "seed": SEED, "reference_margin": MARGIN,
            "trials_per_scenario_panel": TRIALS, "native_binary_support_index": 1}
    angst = load_angst(opts.inputs / "angst" / "paired_corpus.json")
    cal = [r for r in angst if r.day.year < 2020]
    evaluate = [r for r in angst if 2020 <= r.day.year < 2024]
    windows = _calendar(2020, 2024)
    panels = unit_panels(evaluate, windows)
    fit_angst = fit(cal, 3)
    results = {**base, "dataset": "angst-zurich-transport", "scope": "chronological_holdout_with_archive_audited",
               "native_labels": ["opposition", "support", "irrelevant"], "calibration": _diag(fit_angst),
               "evaluation_human_keys": len(evaluate), "evaluation_paired_keys": sum(r.scores is not None for r in evaluate),
               "error_diagnostics": {"development": error_diagnostics(cal, 3),
                                     "evaluation": error_diagnostics(evaluate, 3)},
               "actual_paired": _actual(panels, fit_angst, soft=False, conditional=True),
               "actual_full": _actual(panels, fit_angst, soft=False, conditional=False),
               "controlled": _stress("angst", panels, fit_angst, 3),
               "temporal": temporal(angst, windows, fit_angst)}
    write_json(opts.output / "angst_quantification.json", results)
    print("Angst", len(panels), results["actual_paired"]["summary"]["n"], results["controlled"]["overall"]["n"], flush=True)
    eder, _ = load_reference(opts.reference / "eder-iraq-commons" / "corpus.json")
    predictions = json.loads((opts.inputs / "eder_predictions.json").read_bytes())
    edo = [(date(2003, 1, 1), date(2003, 3, 1)), (date(2003, 3, 1), date(2003, 4, 1))]
    eval_days = [(date(2003, 3, 17), date(2003, 3, 18)), (date(2003, 3, 18), date(2003, 3, 19))]
    fits = {}
    for model, parts in predictions["predictions"].items():
        scores = {k: tuple(v) for records in parts.values() for k, v in records.items()}
        data = [replace(r, scores=scores.get(r.id)) for r in eder]
        cal = [r for r in data if r.id in parts["calibration"]]
        fits[model] = fit(cal, 2)
        actual = unit_panels(data, eval_days)
        output = {**base, "dataset": "eder-iraq-commons", "scope": "exploratory_reuse",
                  "native_labels": predictions["labels"], "classifier": model, "calibration": _diag(fits[model]),
                  "diagnostics": predictions["test_diagnostics"][model],
                  "error_diagnostics": {"development": error_diagnostics(cal, 2),
                                        "evaluation": error_diagnostics([r for r in data if r.id in parts["test"]], 2)},
                  "actual_paired": _actual(actual, fits[model], soft=True, conditional=True)}
        if model == "tfidf":
            output["controlled"] = _stress("eder", unit_panels(eder, edo), fits[model], 2)
        write_json(opts.output / f"eder_{model}_quantification.json", output)
        print("Eder", model, output["actual_paired"]["summary"]["n"], flush=True)
    nuclear, nuclear_windows = load_reference(opts.reference / "german-nuclear-phaseout" / "corpus.json")
    for variant, payload in (("all", nuclear), ("people", [r for r in nuclear if r.actor_kind == "person"])):
        panels = unit_panels(payload, nuclear_windows)
        result = {**base, "dataset": "german-nuclear-phaseout", "scope": "exploratory_reuse",
                  "variant": variant, "native_labels": ["opposition", "support"],
                  "calibration_origin": "Eder TF-IDF dev error distribution, imposed as controlled stress",
                  "actor_overlap_audit": nuclear_overlap(nuclear, nuclear_windows),
                  "controlled": _stress(f"nuclear_{variant}", panels, fits["tfidf"], 2)}
        write_json(opts.output / f"nuclear_{variant}_quantification.json", result)
        print("Nuclear", variant, len(panels), result["controlled"]["overall"]["n"], flush=True)


if __name__ == "__main__":
    main()
