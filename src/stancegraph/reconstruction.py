"""Controlled reconstruction of recorded human-coded discourse under missingness."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
from math import sqrt
from random import Random
from statistics import correlation, mean

from .change import TransitionSettings, decompose_contrast, percentile, sensitivity_interval
from .reference import ReferenceCorpus, eligibility, signed_edges
from .selective import interval_decision


MARGIN = .15
SCENARIOS = ("clean", "uniform_removal", "actor_thinning", "late_thinning", "roster_loss",
             "contribution_weights", "duplicate_replay", "classifier_noise", "sparse_windows")
LEVEL_METHODS = ("raw_statement", "canonical_statement", "equal_actor", "matched_actor",
                 "smoothed_actor", "partial_pooling")
TRANSITION_METHODS = (*LEVEL_METHODS, "fixed_baseline", "minimum_evidence", "strict_gate", "abstain_all")
DEVELOPMENT_SEED, EVALUATION_SEED, BOOTSTRAP_SEED = 73103, 91109, 24731


def canonical(rows):
    """Collapse replay of a single published coding ID within a window."""
    return list({row.id: row for row in rows}.values())


def support_profiles(rows, positive, weights=None):
    counts, support = Counter(), Counter()
    for row in rows:
        weight = weights.get(row.id, 1) if weights else 1
        counts[row.actor_id] += weight
        support[row.actor_id] += weight * (row.native_label in positive)
    return {actor: support[actor] / counts[actor] for actor in sorted(counts)}, counts


def level(profiles, cohort=None):
    values = [profiles[k] for k in (profiles if cohort is None else sorted(cohort)) if k in profiles]
    return mean(values) if values else None


def reference_pair(rows, positive):
    a, b = (support_profiles(window, positive)[0] for window in rows)
    both = a.keys() & b.keys()
    return {"full_roster": (level(a), level(b)), "continuing": (level(a, both), level(b, both))}


def perturb(scenario, pair, rng, labels, confusion):
    """Duplicate replay preserves IDs; contribution changes use analytical weights."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown perturbation {scenario}")
    if scenario == "classifier_noise" and labels is None:
        raise ValueError("classifier error profile needs native directional labels")
    windows, weights = [], []
    actor_ids = sorted({row.actor_id for window in pair for row in window})
    targeted = set(rng.sample(actor_ids, max(1, len(actor_ids) // 3)))
    for index, original in enumerate(pair):
        rows = list(original)
        contributions = {}
        if scenario == "uniform_removal":
            rows = [row for row in rows if rng.random() >= .30]
        elif scenario == "actor_thinning":
            rows = [row for row in rows if rng.random() >= (.70 if row.actor_id in targeted else .10)]
        elif scenario == "late_thinning" and index == 1:
            rows = [row for row in rows if rng.random() >= .60]
        elif scenario == "roster_loss" and index == 1:
            rows = [row for row in rows if row.actor_id not in targeted]
        elif scenario == "contribution_weights" and index == 1:
            contributions = {row.id: 4 for row in rows if row.actor_id in targeted}
        elif scenario == "duplicate_replay" and index == 1:
            rows.extend(row for row in list(rows) if row.actor_id in targeted for _ in range(3))
        elif scenario == "classifier_noise":
            rows = [
                row.model_copy(update={"native_label": guess})
                for row in rows
                if (guess := rng.choices(labels, weights=confusion[row.native_label])[0]) is not None
            ]
        elif scenario == "sparse_windows":
            keep_days = sorted({row.day for row in rows})
            day = rng.choice(keep_days)
            rows = [row for row in rows if row.day == day and rng.random() < .60]
        windows.append(rows)
        weights.append(contributions)
    return windows, weights


def strict_assessment(windows, positive, settings, weights):
    by_window = []
    for rows in windows:
        groups = defaultdict(list)
        for row in rows:
            groups[row.actor_id].append(row)
        by_window.append(groups)
    a, b = by_window
    matched = sorted(a.keys() & b.keys())
    eligible = [
        actor for actor in matched if all(
            len(items) >= settings.min_evidence_per_actor_window
            and len({r.document_id for r in items if r.document_id}) >= settings.min_source_documents_per_actor_window
            for items in (a[actor], b[actor]))
    ]
    publisher_sets = [{r.publisher for k in eligible for r in group[k] if r.publisher} for group in by_window]
    if len(eligible) < settings.min_matched or min(map(len, publisher_sets)) < settings.min_publishers_per_window:
        return None, "matched_actor_evidence_or_publisher_gate"
    x, y = (support_profiles(rows, positive, w)[0] for rows, w in zip(windows, weights))
    shifts = {k: y[k] - x[k] for k in eligible}
    removals = []
    for publisher in sorted(publisher_sets[0] | publisher_sets[1]):
        x, y = (support_profiles([r for r in rows if r.publisher != publisher], positive, w)[0]
                for rows, w in zip(windows, weights))
        overlap = sorted(set(eligible) & x.keys() & y.keys())
        removals.append((len(overlap), mean(y[k]-x[k] for k in overlap) if overlap else None))
    _, _, interval = sensitivity_interval(shifts, removals, settings)
    return interval, None if interval else "publisher_sensitivity_underdetermined"


def estimates(pair, weights, positive, pool_strength, settings=None):
    canonical_pair = [canonical(rows) for rows in pair]
    (a, counts_a), (b, counts_b) = [support_profiles(rows, positive, w)
                                  for rows, w in zip(canonical_pair, weights)]
    matched = a.keys() & b.keys()
    baseline = decompose_contrast(a, b, counts_a, counts_b)
    levels = {
        "raw_statement": tuple(_statement_share(rows, positive, w) for rows, w in zip(pair, weights)),
        "canonical_statement": tuple(_statement_share(rows, positive, w)
                                     for rows, w in zip(canonical_pair, weights)),
        "equal_actor": (level(a), level(b)),
        "matched_actor": (level(a, matched), level(b, matched)),
    }
    before, after = levels["equal_actor"]
    levels["smoothed_actor"] = (before, .25 * before + .75 * after
                                if before is not None and after is not None else after)
    levels["partial_pooling"] = tuple(
        mean((n[k] * p[k] + pool_strength * target) / (n[k] + pool_strength) for k in p) if p else None
        for p, n, target in zip((a, b), (counts_a, counts_b), levels["canonical_statement"])
    )
    changes = {name: y - x if x is not None and y is not None else None
               for name, (x, y) in levels.items()}
    changes["fixed_baseline"] = baseline["fixed_baseline_change"] if baseline else None
    changes["minimum_evidence"] = changes["matched_actor"] if len(matched) >= 4 else None
    interval, reason = strict_assessment(canonical_pair, positive, settings, weights) if settings else (None, None)
    return {"levels": levels, "changes": changes, "composition": baseline, "interval": interval,
            "gate_reason": reason, "overlap": len(matched), "canonical_sizes": list(map(len, canonical_pair)),
            "matched_evidence": sum(r.actor_id in matched for rows in canonical_pair for r in rows)}


def _statement_share(rows, positive, weights):
    total = sum(weights.get(row.id, 1) for row in rows)
    return sum(weights.get(row.id, 1) for row in rows if row.native_label in positive) / total if total else None


def edge_recovery(clean, observed):
    expected = {(index, *key) for index, rows in enumerate(clean) for key in signed_edges(rows)}
    recovered = {(index, *key) for index, rows in enumerate(observed) for key in signed_edges(rows)}
    return len(expected & recovered), len(recovered), len(expected)


def _pooling_strength(panels, positive, labels, noise):
    errors = defaultdict(list)
    for claim, index, a, b in panels:
        reference = reference_pair((a, b), positive)["full_roster"]
        for scenario in SCENARIOS[1:]:
            for repetition in range(20):
                rng = _rng(DEVELOPMENT_SEED, claim, index, scenario, repetition)
                rows, weights = perturb(scenario, (a, b), rng, labels, noise)
                for strength in (0, 2, 5):
                    estimate = estimates(rows, weights, positive, strength)["levels"]["partial_pooling"]
                    errors[strength].extend(abs(x-y) for x, y in zip(estimate, reference) if x is not None)
    scores = {strength: mean(values) for strength, values in errors.items() if values}
    return min(scores, key=scores.get) if scores else 0, scores


def _rng(seed, *parts):
    return Random(int.from_bytes(sha256(repr((seed, *parts)).encode()).digest()[:8]))


def confusion_profile(corpus, semeval_matrix):
    codes = {direction: code for code, direction in corpus.labels.items()}
    labels = (codes["opposition"], codes["support"], None)
    return labels, dict(zip(labels[:2], semeval_matrix[:2]))


def run_reconstruction(corpus: ReferenceCorpus, semeval_matrix, repetitions=50):
    if repetitions < 1:
        raise ValueError("each comparison needs at least one perturbation repeat")
    panels, splits = eligibility(corpus)
    labels, noise = confusion_profile(corpus, semeval_matrix)
    positive = corpus.support_labels
    development = [p for p in panels if splits[p[0]] == "development"]
    evaluation = [p for p in panels if splits[p[0]] == "evaluation"]
    strength, scores = _pooling_strength(development, positive, labels, noise)
    settings = TransitionSettings(margin=MARGIN, bootstrap_trials=200, seed=EVALUATION_SEED)
    trials = []
    for claim, index, a, b in evaluation:
        reference = reference_pair((a, b), positive)
        for scenario in SCENARIOS:
            for repetition in range(1 if scenario == "clean" else repetitions):
                rng = _rng(EVALUATION_SEED, claim, index, scenario, repetition)
                pair, weights = perturb(scenario, (a, b), rng, labels, noise)
                trial = estimates(pair, weights, positive, strength, settings)
                trials.append({"claim": claim, "index": index, "scenario": scenario,
                               "repetition": repetition, "reference": reference,
                               "edges": edge_recovery((a, b), pair), **trial})
    summaries = {}
    for scenario in (*SCENARIOS, "all_perturbed"):
        group = [trial for trial in trials if trial["scenario"] == scenario or
                 (scenario == "all_perturbed" and trial["scenario"] != "clean")]
        if group:
            summaries[scenario] = summarize(group, curves=scenario == "all_perturbed")
    return {
        "data_kind": "controlled_published_human_discourse_reconstruction",
        "dataset_id": corpus.dataset_id, "reference_margin": MARGIN,
        "provenance": corpus.source_hashes, "development_seed": DEVELOPMENT_SEED,
        "evaluation_seed": EVALUATION_SEED, "block_bootstrap_seed": BOOTSTRAP_SEED,
        "repetitions_per_nonclean_scenario": repetitions, "split_by_claim": splits,
        "panels_by_split": {"development": len(development), "evaluation": len(evaluation)},
        "pooling": {"strength": strength, "development_level_mae": scores},
        "external_noise_profile": {"source": "SemEval clean test DeBERTa; AGAINST, FAVOR, NONE",
                                   "confusion_rows": semeval_matrix[:2]},
        "scenarios": summaries, "trials": trials,
    }


def _reference_change(trial, target):
    a, b = trial["reference"][target]
    return b - a


def _decision(estimate, margin):
    return abs(estimate) >= margin if estimate is not None else None


def _metrics(rows, predictions, target):
    truth = [_decision(_reference_change(row, target), MARGIN) for row in rows]
    counts = Counter(zip(truth, predictions))
    tp, fp, tn, fn = [counts[pair] for pair in ((True, True), (False, True), (False, False), (True, False))]
    accepted = tp + fp + tn + fn
    positives = sum(truth)
    negatives = len(rows) - positives
    return {"n": len(rows), "positive": positives, "negative": negatives, "accepted": accepted,
            "coverage": accepted / len(rows), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "missed_including_abstention": positives - tp,
            "abstained_positive": counts[True, None], "abstained_negative": counts[False, None],
            "risk_accepted": (fp+fn)/accepted if accepted else None,
            "false_alert_all_negatives": fp/negatives if negatives else None,
            "recall_all_positives": tp/positives if positives else None,
            "missed_fraction_all_positives": (positives-tp)/positives if positives else None,
            "precision": tp/(tp+fp) if tp+fp else None}


def ranked(rows, method):
    scores = []
    for index, row in enumerate(rows):
        value = row["changes"].get(method)
        if value is not None:
            evidence = (row["matched_evidence"] if method in {"matched_actor", "fixed_baseline", "minimum_evidence"}
                        else sum(row["canonical_sizes"]))
            scores.append((-abs(abs(value) - MARGIN) * sqrt(evidence), index))
    return [index for _, index in sorted(scores)]


def _rank_correlation(rows, method, target):
    if target == "continuing":
        # Each comparison can have a different fixed actor set.
        return {"mean_spearman": None, "claims": 0}
    panel_values = {}
    values = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for offset, estimate in enumerate(row["levels"][method]):
            if estimate is not None:
                key = row["index"] + offset
                values[row["claim"]][key].append(estimate)
                panel_values.setdefault((row["claim"], key), []).append(row["reference"][target][offset])
    scores = []
    for claim, periods in values.items():
        if len(periods) >= 3:
            observed = [mean(periods[key]) for key in sorted(periods)]
            reference = [mean(panel_values[claim, key]) for key in sorted(periods)]
            try:
                scores.append(correlation(_midranks(observed), _midranks(reference)))
            except (ValueError, ArithmeticError):
                continue  # Spearman correlation is undefined for a constant trajectory.
    return {"mean_spearman": mean(scores) if scores else None, "claims": len(scores)}


def _midranks(values):
    ranks = [0.] * len(values)
    start = 0
    for _, group in groupby(sorted(range(len(values)), key=values.__getitem__), key=values.__getitem__):
        indices = list(group)
        for index in indices:
            ranks[index] = start + (len(indices) - 1) / 2
        start += len(indices)
    return ranks


def _errors(rows, method, target):
    differences, level_errors = [], []
    for trial in rows:
        change = trial["changes"].get(method)
        if change is not None:
            differences.append(abs(change - _reference_change(trial, target)))
        if method in trial["levels"]:
            level_errors.extend(abs(x-y) for x, y in zip(trial["levels"][method], trial["reference"][target])
                                if x is not None)
    return {"change_mae": mean(differences) if differences else None, "change_n": len(differences),
            "level_mae_total_variation": mean(level_errors) if level_errors else None,
            "level_n": len(level_errors)}


def paired_effect(rows, candidate, comparison, target):
    blocks = defaultdict(list)
    for row in rows:
        a, b = (row["changes"].get(method) for method in (candidate, comparison))
        if a is not None and b is not None:
            expected = _reference_change(row, target)
            blocks[row["claim"]].append(abs(a-expected) - abs(b-expected))
    totals = [(sum(v), len(v)) for _, v in sorted(blocks.items())]
    n = sum(count for _, count in totals)
    result = {"candidate": candidate, "benchmark": comparison, "paired_trials": n, "claim_blocks": len(totals),
              "mae_difference": sum(total for total, _ in totals) / n if n else None, "claim_block_ci95": None}
    if len(totals) > 1:
        rng = Random(BOOTSTRAP_SEED)
        draws = []
        for _ in range(1000):
            sample = rng.choices(totals, k=len(totals))
            draws.append(sum(total for total, _ in sample)/sum(count for _, count in sample))
        result["claim_block_ci95"] = [percentile(draws, .025), percentile(draws, .975)]
    return result


def summarize(rows, *, curves):
    true_edges, observed_edges, expected_edges = map(sum, zip(*(row["edges"] for row in rows)))
    errors, routing = {}, {}
    for target in ("full_roster", "continuing"):
        errors[target] = {method: _errors(rows, method, target) for method in (*LEVEL_METHODS, "fixed_baseline")}
        for method in LEVEL_METHODS:
            errors[target][method].update(_rank_correlation(rows, method, target))
        methods = {}
        for method in TRANSITION_METHODS:
            predictions = [interval_decision(row["interval"], MARGIN) if method == "strict_gate" else
                           _decision(row["changes"].get(method), MARGIN) for row in rows]
            methods[method] = _metrics(rows, predictions, target)
        routing[target] = {"natural": methods}
        if not curves:
            continue
        strict_n = methods["strict_gate"]["accepted"]
        budgets = sorted({0, strict_n, *(round(len(rows)*share) for share in (.1, .25, .5, .75, 1.))})
        rankings = {}
        for method in ("raw_statement", "equal_actor", "matched_actor", "minimum_evidence", "partial_pooling"):
            order = ranked(rows, method)
            guesses = [_decision(row["changes"].get(method), MARGIN) for row in rows]
            points = []
            for budget in budgets:
                allowed = set(order[:budget])
                scores = _metrics(rows, [g if i in allowed else None for i, g in enumerate(guesses)], target)
                points.append({"requested_n": budget, **scores})
            rankings[method] = points
        routing[target]["ranked"] = rankings
        routing[target]["margin_sensitivity"] = {
            str(m): {
                method: _metrics(
                    rows, [interval_decision(r["interval"], m) if method == "strict_gate" else
                           _decision(r["changes"].get(method), m) for r in rows], target)
                for method in ("equal_actor", "matched_actor", "strict_gate")
            } for m in (.10, .15, .20)
        }
    residuals = [abs(r["composition"]["reconstruction_residual"]) for r in rows if r["composition"]]
    return {
        "trials": len(rows), "errors": errors, "transitions": routing,
        "reconstruction_residual_max": max(residuals, default=None), "decomposition_n": len(residuals),
        "signed_edge_recovery": {"true_positive": true_edges, "observed": observed_edges,
                                 "reference": expected_edges,
                                 "precision": true_edges / observed_edges if observed_edges else None,
                                 "recall": true_edges / expected_edges},
        "gate_failure_reasons": dict(Counter(row["gate_reason"] for row in rows if row["gate_reason"])),
        "paired_effects": [paired_effect(rows, candidate, base, target)
                           for candidate, base, target in (("equal_actor", "raw_statement", "full_roster"),
                           ("partial_pooling", "equal_actor", "full_roster"),
                           ("matched_actor", "equal_actor", "continuing"))],
    }
