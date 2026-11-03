"""Audit the frozen synthetic comparison and verify Phase A artifact replay."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from stancegraph.cli import write_json
from stancegraph.laboratory import LabParameters
from stancegraph.selective import (
    REFERENCE_MARGIN, Trial, confidence_order, decisions, outcomes, ranked_decisions,
)


def check_payloads(original, replay):
    paths = {path.relative_to(original) for path in original.rglob("*.json")}
    return {"prior_count": len(paths), "exact_count": sum(
        (replay / rel).is_file() and (original / rel).read_bytes() == (replay / rel).read_bytes()
        for rel in paths), "replayed_count": len(list(replay.rglob("*.json")))}


def audit(original, replay):
    data = json.loads(original.read_bytes())
    trials = [Trial(**row) for row in data["evaluation_trials"]]
    margin = REFERENCE_MARGIN
    strict = decisions(trials, "uncertainty_gate", margin)
    equal = decisions(trials, "equal_actor", margin)
    strict_ids = {i for i, value in enumerate(strict) if value is not None}
    at_n = ranked_decisions(equal, confidence_order(trials, "equal_actor", margin), len(strict_ids))
    equal_ids = {i for i, value in enumerate(at_n) if value is not None}
    groups = defaultdict(list)
    for i, trial in enumerate(trials):
        for field in ("overlap", "volume", "source_bias", "rating_noise", "shift_profile"):
            groups[field, getattr(trial, field)].append(i)
    return {
        "synthetic_replay_byte_equal": original.read_bytes() == replay.read_bytes(),
        "same_scale_different_estimands": {
            "range": [-1, 1], "margin_probability_points": .15,
            "reference": "latent equal average on all 12 continuing actors, before outlet and rating effects",
            "strict_measurement": "observed support change among eligible continuing actors using sampled statements",
            "equal_actor_measurement": "equal observed actors within each window with changing rosters",
        },
        "strict_and_equal_rank_accepted_intersection": len(strict_ids & equal_ids),
        "strict": outcomes(trials, strict),
        "equal_ranked_to_strict_n": outcomes(trials, at_n),
        "equal_on_same_cases_as_strict": outcomes(
            trials, [value if i in strict_ids else None for i, value in enumerate(equal)]),
        "mean_absolute_error_against_latent": {
            name: {"n": len(errors), "mae": mean(errors)}
            for name in ("statement_estimate", "equal_actor_estimate", "matched_estimate", "evidence_estimate")
            if (errors := [abs(getattr(row, name) - row.reference_change) for row in trials
                           if getattr(row, name) is not None])
        },
        "subgroup_local_matched_coverage": data["subgroups"],
        "subgroup_global_selection": [
            {"factor": name, "level": value,
             "strict": outcomes([trials[i] for i in indices], [strict[i] for i in indices]),
             "equal_actor_same_global_budget": outcomes([trials[i] for i in indices], [at_n[i] for i in indices])}
            for (name, value), indices in sorted(groups.items())],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("replayed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = audit(args.prior / "selective.json", args.replayed / "selective-replay.json")
    report["payloads"] = check_payloads(args.prior / "payloads", args.replayed / "phase-a-payload-replay")
    legacy = json.loads((args.prior / "payloads" / "benchmark_m2.json").read_bytes())
    m2 = json.loads((args.prior.parent / "m2" / "stance_benchmarks.json").read_bytes())
    saved_request = LabParameters.model_validate_json(
        (args.prior / "payloads" / "laboratory_request.json").read_bytes())
    report["supplemental_payloads"] = {
        "benchmark_m2_body_matches_frozen_benchmark": legacy["payload"] == m2,
        "laboratory_request_matches_default_demo": saved_request == LabParameters(
            known_change_actors=4, copies_per_selected_statement=2),
    }
    write_json(args.output, report)
