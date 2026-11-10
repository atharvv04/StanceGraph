"""Report original AI-adjudicated ordinal case studies with conditional sensitivity."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from stancegraph.cli import write_json
from stancegraph.corpus import Corpus
from stancegraph.measurement import aggregate, measurements
from stancegraph.quantification import change_bounds, conditional_bounds
from stancegraph.research import comparisons


def report(corpus, disputed):
    rows, audit = measurements(corpus, origin="ai", disputed_groups=disputed)
    selected = defaultdict(list)
    for row in rows:
        selected[row.organization_id, row.issue_id, row.day.isoformat()[:7]].append(row)
    windows = []
    assumptions = (0., .25, .50)
    for (organization, claim, window), items in sorted(selected.items()):
        estimates = {}
        for method in ("statement", "equal_actor", "role_aware", "official_only"):
            result = aggregate(items, method)
            distribution = result["distribution"]
            estimates[method] = {
                "distribution": distribution,
                "p_rating_ge_1": min(1., distribution[1] + distribution[2]) if distribution is not None else None,
            }
        share = estimates["equal_actor"]["p_rating_ge_1"]
        windows.append({"organization": organization, "claim": claim, "month": window,
                        "observations": len(items), "actors": len({r.actor_id for r in items}),
                        "estimates": estimates,
                        "conditional_missing_actor_mass": {f"{m:g}": conditional_bounds(share, m) for m in assumptions}})
    statuses = Counter()
    pairs = []
    look_up = {(w["organization"], w["claim"], w["month"]): w for w in windows}
    for pair in comparisons(rows, corpus):
        first, second = pair["months"]
        organization, claim = pair["organization_id"], pair["issue_id"]
        a, b = [look_up.get((organization, claim, month)) for month in (first, second)]
        status = pair["assessment"]["status"]
        statuses[status] += 1
        decomposition = pair["decomposition"]["equal_actor"]["metrics"]["p_ge_1"]
        pairs.append({"organization": organization, "claim": claim, "months": [first, second],
                      "observations": pair["counts"], "strict_status": status,
                      "comparable_actors": pair["assessment"]["matched_actors"],
                      "equal_actor_decomposition": decomposition,
                      "conditional_change_bounds": {
                          m: change_bounds(a["conditional_missing_actor_mass"][m],
                                           b["conditional_missing_actor_mass"][m])
                          for m in a["conditional_missing_actor_mass"]} if a and b else None})
    return {
        "data_kind": "ai_adjudicated_observed_discourse_sensitivity", "rating_scale": [-2, -1, 0, 1, 2],
        "support_contrast": "ordinal rating at least +1; descriptive, evidence-conditioned",
        "error_correction_available": False,
        "calibration_status": "no compatible independent calibration of native ordinal judgments",
        "missingness_status": "unknown reference roster and coverage; sensitivity scenarios only",
        "audit": audit, "windows": windows, "adjacent_comparisons": pairs, "strict_status_counts": dict(statuses),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--disputed-group", action="append", default=[])
    args = parser.parse_args()
    original = Corpus.model_validate_json(args.corpus.read_bytes())
    write_json(args.out, report(original, args.disputed_group))
