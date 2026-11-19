"""Export the public-safe subset needed for the browser design review."""

import argparse
from collections import Counter
import json
from pathlib import Path
from shutil import copyfile

from stancegraph.laboratory import LabParameters
from stancegraph.product import laboratory_response


ROOT = Path(__file__).resolve().parents[2]
PHASE = ROOT / "results/m3-a/payloads"
REFERENCE = ROOT / "results/m3-a/reference-validation/payloads"
FINAL = ROOT / "results/final-research/payloads"
METHODS = ("statement_cc", "equal_actor_cc", "statement_acc", "joint_acc", "smoothed_actor_cc")
GRAPH_NAMES = {
    "eder-iraq-commons": "UK Commons · Iraq debates",
    "german-nuclear-phaseout": "German nuclear phase-out",
}
CLAIMS = {
    "eder-iraq-commons": ["22 - war", "04 - WMD", "24 - inspections", "07 - humanitarian", "29 - United Nations"],
    "german-nuclear-phaseout": ["Ausstieg (schnell)", "Abschalten der Altmeiler", "Ausstieg", "Sicherheit"],
}
INITIAL = {"eder-iraq-commons": "2003-03-01", "german-nuclear-phaseout": "2011-03-17"}
EVIDENCE_FIELDS = ("id", "actor_id", "claim_id", "day", "upstream_day", "date_correction_source",
                   "date_semantics", "native_label", "organization", "locator", "publisher", "source_url")


def load(path):
    return json.loads(path.read_bytes())


def payload(path, version, kind):
    item = load(path)
    if (item["schema_version"], item["kind"]) != (version, kind):
        raise ValueError(f"unexpected contract: {path}")
    return item["payload"]


def graph_dataset(identifier):
    folder = REFERENCE / identifier
    evidence = payload(folder / "evidence.json", "1.2", "published_human_annotations")
    coverage = payload(folder / "coverage.json", "1.2", "published_human_annotations")
    claims = {ident: evidence["claims"][ident] for ident in CLAIMS[identifier]}
    slices = []
    for window in evidence["windows"]:
        directory = folder / "graphs" / window["id"]
        signed = payload(directory / "actor_claim.json", "1.2", "discourse_alignment_graph")
        if signed is None:
            slices.append({**window, "visibleClaims": {}, "nodes": [], "signed": [], "agreement": [], "evidence": []})
            continue
        candidates, edges = {}, []
        for claim in claims:
            linked = [e for e in signed["edges"] if e["target"] == f"claim:{claim}"]
            counts = Counter()
            for edge in linked:
                counts[edge["source"]] += edge["count"]
            keep = sorted(counts, key=lambda node: (-counts[node], node))[:10]
            candidates[claim] = {"actors": len(counts), "codes": sum(counts.values())}
            edges.extend(e for e in linked if e["source"] in keep)
        present = {e[k] for e in edges for k in ("source", "target")}
        node_keys = {(e["source"], e["target"], e["native_label"]) for e in edges}
        samples = [
            {k: row[k] for k in EVIDENCE_FIELDS} for row in evidence["records"]
            if window["start"] <= row["day"] < window["stop"]
            and (f"actor:{row['actor_id']}", f"claim:{row['claim_id']}", row["native_label"]) in node_keys
        ]
        agreement = payload(directory / "actor_agreement.json", "1.2", "discourse_alignment_graph")
        slices.append({**window, "visibleClaims": candidates,
                       "nodes": [node for node in signed["nodes"] if node["id"] in present],
                       "signed": edges, "agreement": [e for e in (agreement or {}).get("edges", [])
                                                      if e["source"] in present and e["target"] in present],
                       "evidence": samples})
    return {"id": identifier, "name": GRAPH_NAMES[identifier], "initial": INITIAL[identifier],
            "claims": claims, "labels": evidence["labels"], "source": evidence["source_url"],
            "counts": {key: coverage[key] for key in ("actors", "claims", "observations")},
            "windows": slices, "structure": load(folder / "structural.json")["reason"]}


def score_sets():
    zurich = payload(FINAL / "angst_actual.json", "1.3", "actual_classifier_reconstruction")
    tfidf, nli = [
        payload(FINAL / filename, "1.3", "actual_classifier_reconstruction")
        for filename in ("eder_tfidf_actual.json", "eder_deberta_actual.json")
    ]
    panels = [("zurich-paired", "Zurich · paired evidence", zurich, zurich["summary"]),
              ("zurich-full", "Zurich · full reference", zurich, zurich["variants"]["full_human_frame"]),
              ("eder-tfidf", "Eder · TF-IDF", tfidf, tfidf["summary"]),
              ("eder-deberta", "Eder · DeBERTa", nli, nli["summary"])]
    return [{
        "id": identifier, "name": title, "nativeLabels": study["native_labels"],
        "scope": study["scope"], "comparisons": summary["n"], "blocks": summary["claim_blocks"],
        "methods": {method: {field: summary["errors"]["fixed_clean_roster"][method][field]
                             for field in ("level_mae", "change_mae", "change_n")}
                    for method in METHODS},
        "bounds": {key: summary["bounds"][key]
                   for key in ("fixed_clean_roster_known_gold", "fixed_clean_roster_known_classification_budget")},
    } for identifier, title, study, summary in panels]


def case_study(dataset):
    data = payload(FINAL / f"{dataset}_sensitivity.json", "1.3", "ai_adjudicated_sensitivity")
    comparison = next((c for c in data["adjacent_comparisons"]
                       if c["claim"] == "vote" and c["months"] == ["2026-09", "2026-10"]), None)
    return {"id": dataset, "ratings": data["audit"]["numeric_measurements"],
            "observedWindows": len(data["windows"]), "strict": data["strict_status_counts"],
            "comparison": comparison}


def laboratory():
    published = payload(PHASE / "laboratory.json", "1.1", "synthetic_demonstration")
    presets = [
        ("baseline", "Unperturbed fixture", {}),
        ("duplicates", "Duplicate evidence", published["parameters"]),
        ("composition", "Speaker replacement", {"reobserved_actor_replacements": 3}),
        ("contribution", "Contribution imbalance", {"contribution_multiplier": 4}),
        ("missing", "Missing observations", {"missing_fraction": .35, "known_change_actors": 4}),
        ("noise", "Rating noise", {"rating_noise_probability": .25, "known_change_actors": 4}),
        ("change", "Injected change", {"known_change_actors": 4}),
    ]
    cases = []
    for key, label, parameters in presets:
        result = laboratory_response(LabParameters(**parameters)).model_dump(mode="json")["payload"]
        methods = {method: value["metrics"]["p_ge_1"] for method, value in result["methods"].items()}
        cases.append({"id": key, "name": label, "parameters": result["parameters"],
                      "reference": result["reference_matched_support_shift"], "counts": result["counts"],
                      "assessment": {k: result["assessment"].get(k) for k in
                                     ("status", "reason", "interval", "matched_actors", "estimate")},
                      "methods": methods})
    return cases


def compatibility():
    paths = []
    for base, keys in ((REFERENCE, ("path",)), (FINAL, ("prior_contract",))):
        for row in load(base / "datasets.json")["payload"]:
            for key in keys:
                if row.get(key):
                    paths.append((base / row[key]).resolve())
            paths.extend((base / resource).resolve() for resource in row.get("resources", {}).values())
    legacy = load(PHASE / "benchmark_m2.json")
    required = load(PHASE / "schemas.json")["benchmark"]["$defs"]["BenchmarkPayload"]["required"]
    return {"registries": ["1.1", "1.2", "1.3"], "resolved_paths": sum(p.exists() for p in paths),
            "checked_paths": len(paths),
            "legacy_m2_missing_current_fields": [key for key in required if key not in legacy["payload"]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "frontend/public/review-data.json")
    args = parser.parse_args()
    points = payload(FINAL / "angst_temporal.json", "1.3", "temporal_resolution")["points"]
    data = {"version": 1, "graphs": [graph_dataset(key) for key in GRAPH_NAMES],
            "evaluations": score_sets(), "cases": [case_study(k) for k in ("cjp", "bjp")],
            "trajectory": [p for p in points if p["policy"] == "fixed_calendar" and p["claim"] == "more_biking"],
            "lab": laboratory()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    copyfile(FINAL.parent / "figures/quantification_change.png", args.output.with_name("quantification-change.png"))
    print(json.dumps({"fixture_bytes": args.output.stat().st_size, **compatibility()}))


if __name__ == "__main__":
    main()
