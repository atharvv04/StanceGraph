"""Build an allowlisted Studio data directory from frozen analytical outputs."""

import argparse
from datetime import date
import json
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from pydantic_core import to_jsonable_python

from stancegraph.corpus import Corpus
from stancegraph.product import operational_graph

ROOT = Path(__file__).resolve().parents[1]
PHASE = ROOT / "results/m3-a/payloads"
REFERENCE = ROOT / "results/m3-a/reference-validation/payloads"
FINAL = ROOT / "results/final-research/payloads"
INDIA = {"cjp": "cjp-m2", "bjp": "india-m3"}
REFS = ("eder-iraq-commons", "german-nuclear-phaseout")
NAMES = {
    "cjp": ("CJP", "Cockroach Janta Party"),
    "bjp": ("BJP", "Bharatiya Janata Party"),
    "eder-iraq-commons": ("UK Commons · Iraq", "UK Commons Iraq debates"),
    "german-nuclear-phaseout": ("Nuclear phase-out", "German nuclear phase-out"),
    "angst-zurich-transport": ("Zurich transport", "Zurich sustainable transport"),
}
EXPERIMENTS = {
    "benchmark_m2": ("Native-label classification · M2", PHASE, "classification"),
    "benchmark_tfidf": ("TF-IDF benchmarks", PHASE, "classification"),
    "benchmark_english": ("English NLI benchmarks", PHASE, "classification"),
    "benchmark_semeval_clean": ("SemEval · contamination screen", PHASE, "classification"),
    "benchmark_code_mixed": ("Code-mixed stance benchmarks", PHASE, "classification"),
    "controlled_m2": ("Controlled corpus perturbations", PHASE, "robustness"),
    "controlled_selective": ("Selective transition decisions", PHASE, "robustness"),
    "eder_reconstruction": ("UK Commons · signed edge recovery", REFERENCE, "reconstruction"),
    "nuclear_reconstruction": ("Nuclear phase-out · signed edge recovery", REFERENCE, "reconstruction"),
    "angst_actual": ("Zurich · paired and full reference", FINAL, "quantification"),
    "eder_tfidf_actual": ("UK Commons · TF-IDF reconstruction", FINAL, "quantification"),
    "eder_deberta_actual": ("UK Commons · DeBERTa reconstruction", FINAL, "quantification"),
    "angst_controlled": ("Zurich · controlled measurement stress", FINAL, "robustness"),
    "eder_tfidf_controlled": ("UK Commons · controlled measurement stress", FINAL, "robustness"),
    "nuclear_all_controlled": ("Nuclear phase-out · controlled measurement stress", FINAL, "robustness"),
    "nuclear_people_controlled": ("Nuclear phase-out · people-only sensitivity", FINAL, "robustness"),
    "angst_errors": ("Zurich · classification errors", FINAL, "quantification"),
    "eder_tfidf_errors": ("UK Commons · TF-IDF error diagnostics", FINAL, "quantification"),
    "eder_deberta_errors": ("UK Commons · DeBERTa error diagnostics", FINAL, "quantification"),
    "angst_temporal": ("Zurich · window resolution", FINAL, "quantification"),
    "angst_replication": ("Zurich · published replication", FINAL, "reconstruction"),
    "parlamint_ches": ("ParlaMint–CHES · join feasibility", REFERENCE, "feasibility"),
}

ENVELOPE = ("schema_version", "kind", "dataset_id", "view", "as_of", "state", "reason")
PROPS = """
    id name title proposition founded_on parent_id organization_id person_id organization_voice
    occurred_on attribution uncertain_speaker account_id issue_ids role_id valid_from valid_until
    observed_on rating zero_subtype epsilon_reason annotation_status available_on evidence_ids
    end_evidence_ids evidence_id statement_id issue_id relation channel publisher language source_type
    published_on retrieved_at url
""".split()
REF_EVIDENCE = """
    id actor_id actor_kind claim_id day upstream_day date_correction_source date_semantics
    native_label organization locator document_id publisher source_url label_available_on
""".split()


def read(path):
    return json.loads(path.read_bytes())


def pick(mapping, fields):
    return {key: mapping[key] for key in fields if key in mapping}


def public_url(value):
    if not value:
        return None
    try:
        parsed = urlsplit(str(value))
    except ValueError:
        return None
    if parsed.scheme not in ("https", "http") or not parsed.hostname or parsed.username or parsed.password:
        return None
    if parsed.hostname == "localhost" or parsed.hostname.endswith((".local", ".internal")):
        return None
    # Preserve a small set of publication identifiers, excluding arbitrary query data.
    from urllib.parse import parse_qsl, urlencode
    allowed = {"v", "p", "id", "articleid"}
    query = urlencode([(k, v) for k, v in parse_qsl(parsed.query) if k.lower() in allowed])
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, query, ""))


def props(value):
    result = pick(value, PROPS)
    if "url" in result:
        result["url"] = public_url(result["url"])
    return result


def wrap(source, payload):
    return {**pick(source, ENVELOPE), "payload": payload}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable_python(value), ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def sanitize_graph(source):
    payload = source["payload"]
    if payload is None:
        return wrap(source, None)
    native = "elements" not in payload
    if native:
        return wrap(source, {
            "projection": payload["projection"], "window": payload["window"],
            "nodes": [pick(n, ("id", "label", "kind")) for n in payload["nodes"]],
            "edges": [pick(e, ("id", "source", "target", "count", "native_label")) for e in payload["edges"]],
        })
    nodes, edges = payload["elements"]["nodes"], payload["elements"]["edges"]
    return wrap(source, {
        "projection": payload["projection"],
        "nodes": [{
            **pick(n["data"], ("id", "kind")),
            "label": next((n["data"]["properties"][k] for k in ("name", "title", "id") if k in n["data"]["properties"]), n["data"]["id"]),
            "properties": props(n["data"]["properties"]),
        } for n in nodes],
        "edges": [{**pick(e["data"], ("id", "kind", "source", "target")), "properties": props(e["data"]["properties"])}
                  for e in edges],
        "provenance": [pick(row, ("id", "document_id", "locator", "available_on", "variant")) for row in payload["evidence"]],
    })


def retrospective_month(graph, month, structured=False):
    """Use dated observed edges and related recorded roles, preserving rating availability."""
    data = graph["payload"]
    anchors = {nod["id"] for nod in data["nodes"] if nod["kind"] in {"statement", "event"}
               and (nod["properties"].get("occurred_on") or "")[:7] == month}
    edges = [e for e in data["edges"] if
             (e["properties"].get("occurred_on") or "")[:7] == month
             or (not structured and (e["source"] in anchors or e["target"] in anchors))]
    endpoints = {edge[key] for edge in edges for key in ("source", "target")}
    if not structured:
        edges.extend(e for e in data["edges"] if e["kind"] == "role_assignment" and e["target"] in endpoints
                     and (e["properties"].get("valid_from") or "")[:7] <= month
                     and (not e["properties"].get("valid_until") or e["properties"]["valid_until"][:7] >= month))
    endpoints.update(edge[key] for edge in edges for key in ("source", "target"))
    return wrap(graph, {"projection": data["projection"], "window": {"id": month, "semantics": "occurrence_month"},
                        "edges": edges, "nodes": [n for n in data["nodes"] if n["id"] in anchors or n["id"] in endpoints]})


def india_export(dataset, folder, config):
    source = PHASE / dataset
    corpus = Corpus.model_validate_json((ROOT / "data" / INDIA[dataset] / "corpus_ai.json").read_bytes())
    graph = sanitize_graph(read(source / "graph.json"))
    save(folder / "graph/heterogeneous/all.json", graph)
    # The role-chain view is a projection of documented evidence. Ratings stay on their issue edges.
    chain_edges = {"role_assignment", "authorship", "statement_issue", "operates_account"}
    chain = {**graph["payload"], "projection": "role_statement_issue",
             "edges": [e for e in graph["payload"]["edges"] if e["kind"] in chain_edges]}
    ids = {edge[key] for edge in chain["edges"] for key in ("source", "target")}
    chain["nodes"] = [node for node in chain["nodes"] if node["id"] in ids]
    chain_graph = {**graph, "payload": chain}
    structure = sanitize_graph(read(source / "structure.json"))
    save(folder / "graph/role-chain/all.json", chain_graph)
    save(folder / "graph/structure/all.json", structure)
    days = sorted({day for doc in corpus.documents if (day := doc.available_on) and day <= corpus.cutoff})
    # Keep the last observed day per month. Each snapshot uses the same availability gate as research.
    dates = {day.isoformat()[:7]: day for day in days}
    dates[corpus.cutoff.isoformat()[:7]] = corpus.cutoff
    for day in dates.values():
        frozen = read(source / "graph_operational.json")
        if frozen["as_of"] != day.isoformat():
            frozen["as_of"] = day.isoformat()
            frozen["payload"] = operational_graph(corpus, day).model_dump(mode="json")
        save(folder / f"graph/operational/{day}.json", sanitize_graph(frozen))
    config["windows"] = {"all": [{"id": "all", "label": "Retrospective corpus"}],
                         "operational": [{"id": str(day), "label": f"Known by {day}"} for day in dates.values()]}
    months = sorted({row.occurred_on.isoformat()[:7] for row in corpus.statements if row.occurred_on})
    for mode, blob in (("heterogeneous", graph), ("role-chain", chain_graph), ("structure", structure)):
        windows = config["windows"]["all"].copy()
        if blob["payload"] is not None:
            for month in months:
                snapshot = retrospective_month(blob, month, structured=mode == "structure")
                if snapshot["payload"]["edges"]:
                    save(folder / f"graph/{mode}/{month}.json", snapshot)
                    windows.append({"id": month, "label": f"Occurred in {month}"})
        config["windows"][mode] = windows
    config["graphs"] = ["heterogeneous", "role-chain", "structure", "operational"]
    labels = {str(value): str(value) for value in (-2, -1, 0, 1, 2)}
    labels["epsilon"] = "Epsilon · no usable rating"
    config["labels"] = labels
    config["claims"] = {row.id: row.title for row in corpus.issues}
    config["definitions"] = {row.id: row.proposition for row in corpus.issues}
    for name in ("coverage", "trajectories", "comparisons"):
        blob = read(source / f"{name}.json")
        if name == "comparisons":
            for row in blob["payload"]:
                row["events"] = [props(event) for event in row["events"]]
                row["assessment"].pop("eligible_actors", None)
        save(folder / f"{name}.json", blob)
    save(folder / "sensitivity.json", read(FINAL / f"{dataset}_sensitivity.json"))
    config["resources"] = ["coverage", "trajectories", "comparisons", "sensitivity", "evidence"]
    tabs = corpus.tables()
    measurements = {}
    for row in corpus.observations:
        measurements.setdefault(row.statement_id, []).append(row)
    records = []
    for row in corpus.statements:
        person = tabs["persons"].get(row.person_id)
        organization = tabs["organizations"].get(row.organization_id)
        for rating in measurements.get(row.id, [None]):
            for ref_id in (rating.evidence_ids if rating and rating.evidence_ids else row.evidence_ids):
                ref = tabs["evidence"][ref_id]
                doc = tabs["documents"][ref.document_id]
                records.append({
                    "id": len(records) + 1, "statement_id": row.id,
                    "actor_id": row.person_id or row.account_id or row.organization_id,
                    "actor": person.name if person else organization.name if organization else row.organization_id,
                    "organization": organization.name if organization else row.organization_id,
                    "claim_id": rating.issue_id if rating else None, "day": row.occurred_on,
                    "date_semantics": "statement_occurrence", "provenance_id": ref.id,
                    "native_label": (str(rating.rating) if rating.rating is not None else
                                     "epsilon" if rating.epsilon_reason else None) if rating else None,
                    "zero_subtype": rating.zero_subtype if rating else None,
                    "epsilon_reason": rating.epsilon_reason if rating else None,
                    "label_origin": rating.annotation_status if rating else None,
                    "label_available_on": rating.available_on if rating else None,
                    "published_on": doc.published_on, "available_on": ref.available_on,
                    "retrieved_at": doc.retrieved_at, "attribution": row.attribution,
                    "uncertain_speaker": row.uncertain_speaker, "locator": ref.locator,
                    "document_id": doc.id, "publisher": doc.publisher, "source_url": public_url(doc.url),
                })
    save(folder / "evidence.json", wrap(graph, records))


def reference_export(dataset, folder, config):
    source = REFERENCE / dataset
    evidence = read(source / "evidence.json")
    body = evidence["payload"]
    config.update(labels=body["labels"], claims={k: k.split(" - ", 1)[-1] for k in body["claims"]},
                  definitions=body["claims"], source=public_url(body["source_url"]),
                  license=body["license"], graphs=["actor_claim", "actor_agreement", "actor_disagreement"],
                  windows={"discursive": body["windows"]}, resources=["coverage", "trajectories", "evidence"])
    for window in body["windows"]:
        for mode in config["graphs"]:
            graph = source / "graphs" / window["id"] / f"{mode}.json"
            save(folder / f"graph/{mode}/{window['id']}.json", sanitize_graph(read(graph)))
    records = []
    for source_row in body["records"]:
        row = pick(source_row, REF_EVIDENCE)
        row.update(actor=row["actor_id"], label_origin="published_human")
        row["source_url"] = public_url(row["source_url"])
        if "date_correction_source" in row:
            row["date_correction_source"] = public_url(row["date_correction_source"])
        records.append(row)
    save(folder / "evidence.json", wrap(evidence, records))
    for name in ("coverage", "trajectories"):
        save(folder / f"{name}.json", read(source / f"{name}.json"))


def historical_benchmark(blob):
    # Preserve native label ordering and measured scores. Keep unpublished transfer details local.
    raw = blob["payload"]
    if raw.get("schema_version") != "1" or "scores" in raw or "reproducibility" in raw:
        raise ValueError("unexpected historical benchmark schema")
    return wrap(blob, {
        "historical_format": raw["schema_version"], "validation": raw["validation"],
        "packages": raw["packages"],
        "datasets": {k: pick(v, ("native_label_order", "train_used", "models"))
                     for k, v in raw["datasets"].items()},
    })


def experiment_blob(identifier, directory, *, public=False):
    if identifier.endswith("_reconstruction"):
        directory = directory / REFS[identifier.startswith("nuclear")]
        return read(directory / "reconstruction.json")
    blob = read(directory / f"{identifier}.json")
    if identifier == "benchmark_m2":
        return historical_benchmark(blob)
    if identifier == "controlled_m2":
        return wrap(blob, pick(blob["payload"], ("settings", "seed_ratings", "results")))
    if identifier.startswith("benchmark_"):
        return wrap(blob, {"scores": [pick(score, (
            "dataset", "model", "method", "split", "native_labels", "metrics", "n", "accuracy", "macro_f1",
            "per_class", "confusion", "coverage", "scope", "ece", "seconds", "length", "labels",
            "confusion_matrix", "brier", "timing", "mean_latency_ms", "calibration_error",
            "calibration_ece", "multiclass_brier", "test_examples_per_second",
        )) for score in blob["payload"]["scores"]]})
    if identifier == "parlamint_ches":
        payload = pick(blob["payload"], (
            "data_kind", "country", "survey_dimension", "survey_scale", "speech_scope",
            "pre_fieldwork_windows", "waves", "party_pairs_with_matched_speech_in_adjacent_reference_waves",
            "validated_directional_speech_observations", "organization_level_evaluation", "reason", "sources",
        ))
        if public:
            payload["waves"] = {key: pick(wave, ("expert_parties", "expert_nonmissing_dimension",
                                "parties_with_coded_speech_and_outcome", "unique_matched_speakers", "counts"))
                                for key, wave in payload["waves"].items()}
            payload.pop("party_pairs_with_matched_speech_in_adjacent_reference_waves", None)
        return wrap(blob, payload)
    return blob


def build(output, profile="public"):
    entries = []
    for entry in read(FINAL / "datasets.json")["payload"]:
        dataset = entry["id"]
        name, title = NAMES[dataset]
        folder = output / "datasets" / dataset
        config = {**pick(entry, ("label_origin", "native_scale", "limitations")),
                  "id": dataset, "name": name, "title": title}
        if profile == "public" and dataset in (*INDIA, REFS[0]):
            origin = PHASE if dataset in INDIA else REFERENCE
            source = origin / dataset
            coverage = read(source / "coverage.json")
            scope = ("Public release has aggregate case-study counts. Actor and statement records require a separate rights review."
                     if dataset in INDIA else "Public release has aggregate coverage. The scope of the annotation release terms needs confirmation for record-level redistribution.")
            config.update(resources=["coverage"], graphs=[], windows={}, labels={}, claims={},
                          license=scope, unavailable_reason=scope)
            if dataset == REFS[0]:
                config["source"] = "https://github.com/franzeder/dna-example"
                coverage["payload"].pop("eligible_panels", None)
                coverage["payload"].pop("document_date_corrections", None)
            save(folder / "coverage.json", coverage)
        elif dataset in INDIA:
            config["license"] = "Study metadata and source citations. Linked material remains under publisher terms."
            india_export(dataset, folder, config)
        elif dataset in REFS:
            reference_export(dataset, folder, config)
        else:
            config.update(resources=["coverage", "trajectories"], graphs=[], windows={},
                          labels={v: v for v in ("opposition", "irrelevant", "support")}, claims={},
                          license="Aggregate results. Replication code CC BY-NC-SA 4.0; Swissdox article text excluded.",
                          source="https://doi.org/10.5281/zenodo.14713808")
            replication = read(FINAL / "angst_replication.json")
            save(folder / "coverage.json", wrap(replication, replication["payload"]["audit"]))
            temporal = read(FINAL / "angst_temporal.json")
            save(folder / "trajectories.json", temporal)
            config["claims"] = {p["claim"]: p["claim"].replace("_", " ") for p in temporal["payload"]["points"]}
        entries.append(config)
    experiments = []
    for key, (title, directory, category) in EXPERIMENTS.items():
        blob = experiment_blob(key, directory, public=profile == "public")
        experiments.append({"id": key, "title": title, "group": category, **pick(blob, ENVELOPE)})
        save(output / f"experiments/{key}.json", blob)
    save(output / "registry.json", {"version": 1, "profile": profile, "datasets": entries, "experiments": experiments})
    panels = []
    for title, key, variant in (
        ("Zurich · paired evidence", "angst_actual", None), ("Zurich · full reference", "angst_actual", "full_human_frame"),
        ("Eder · TF-IDF", "eder_tfidf_actual", None), ("Eder · DeBERTa", "eder_deberta_actual", None),
    ):
        data = read(FINAL / (key + ".json"))["payload"]
        summary = data["variants"][variant] if variant else data["summary"]
        row = summary["errors"]["fixed_clean_roster"]
        panels.append({"name": title, "comparisons": summary["n"], "blocks": summary["claim_blocks"],
                       "equal_actor": row["equal_actor_cc"]["change_mae"], "joint": row["joint_acc"]["change_mae"]})
    cases = []
    for dataset in INDIA:
        data = read(FINAL / (dataset + "_sensitivity.json"))["payload"]
        cases.append({"id": dataset, "ratings": data["audit"]["numeric_measurements"], "windows": len(data["windows"]),
                      "insufficient": data["strict_status_counts"].get("insufficient_evidence", 0)})
    references = [{"id": d["id"], "name": d["title"], "url": d["source"],
                   "records": read(output / "datasets" / d["id"] / "coverage.json")["payload"]["observations"]}
                  for d in entries if d["id"] in REFS]
    save(output / "research.json", {"evaluations": panels, "cases": cases, "references": references})
    return entries, experiments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=("public", "local-review"), default="public")
    args = parser.parse_args()
    if args.out.resolve().exists() and any(args.out.resolve().iterdir()):
        parser.error("Use a fresh directory for each release build.")
    entries, experiments = build(args.out, args.profile)
    files = list(args.out.rglob("*.json"))
    print(json.dumps({"datasets": len(entries), "experiments": len(experiments),
                      "files": len(files), "bytes": sum(file.stat().st_size for file in files)}))


if __name__ == "__main__":
    main()

