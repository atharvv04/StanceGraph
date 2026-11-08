"""Independently reproduce the published graph intersection and audit paired edge units."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
from hashlib import sha256
from io import TextIOWrapper
import json
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

from stancegraph.cli import write_json


SOURCE = "https://doi.org/10.5281/zenodo.14713808"
ARCHIVE = "3a4d5d00c3e0dff61f679489caf2e2bc90a918f6e02a0e21f93a9c88e5855659"
KEY_COLUMNS = ("actor_id", "belief_id", "timestamp", "medium_id", "par_id", "article_id", "statement")
LABELS = ("opposition", "support", "irrelevant")


def read_table(archive, graph, table):
    with archive.open(f"data/{graph}/{table}.csv") as file:
        return list(csv.DictReader(TextIOWrapper(file, encoding="utf-8")))


def index_edges(rows):
    index = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in KEY_COLUMNS)
        if not all(key) or row["stance_pred"] not in LABELS:
            raise ValueError("unexpected missing join key or native qualifier")
        index[key].append(row["stance_pred"])
    return index


def metrics(pairs, labels):
    matrix = [[pairs[y, pred] for pred in labels] for y in labels]
    total = sum(map(sum, matrix))
    per_class = {}
    for i, label in enumerate(labels):
        true_positive, actual, predicted = matrix[i][i], sum(matrix[i]), sum(r[i] for r in matrix)
        per_class[label] = {"n": actual, "precision": true_positive/predicted if predicted else None,
                            "recall": true_positive/actual if actual else None,
                            "f1": 2*true_positive/(actual+predicted) if actual+predicted else None}
    f1s = [score["f1"] for score in per_class.values() if score["f1"] is not None]
    return {"n": total, "matrix": matrix, "labels": list(labels), "per_class": per_class,
            "micro_f1": sum(matrix[i][i] for i in range(len(labels)))/total if total else None,
            "macro_f1": mean(f1s) if f1s else None}


def month_shift(day, months):
    year, month = divmod(day.year * 12 + day.month - 1 + months, 12)
    return date(year, month+1, 1)


def window_modes(rows, lower, upper, *, exclude_irrelevant=False):
    grouped = defaultdict(Counter)
    lower, upper = (f"{value}T00:00:00Z" for value in (lower, upper))
    for row in rows:
        if lower < row["timestamp"] < upper and (not exclude_irrelevant or row["stance_pred"] != "irrelevant"):
            grouped[row["actor_id"], row["belief_id"]][row["stance_pred"]] += 1
    return {key: [sign for sign, count in signs.items() if count == max(signs.values())]
            for key, signs in grouped.items()}


def reproduce(human, automated, source_groups, predicted_groups):
    overlap = source_groups.keys() & predicted_groups.keys()
    naive_join = Counter((y, pred) for key in overlap for y in source_groups[key] for pred in predicted_groups[key])
    baseline = metrics(naive_join, LABELS)
    windows = []
    for duration in (12, 24, 48, 96):
        for step in range(144):
            center = month_shift(date(2012, 1, 1), step)
            lower, upper = (month_shift(center, sign*duration//2).isoformat() for sign in (-1, 1))
            manual = window_modes(human, lower, upper, exclude_irrelevant=True)
            model = window_modes(automated, lower, upper)
            pairs = Counter((actual, guess) for key in manual.keys() & model.keys()
                            for actual in manual[key] for guess in model[key] if guess in LABELS[:2])
            result = metrics(pairs, LABELS[:2])
            windows.append({"duration_months": duration, "center": center.isoformat(), **result})
    return {
        "data_kind": "published_discourse_network_replication",
        "source": SOURCE, "sha256": ARCHIVE,
        "raw_join": baseline, "matched_organizations": len({key[0] for key in overlap}),
        "unique_join_keys": len(overlap), "published_rows": 1264, "published_organizations": 118,
        "published_row_count_match": baseline["n"] == 1264,
        "published_actor_count_match": len({key[0] for key in overlap}) == 118,
        "opinionated_exact_intersection": metrics(naive_join, LABELS[:2]),
        "opinionated_window_scores": windows,
        "window_medians": {
            n: {key: median(values) if (values := [
                    p[key] for p in windows if p["duration_months"] == n and p[key] is not None]) else None
                for key in ("micro_f1", "macro_f1")} for n in (12, 24, 48, 96)},
    }


def audit(human, automated, gold, model, credible):
    def profile(rows, keys):
        return {"rows": len(rows), "unique_keys": len(keys), "actors": len({k[0] for k in keys}),
                "claims": len({k[1] for k in keys}), "first": min(k[2] for k in keys),
                "last": max(k[2] for k in keys), "publishers": dict(Counter(k[3] for k in keys)),
                "articles": len({(k[3], k[5]) for k in keys}), "paragraphs": len({(k[3],k[5],k[4]) for k in keys}),
                "native_rows": dict(Counter(r["stance_pred"] for r in rows)),
                "keys_with_repeats": sum(len(values) > 1 for values in keys.values()),
                "keys_with_conflicting_labels": sum(len(set(values)) > 1 for values in keys.values())}
    resolved = [r for r in credible if r["prediction"] is not None]
    return {
        "source": SOURCE, "archive_sha256": ARCHIVE, "raw_news_available": False,
        "license": "Replicator code CC BY-NC-SA 4.0; raw Swissdox articles have separate restrictions.",
        "annotation_unit": "organization–belief–paragraph",
        "human": profile(human, gold), "automated": profile(automated, model),
        "automated_keys_without_human_annotation": len(model.keys()-gold.keys()),
        "unique_human_resolved": len(credible), "unambiguous_paired_keys": len(resolved),
        "unambiguous_human_without_usable_prediction": len(credible)-len(resolved),
        "pairs_by_year": dict(sorted(Counter(r["day"][:4] for r in resolved).items())),
        "observed_claim_year_cells": len({(r["belief"], r["day"][:4]) for r in credible}),
        "paired_actor_claim_year_cells": len({(r["actor"], r["belief"], r["day"][:4]) for r in resolved}),
        "paired_summary": metrics(Counter((r["gold"], r["prediction"]) for r in resolved), LABELS),
        "conflicting_human_keys_withheld": sum(len(set(values)) > 1 for values in gold.values()),
    }


def import_archive(path):
    if sha256(path.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("the Angst archive differs from the pinned v3 replication artifact")
    with ZipFile(path) as archive:
        human, automated = (read_table(archive, graph, "edgelist")
                            for graph in ("annotations_graph", "discourse_graph"))
        organization_lists = []
        for graph, rows in (("annotations_graph", human), ("discourse_graph", automated)):
            nodes = read_table(archive, graph, "nodelist")
            if any(nodes[int(r["from"])-1]["name"] != r["actor_id"] or
                   nodes[int(r["to"])-1]["name"] != r["belief_id"] for r in rows):
                raise ValueError("edge endpoints disagree with published actor/belief keys")
            organization_lists.append({r["name"] for r in nodes if r["mode"] == "org"})
    gold, model = index_edges(human), index_edges(automated)
    records = []
    for key, values in sorted(gold.items()):
        if len(set(values)) != 1:
            continue
        actor, belief, timestamp, outlet, paragraph, article, _ = key
        other = set(model.get(key, ()))
        records.append({
            "id": sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest(),
            "actor": actor, "actor_kind": "organization", "belief": belief, "day": timestamp[:10],
            "publisher": outlet, "article": article, "paragraph": paragraph, "timestamp": timestamp,
            "gold": values[0], "prediction": next(iter(other)) if len(other) == 1 else None,
            "prediction_availability": "usable" if len(other) == 1 else "conflict" if other else "unmatched",
            "human_rows": len(values), "automated_rows": len(model.get(key, ())),
        })
    corpus = {"data_kind": "published_human_with_separate_automated_edges", "source": SOURCE,
              "archive_sha256": ARCHIVE, "native_labels": list(LABELS),
              "claims": {key[1]: key[-1] for key in gold}, "records": records}
    replica = reproduce(human, automated, gold, model)
    replica["organization_node_list_intersection"] = len(set.intersection(*organization_lists))
    return corpus, audit(human, automated, gold, model, records), replica


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for name, payload in zip(("paired_corpus", "audit", "replication"), import_archive(args.archive)):
        write_json(args.output / f"{name}.json", payload)
