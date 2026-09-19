"""Observed attention, evidence timelines, graph export and aggregation inputs."""

import argparse
from collections import Counter, defaultdict
from datetime import date
import json
from math import isfinite
from pathlib import Path
from typing import Literal

from .corpus import Corpus, attributable, observed_on


Policy = Literal["statement", "equal_actor", "matched_actor", "role_aware", "official_only"]


def attention(corpus, *, collapse_versions=False):
    tables = corpus.tables()
    evidence, documents = tables["evidence"], tables["documents"]
    statements = tables["statements"]
    rows = defaultdict(set)
    versions = {}
    for pair in corpus.observations:
        statement = statements[pair.statement_id]
        if not attributable(statement):
            continue
        actor = statement.person_id or statement.organization_id
        day = observed_on(statement, evidence, documents)
        prefix = (statement.organization_id, actor, pair.issue_id)
        month = day.isoformat()[:7] if day else None
        if collapse_versions and statement.duplicate_group:
            key = (*prefix, statement.duplicate_group)
            candidate = (day or date.max, statement.id)
            if key not in versions or candidate < versions[key][0]:
                versions[key] = (candidate, month)
        else:
            rows[(*prefix, month)].add(statement.id)
    for (org, actor, issue, _), ((_, statement_id), month) in versions.items():
        rows[(org, actor, issue, month)].add(statement_id)
    return [
        {"organization_id": org, "actor_id": actor, "issue_id": issue, "month": month,
         "unique_statements": len(ids), "statement_ids": sorted(ids)}
        for (org, actor, issue, month), ids in sorted(rows.items(), key=lambda item: tuple(
            value or "" for value in item[0]))
    ]


def graph(corpus, cutoff=None):
    """Full descriptive graph or cutoff-safe graph with eligible evidence and ratings."""
    tables = corpus.tables()
    eligible = corpus.snapshot_ids(cutoff) if cutoff is not None else {
        name: set(rows) for name, rows in tables.items()
    }
    keep = {name: set(ids) for name, ids in eligible.items()}
    evidence = tables["evidence"]
    keep["documents"] = {evidence[key].document_id for key in keep["evidence"]}

    def with_evidence(row, end=False):
        result = row.model_dump(mode="json")
        result["evidence_ids"] = sorted(set(row.evidence_ids) & keep["evidence"])
        if end:
            result["end_evidence_ids"] = sorted(set(row.end_evidence_ids) & keep["evidence"])
            if not result["end_evidence_ids"]:
                result["valid_until"] = None
        return result

    edges = []

    def edge(kind, key, source, target, values):
        edges.append({"id": f"{kind}:{key}", "kind": kind, "source": source, "target": target,
                      "properties": values})

    for key in sorted(keep["role_assignments"]):
        row = tables["role_assignments"][key]
        edge("role_assignment", key, f"role:{row.role_id}", f"person:{row.person_id}",
             with_evidence(row, end=True))
    for key in sorted(keep["official_accounts"]):
        account = tables["official_accounts"][key]
        edge("operates_account", key, f"organization:{account.organization_id}", f"account:{key}",
             with_evidence(account))
    for key in sorted(keep["statements"]):
        row = tables["statements"][key]
        account_id = row.account_id if row.account_id in keep["official_accounts"] else None
        source = (f"person:{row.person_id}" if row.person_id else
                  f"account:{account_id}" if account_id else f"organization:{row.organization_id}")
        kind = "candidate_attribution" if row.uncertain_speaker else "authorship"
        properties = with_evidence(row)
        properties["account_id"] = account_id
        if row.person_id or row.organization_voice:
            edge(kind, key, source, f"statement:{key}", properties)
        for ref in properties["evidence_ids"]:
            edge("source_evidence", f"{key}:{ref}", f"statement:{key}",
                 f"document:{evidence[ref].document_id}", {"evidence_id": ref})
    for key in sorted(keep["observations"]):
        row = tables["observations"][key]
        edge("statement_issue", key, f"statement:{row.statement_id}", f"issue:{row.issue_id}",
             with_evidence(row))
    for key in sorted(keep["relationships"]):
        row = tables["relationships"][key]
        target = (f"person:{row.target_person_id}" if row.target_person_id else
                  f"organization:{row.target_organization_id}" if row.target_organization_id else
                  f"document:{row.target_document_id}")
        if row.target_document_id:
            keep["documents"].add(row.target_document_id)
        edge(row.relation, key, f"person:{row.source_person_id}", target, with_evidence(row, end=True))
    for key in sorted(keep["external_events"]):
        row = tables["external_events"][key]
        for issue in row.issue_ids:
            edge("event_issue", f"{key}:{issue}", f"event:{key}", f"issue:{issue}", with_evidence(row))
        for ref in sorted(set(row.evidence_ids) & keep["evidence"]):
            edge("event_evidence", f"{key}:{ref}", f"event:{key}",
                 f"document:{evidence[ref].document_id}", {"evidence_id": ref})
    kinds = {
        "organizations": "organization", "persons": "person", "roles": "role", "documents": "document",
        "statements": "statement", "issues": "issue", "external_events": "event",
        "official_accounts": "account",
    }
    connected = {row[k] for row in edges for k in ("source", "target")}
    nodes = []
    for table, kind in kinds.items():
        keys = keep.get(table, set(tables[table]))
        for key in sorted(keys):
            node_id = f"{kind}:{key}"
            if cutoff is not None and node_id not in connected:
                continue
            row = tables[table][key]
            values = with_evidence(row) if hasattr(row, "evidence_ids") else row.model_dump(mode="json")
            if kind == "statement" and values["account_id"] not in keep["official_accounts"]:
                values["account_id"] = None
            nodes.append({"id": node_id, "kind": kind, "properties": values})
    refs = [evidence[key].model_dump(mode="json") for key in sorted(keep["evidence"])]
    return {"as_of": cutoff.isoformat() if cutoff else None,
            "nodes": nodes, "edges": edges, "evidence": refs}


def aggregation_inputs(
    corpus: Corpus, start: date, stop: date, policy: Policy, *,
    comparison_actors: dict[tuple[str, str], set[str]] | None = None,
    role_weights: dict[str, float] | None = None,
):
    """Return weighted adjudicated inputs by organization and issue without computing trajectories."""
    if stop <= start:
        raise ValueError("window must be nonempty and half-open")
    if policy not in {"statement", "equal_actor", "matched_actor", "role_aware", "official_only"}:
        raise ValueError("unknown aggregation policy")
    if policy == "matched_actor" and comparison_actors is None:
        raise ValueError("supply an explicit shared actor cohort for each organization and issue")
    if policy == "role_aware" and (not role_weights or not all(
        isfinite(value) and value > 0 for value in role_weights.values()
    )):
        raise ValueError("supply positive finite and predeclared role weights")
    tables = corpus.tables()
    counters = Counter()
    rows = []
    roles_by_person = defaultdict(list)
    for role in corpus.role_assignments:
        roles_by_person[role.person_id].append(role)
    for pair in corpus.observations:
        statement = tables["statements"][pair.statement_id]
        day = statement.occurred_on
        if not day or not (start <= day < stop) or not attributable(statement):
            continue
        if pair.annotation_status != "human" or pair.rating is None:
            counters["without_usable_human_rating"] += 1
            continue
        documents = [tables["documents"][tables["evidence"][key].document_id] for key in pair.evidence_ids]
        comparison_key = (statement.organization_id, pair.issue_id)
        if policy == "official_only":
            if not statement.organization_voice or not any(doc.source_type == "official" for doc in documents):
                continue
        elif not statement.person_id:
            continue
        if policy == "matched_actor" and statement.person_id not in comparison_actors.get(comparison_key, set()):
            continue
        role_factor = 1.0
        if policy == "role_aware":
            active = {role.role_id for role in roles_by_person[statement.person_id]
                      if tables["roles"][role.role_id].organization_id == statement.organization_id
                      and ((role.valid_from and role.valid_from <= day and
                            (not role.valid_until or day < role.valid_until))
                           or (role.valid_from is None and role.observed_on == day))}
            if len(active) != 1 or not active.issubset(role_weights):
                counters["excluded_unresolved_role"] += 1
                continue
            role_factor = role_weights[next(iter(active))]
        rows.append({
            "pair_id": pair.id, "organization_id": statement.organization_id, "issue_id": pair.issue_id,
            "person_id": statement.person_id, "day": day.isoformat(), "rating": pair.rating,
            "zero_subtype": pair.zero_subtype, "weight": role_factor,
            "source_ids": [doc.id for doc in documents], "duplicate_group": statement.duplicate_group,
        })
    if policy in {"equal_actor", "matched_actor", "role_aware"}:
        key_counts = Counter((row["organization_id"], row["issue_id"], row["person_id"]) for row in rows)
        for row in rows:
            row["weight"] /= key_counts[row["organization_id"], row["issue_id"], row["person_id"]]
    return {"rows": rows, "exclusions": dict(counters)}


def matched_actors(first_rows, second_rows):
    def actors(rows):
        by_issue = defaultdict(set)
        for row in rows:
            if row["person_id"]:
                by_issue[(row["organization_id"], row["issue_id"])].add(row["person_id"])
        return by_issue

    first, second = actors(first_rows), actors(second_rows)
    return {key: {"matched": first[key] & second[key], "entrants": second[key] - first[key],
                  "exits": first[key] - second[key]} for key in first.keys() | second.keys()}


def actor_timeline(corpus):
    tables = corpus.tables()
    rows = []
    for statement in corpus.statements:
        if attributable(statement):
            day = observed_on(statement, tables["evidence"], tables["documents"])
            rows.append({
                "actor_id": statement.person_id or statement.organization_id,
                "statement_id": statement.id,
                "occurred_on": statement.occurred_on.isoformat() if statement.occurred_on else None,
                "observed_on": day.isoformat() if day else None,
            })
    return sorted(rows, key=lambda row: (row["actor_id"], row["observed_on"] or "", row["statement_id"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--as-of", type=date.fromisoformat)
    args = parser.parse_args()
    corpus = Corpus.model_validate_json(args.corpus.read_bytes())
    layers = {"observed_attention.json": attention(corpus), "temporal_graph.json": graph(corpus, args.as_of),
              "actor_timeline.json": actor_timeline(corpus),
              "actor_roles.json": [row.model_dump(mode="json") for row in corpus.role_assignments],
              "sources.json": [row.model_dump(mode="json") for row in corpus.documents]}
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in layers.items():
        (args.output / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print(f"Wrote {len(layers['observed_attention.json'])} evidence cells and "
          f"{len(layers['temporal_graph.json']['edges'])} graph links")


if __name__ == "__main__":
    main()
