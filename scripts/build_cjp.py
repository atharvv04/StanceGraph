"""Assemble source-linked CJP curation tables into the generic corpus format."""

import argparse
import csv
import json
from pathlib import Path

from stancegraph.cli import write_json
from stancegraph.corpus import Corpus


def read_tsv(root, filename):
    with (root / f"{filename}.tsv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def build(root, attempts):
    documents = {}
    for row in read_tsv(root, "source_review"):
        if row["status"] != "processed":
            continue
        document = {key: row[key] for key in (
            "id", "url", "title", "publisher", "language", "source_type",
            "published_on", "available_on", "retrieved_at", "duplicate_cluster", "duplicate_kind",
        ) if row[key]}
        document["access_method"] = row["retrieval"]
        if row["id"] in attempts:
            direct = attempts[row["id"]]
            if direct["url"] == row["url"] and direct.get("extracted_characters", 0) >= 300:
                document.update(access_method="http", body_sha256=direct["body_sha256"],
                                retrieved_at=direct["retrieved_at"])
        documents[row["id"]] = document

    evidence = []

    def add_evidence(document, locator, summary, variant="primary"):
        row = {
            "id": f"e{len(evidence) + 1:03d}", "document_id": document, "locator": locator,
            "evidence_summary": summary, "variant": variant,
            "available_on": documents[document].get("available_on"),
        }
        evidence.append(row)
        return row["id"]

    statements, observations = {}, []
    for row in read_tsv(root, "statements"):
        ref = add_evidence(row["document"], row["locator"], row["summary"])
        statement = {
            "id": row["id"], "organization_id": "cjp", "organization_voice": row["actor"] == "org",
            "person_id": None if row["actor"] in {"org", "unknown"} else row["actor"],
            "uncertain_speaker": row["actor"] == "unknown", "occurred_on": row["occurrence"] or None,
            "attribution": row["attribution"], "summary": row["summary"], "evidence_ids": [ref],
            "duplicate_group": row["duplicate_group"] or None,
        }
        statements[statement["id"]] = statement
        for issue in filter(None, row["issues"].split(",")):
            observations.append({"id": f"{statement['id']}-{issue}", "statement_id": statement["id"],
                                 "issue_id": issue, "evidence_ids": [ref]})
    for row in read_tsv(root, "evidence_variants"):
        ref = add_evidence(row["document"], row["locator"], row["summary"], row["variant"])
        statements[row["statement"]]["evidence_ids"].append(ref)

    people, roles, assignments = {}, {}, []
    for row in read_tsv(root, "roles"):
        role_id = row["role"].lower().replace(" ", "-")
        roles.setdefault(role_id, {"id": role_id, "organization_id": "cjp", "title": row["role"]})
        person = people.setdefault(row["person"], {"id": row["person"], "name": row["name"],
                                                   "evidence_ids": []})
        ref = add_evidence(row["document"], row["locator"],
                           f"{row['name']} is publicly documented as {row['role']}.")
        person["evidence_ids"].append(ref)
        assignments.append({
            "id": f"a{len(assignments) + 1:03d}", "person_id": row["person"], "role_id": role_id,
            "valid_from": row["valid_from"] or None, "observed_on": row["observed_on"] or None,
            "evidence_ids": [ref],
        })

    relationships = []
    for row in read_tsv(root, "structures"):
        ref = add_evidence(row["document"], row["locator"], row["summary"])
        for actor in row["sources"].split(","):
            relationships.append({
                "id": f"r{len(relationships) + 1:03d}", "organization_id": "cjp",
                "source_person_id": actor, f"target_{row['target_type']}_id": row["target"],
                "relation": row["relation"], "occurred_on": row["occurred_on"], "evidence_ids": [ref],
            })
    events = [
        {"id": row["id"], "title": row["title"], "occurred_on": row["occurred_on"],
         "issue_ids": row["issues"].split(","),
         "evidence_ids": [add_evidence(row["document"], row["locator"], row["title"])]}
        for row in read_tsv(root, "events")
    ]
    organizations = [{"id": "cjp", "name": "Cockroach Janta Party", "founded_on": "2026-05-16"}]
    for key, name in [
        ("nwc", "National Working Committee"), ("jk", "Jammu and Kashmir Coordination Committee"),
        ("north", "North Zone"), ("west", "West Zone"),
    ]:
        organizations.append({"id": key, "name": name, "parent_id": "cjp"})
    return Corpus.model_validate({
        "cutoff": "2026-11-27", "organizations": organizations, "persons": list(people.values()),
        "roles": list(roles.values()), "role_assignments": assignments, "documents": list(documents.values()),
        "evidence": evidence, "statements": list(statements.values()), "issues": read_tsv(root, "issues"),
        "observations": observations, "relationships": relationships, "external_events": events,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--attempts", type=Path, help="Optional direct retrieval metadata JSONL.")
    args = parser.parse_args()
    attempts = {}
    if args.attempts:
        for line in args.attempts.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            attempts[row["id"]] = row
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, build(args.input, attempts).model_dump(mode="json", exclude_none=True))


if __name__ == "__main__":
    main()
