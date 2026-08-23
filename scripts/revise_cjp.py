"""Build a CJP revision from a frozen corpus and locally reviewed additions."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from stancegraph.cli import read_discovery, write_json
from stancegraph.corpus import Corpus


def from_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def canonical_url(url):
    return url.rstrip("/")


def build(baseline, combined, curated, candidates, attempts):
    data = baseline.model_dump(mode="json")
    docs = {row["id"]: row for row in data["documents"]}
    base_urls = {canonical_url(row["url"]): row["id"] for row in combined}
    attempt_ids = set(attempts)
    if attempt_ids != {row["id"] for row in candidates} or attempt_ids != set(curated["screen"]):
        raise ValueError("every targeted candidate must have one receipt and one review decision")
    screened = []
    for row in candidates:
        key, url = row["id"], row["url"]
        receipt = attempts[key]
        if receipt["url"] != url:
            raise ValueError(f"receipt URL mismatch for {key}")
        screen = dict(curated["screen"][key])
        status = screen.pop("status")
        retrieval = screen.pop("retrieval")
        note = screen.pop("note")
        existing = base_urls.get(canonical_url(url))
        if bool(existing) != (status == "duplicate_baseline_url"):
            raise ValueError(f"baseline URL duplicate classification mismatch for {key}")
        ledger = {"id": key, "url": url, "status": status, "retrieval": retrieval, "review_note": note}
        screened.append({**ledger, "duplicates_id": existing})
        if existing:
            continue
        combined.append(ledger)
        if status != "processed":
            continue
        if retrieval == "http" and (receipt["status"] != "retrieved" or not receipt.get("body_sha256")):
            raise ValueError(f"direct source has no body receipt {key}")
        doc = {
            **screen, "id": key, "url": url, "title": row["discovered_title"],
            "access_method": retrieval,
            "retrieved_at": receipt["retrieved_at"] if retrieval == "http" else curated["reviewed_at"],
            "body_sha256": receipt.get("body_sha256") if retrieval == "http" else None,
        }
        docs[key] = doc
        data["documents"].append(doc)

    def evidence(evidence_id, document, locator, summary, variant="primary"):
        data["evidence"].append({
            "id": evidence_id, "document_id": document, "locator": locator, "evidence_summary": summary,
            "available_on": docs[document]["available_on"], "variant": variant,
        })
        return evidence_id

    statements = {row["id"]: row for row in data["statements"]}
    for key, revision in curated.get("statement_revisions", {}).items():
        if set(revision) - {"uncertain_speaker", "summary"}:
            raise ValueError(f"unsupported revision fields for {key}")
        statements[key].update(revision)
    for entry in curated["statements"]:
        key, person, document, day, kind, issues, locator, summary = entry
        ref = evidence(f"m1-{key}", document, locator, summary)
        data["statements"].append({
            "id": key, "organization_id": "cjp", "person_id": None if person == "org" else person,
            "organization_voice": person == "org", "occurred_on": day,
            "attribution": kind, "summary": summary, "evidence_ids": [ref],
        })
        for issue in issues:
            data["observations"].append({
                "id": f"{key}-{issue}", "statement_id": key, "issue_id": issue, "evidence_ids": [ref],
            })
    for key, document, variant, locator, summary in curated["additional_evidence"]:
        identifier = f"m1-{key}-{document}"
        ref = evidence(identifier, document, locator, summary, variant)
        statements[key]["evidence_ids"].append(ref)

    roles = {row["id"]: row for row in data["role_assignments"]}
    for key, day, document, locator, summary in curated["role_ends"]:
        ref = evidence(f"m1-{key}-end", document, locator, summary)
        roles[key].update(valid_until=day, end_evidence_ids=[ref])

    for key, source, target, relation, day, document, locator, summary in curated["relationships"]:
        ref = evidence(f"m1-{key}", document, locator, summary)
        data["relationships"].append({
            "id": key, "organization_id": "cjp", "source_person_id": source,
            "target_person_id": target, "relation": relation, "occurred_on": day, "evidence_ids": [ref],
        })
    return Corpus.model_validate(data), screened


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline_corpus", "baseline_ledger", "curation", "discovery", "attempts", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    baseline = Corpus.model_validate_json(args.baseline_corpus.read_bytes())
    ledger = read_discovery(args.baseline_ledger, baseline)
    curated = json.loads(args.curation.read_text(encoding="utf-8-sig"))
    attempts = [json.loads(line) for line in args.attempts.read_text(encoding="utf-8").splitlines()]
    if len(attempts) != len({row["id"] for row in attempts}):
        raise ValueError("duplicate collection receipts")
    corpus, screened = build(baseline, ledger, curated, from_tsv(args.discovery),
                             {row["id"]: row for row in attempts})
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "corpus.json", corpus.model_dump(mode="json", exclude_none=True))
    write_json(args.output / "targeted_review.json", screened)
    with (args.output / "source_review.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("id", "url", "status", "retrieval", "review_note"),
                                delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ledger)
    write_json(args.output / "version.json", {
        "version": curated["version"], "parent": "cjp-m0",
        "inputs_sha256": {name: sha256(getattr(args, name).read_bytes()).hexdigest() for name in
                          ("baseline_corpus", "baseline_ledger", "curation", "discovery", "attempts")},
    })


if __name__ == "__main__":
    main()
