"""Read public reference releases locally without publishing source text."""

import argparse
from collections import Counter
import csv
from datetime import date, datetime, UTC
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import tarfile
import zipfile

from stancegraph.cli import write_json
from stancegraph.reference import ReferenceCorpus, ReferenceRecord, ReferenceWindow, coverage


EDER = "https://github.com/franzeder/dna-example"
NUCLEAR = "https://doi.org/10.7910/DVN/IRZL21"
DEBATE = "https://zenodo.org/records/23207390"
HANSARD = "https://api.parliament.uk/historic-hansard/commons/2003/mar/18/iraq-1"
EDER_REVISION = "f0904d01835f0680b2ea1e3bcfb025a9a0d9f23e"


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def windows(boundaries):
    return [ReferenceWindow(id=start, start=date.fromisoformat(start), stop=date.fromisoformat(stop))
            for start, stop in zip(boundaries, boundaries[1:])]


def eder_readme(folder):
    with zipfile.ZipFile(folder / "eder.zip") as package:
        if package.comment.decode() != EDER_REVISION:
            raise ValueError("Eder release differs from the documented revision")
        return package.read("dna-example-main/README.md").decode()


def eder_records(path, *, legacy_dates=False):
    """Return native labels and, separately, local coded passages for classification."""
    statement_sql = """
        SELECT s.ID, d.ID, d.Title, d.Date, s.Start, s.Stop, s.Coder,
               p.Value, o.Value, c.Value, b.Value
        FROM STATEMENTS s JOIN DOCUMENTS d ON d.ID = s.DocumentId
        JOIN DATASHORTTEXT p ON p.StatementId = s.ID AND p.VariableId = 1
        JOIN DATASHORTTEXT o ON o.StatementId = s.ID AND o.VariableId = 2
        JOIN DATASHORTTEXT c ON c.StatementId = s.ID AND c.VariableId = 3
        JOIN DATABOOLEAN b ON b.StatementId = s.ID AND b.VariableId = 4
        JOIN STATEMENTTYPES t ON t.ID = s.StatementTypeId AND t.Label = 'DNA Statement'
        ORDER BY s.ID
    """
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        source = {key: text.encode("utf-16-le") for key, text in conn.execute("SELECT ID, Text FROM DOCUMENTS")}
        n = conn.execute("SELECT count(*) FROM STATEMENTS WHERE StatementTypeId=1").fetchone()[0]
        statements = conn.execute(statement_sql).fetchall()
    if n != len(statements):
        raise ValueError("incomplete or non-unique DNA statement variables")
    records, passages = [], {}
    for ident, doc, title, timestamp, start, stop, coder, actor, org, concept, label in statements:
        upstream = datetime.fromtimestamp(timestamp / 1000, UTC).date()
        title_day = date.fromisoformat(title[:10])
        corrected = not legacy_dates and doc == 12 and upstream != title_day
        if not legacy_dates and upstream != title_day and not corrected:
            raise ValueError(f"unreviewed date conflict in document {doc}")
        if not 0 <= start < stop <= len(source[doc]) // 2:
            raise ValueError(f"invalid Java UTF-16 range for statement {ident}")
        text = source[doc][start * 2:stop * 2].decode("utf-16-le")
        passages[str(ident)] = text
        records.append(ReferenceRecord(
            id=str(ident), actor_id=actor, actor_kind="person", claim_id=concept, document_id=str(doc),
            publisher="UK Parliament (Hansard)", day=title_day if corrected else upstream,
            date_semantics="debate_occurrence", upstream_day=upstream,
            date_correction_source=HANSARD if corrected else None, organization=org or None,
            native_label=str(label), coder_reference=str(coder),
            locator=f"DNA statement {ident}; document {doc}; UTF-16 [{start},{stop})",
            source_url=HANSARD if corrected else EDER,
            passage_sha256=sha256(text.encode()).hexdigest(),
        ))
    return records, passages


def eder_replication(records):
    """Replicate the published option-specific input counts in Eder's README."""
    counts = Counter(r.actor_id for r in records)
    concepts = {"01 - imminent", "22 - war", "23 - containment/deterrence", "24 - inspections"}
    specifications = [
        ("affiliation", 10, "document_id", None, None, 117, 20),
        ("congruence_2002", 6, "week", None, 2002, 60, 34),
        ("congruence_from_2003", 6, "week", 2003, None, 135, 46),
    ]
    result = []
    for name, min_count, duplicate_period, from_year, to_year, expected_count, expected_people in specifications:
        subset = [r for r in records if counts[r.actor_id] >= min_count and r.claim_id in concepts
                  and (from_year is None or r.day.year >= from_year)
                  and (to_year is None or r.day.year <= to_year)]
        by_period = {(r.actor_id, r.claim_id, r.native_label,
                      r.document_id if duplicate_period == "document_id" else tuple(r.day.isocalendar()[:2]))
                     for r in subset}
        people = len({key[0] for key in by_period})
        result.append({"analysis": name, "before_deduplication": len(subset),
                       "deduplicated_codes": len(by_period), "actors": people,
                       "concepts": len({key[1] for key in by_period}),
                       "published_codes": expected_count, "published_actors": expected_people,
                       "count_match": (len(by_period), people) == (expected_count, expected_people)})
    return result


def import_eder(folder, retrieved):
    path = folder / "dna_example_UKIraqWar2003.dna"
    readme = eder_readme(folder)
    with zipfile.ZipFile(folder / "eder.zip") as package:
        if package.read("dna-example-main/" + path.name) != path.read_bytes():
            raise ValueError("Eder database did not match the pinned archive")
    rows, passages = eder_records(path)
    definitions = {}
    codebook = re.sub(r"\n[ \t]{4,}(?=\S)", " ", readme)
    for line in codebook.splitlines():
        m = re.match(r"\s*-\s+(\d\d) - ([^(]+)\(i\.e\., (.+)\)\s*$", line)
        if m:
            number, alias, definition = m.groups()
            definitions[number] = definition.strip(" .")
    claims = {r.claim_id: definitions[r.claim_id[:2]] for r in rows}
    legacy, _ = eder_records(path, legacy_dates=True)
    replication = {"upstream_database_dates": eder_replication(legacy),
                   "reconciled_debate_dates": eder_replication(rows)}
    same_session_spans = {(r.actor_id, r.claim_id, r.day, r.native_label,
                           " ".join(passages[r.id].casefold().split())) for r in rows}
    replication["potential_repeated_exact_session_spans"] = len(rows) - len(same_session_spans)
    return ReferenceCorpus(
        dataset_id="eder-iraq-commons", source_url=EDER, source_version=EDER_REVISION,
        source_hashes={path.name: file_digest(path)}, retrieved_on=retrieved, language="en",
        license="MIT repository materials; consult Hansard reuse terms for underlying source text.",
        labels={"0": "opposition", "1": "support"}, claims=claims, records=rows,
        windows=windows(["2002-03-01", "2002-05-01", "2002-07-01", "2002-09-01",
                         "2002-11-01", "2003-01-01", "2003-03-01", "2003-05-01"]),
    ), replication


def import_nuclear(folder, retrieved):
    events_file = folder / "nuclear-events.csv"
    actors_file = folder / "nuclear-actors.csv"
    with actors_file.open(encoding="utf-8-sig", newline="") as handle:
        actor_roles = {r["actor"]: r for r in csv.DictReader(handle, delimiter=";")}
    # The release's attributes table contains this spelling for the same named actor.
    actor_roles["Ursula von der Leyen"] = actor_roles["Urslula von der Leyen"]
    with events_file.open(encoding="utf-8-sig", newline="") as handle:
        events = list(csv.DictReader(handle))
    rows = []
    for item in events:
        actor = actor_roles[item["speaker"]]
        if actor["formal_political_actor"] != "1":
            continue
        ident, title = item["SNO"], item["claim"]
        rows.append(ReferenceRecord(
            id=ident, actor_id=item["speaker"],
            actor_kind="person" if actor["individual"] == "1" else "organization",
            claim_id=title, day=date.fromisoformat(item["date"]), date_semantics="recorded_news_event_date",
            organization=item["organization"] or None, party_code=item["party"] or None,
            actor_category=item["actor_category"], native_label=item["weight"],
            locator=f"akw_netdata.rds SNO {ident}", source_url=NUCLEAR,
        ))
    result = ReferenceCorpus(
        dataset_id="german-nuclear-phaseout", source_url=NUCLEAR,
        source_version="Dataverse release v1.0; file 6439931",
        source_hashes={p.name: file_digest(p) for p in
                       (folder / "nuclear.rds", actors_file, events_file)},
        retrieved_on=retrieved, language="de", license="CC0-1.0 replication deposit.",
        labels={"-1": "opposition", "1": "support"}, records=rows,
        claims={row.claim_id: row.claim_id for row in rows},
        windows=windows(["2011-03-11", "2011-03-17", "2011-04-09", "2011-06-01", "2011-07-01"]),
    )
    positive = sum(r["weight"] == "1" for r in events)
    return result, {"replication_scope": "full deposited event table before the public-actor filter",
                    "codes": len(events), "support": positive, "support_share": positive / len(events),
                    "published_codes": 1164, "script_rounded_support_percent": 78,
                    "count_match": len(events) == 1164 and round(100 * positive / len(events)) == 78,
                    "excluded_nonformal_records": len(events) - len(rows),
                    "all_upstream_actors": len({r["speaker"] for r in events}),
                    "all_upstream_claims": len({r["claim"] for r in events})}


def audit_debate(folder):
    with tarfile.open(folder / "debatenet.tgz") as package:
        keysets = Counter()
        for member in package:
            if member.isfile() and member.name.endswith(".json") and "/._" not in member.name:
                item = json.load(package.extractfile(member))
                keysets[",".join(sorted(item))] += 1
    with zipfile.ZipFile(folder / "mardy.zip") as earlier:
        files = [f for f in earlier.namelist() if f.endswith(".json")]
        passages = [span for f in files for span in json.loads(earlier.read(f))["claims"]]
        revision = earlier.comment.decode()
    actor_tokens = {actor for span in passages for actor in span["actorvalues"]}
    date_keys = sorted({span["cdate"] for span in passages if re.fullmatch(r"\d{8}", span["cdate"])})
    return {
        "record_url": DEBATE, "archive_sha256": file_digest(folder / "debatenet.tgz"),
        "actual_json_keysets": dict(keysets), "reported_annotated_passages": 3442,
        "reported_claims": 4417, "earlier_documents": len(files), "earlier_passages": len(passages),
        "earlier_claim_category_assignments": sum(len(span["claims"]) for span in passages),
        "earlier_native_polarity": dict(Counter(span["cpos"] for span in passages)),
        "earlier_revision": revision, "earlier_unique_actor_tokens": len(actor_tokens),
        "earlier_actor_token_types": dict(Counter(
            token.split("_", 1)[0] if "_" in token else "unprefixed" for token in actor_tokens)),
        "earlier_distinct_coded_dates": len(date_keys), "earlier_min_coded_date": date_keys[0],
        "earlier_max_coded_date": date_keys[-1],
        "earlier_rows_with_non_date_code": sum(not re.fullmatch(r"\d{8}", s["cdate"]) for s in passages),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("incoming", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--retrieved-on", type=date.fromisoformat, required=True)
    parser.add_argument("--convert-rds", action="store_true", help="Requires optional rdata and xarray")
    args = parser.parse_args()
    if args.convert_rds:
        import rdata

        events = rdata.conversion.convert(rdata.parser.parse_file(args.incoming / "nuclear.rds"))
        events.to_csv(args.incoming / "nuclear-events.csv", index=False)
    for importer in (import_eder, import_nuclear):
        corpus, replica = importer(args.incoming, args.retrieved_on)
        write_json(args.output / corpus.dataset_id / "corpus.json", corpus.model_dump(mode="json"))
        write_json(args.output / corpus.dataset_id / "audit.json", coverage(corpus))
        write_json(args.output / corpus.dataset_id / "replication.json", replica)
    write_json(args.output / "debatenet_acquisition.json", audit_debate(args.incoming))


if __name__ == "__main__":
    main()
