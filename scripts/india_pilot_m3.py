"""Compare and curate a bounded, two-party Lok Sabha speech panel."""

import argparse
from collections import Counter, defaultdict
from datetime import date, datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

from bs4 import BeautifulSoup

from stancegraph.cli import write_json
from stancegraph.corpus import Corpus


ISSUES = {
    "exams": ("Public examination integrity",
              "India should enforce stronger safeguards against leaks and cheating in public entrance or recruitment examinations.",
              r"paper.{0,10}leak|question.{0,10}paper|unfair means|neet|पेपर\s*लीक|प्रश्.?नपत्र|अनुचित साधन|प्रवेश परीक्ष"),
    "representation": ("Women’s legislative representation",
                       "India should reserve at least one-third of elected Lok Sabha and state assembly seats for women.",
                       r"reserv.{0,100}women|women.{0,100}reserv|one.third|nari shakti|महिला.{0,60}आरक्षण|नारी शक्ति|एक तिहाई"),
    "electoral-rolls": ("Electoral-roll safeguards",
                        "Electoral-roll revisions in India should include transparent, verifiable safeguards that prevent wrongful exclusion of eligible voters.",
                        r"electoral rolls?|voters.? list|electors?.? list|\bspecial intensive revision\b|"
                        r"मतदाता.{0,15}सूची|निर्वाचक.{0,15}नामावली|गहन पुनरीक्षण"),
}
PARTIES = {"BJP": "Bharatiya Janata Party", "INC": "Indian National Congress"}
TITLE = re.compile(r"^(?:hon[.']*\s+|shri\s+|shrimati\s+|smt\.?\s+|dr\.?\s+|prof\.?\s+|"
                   r"ms\.?\s+|thiru\s+|sushri\s+|shrimat[iy]\s+|श्री\s+|श्रीमती\s+|सुश्री\s+|"
                   r"प्रो\s*\.?\s*|डॉ\s*\.?\s*|मा\s*\.?\s*)", re.I)
PROCEDURAL = re.compile(r"^(?:hon[.']*\s+(?:speaker|chair|deputy)|mr\.?\s+(?:speaker|chair)|"
                        r"माननीय\s+(?:सभापति|अध्.?यक्ष|उपाध्.?यक्ष)|speaker\s+pro\s+tem)", re.I)


def normalize(text):
    return " ".join(text.replace("\u200d", "").replace("\u200c", "").split())


def key(text):
    val = normalize(text).casefold()
    while True:
        shorter = TITLE.sub("", val, count=1)
        if val == shorter:
            break
        val = shorter
    return "".join(c for c in unicodedata.normalize("NFKC", val)
                   if unicodedata.category(c)[0] in "LMN")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_sources(directory, receipts):
    for name, receipt in receipts.items():
        if "sha256" in receipt:
            source = directory / f"{name}.raw"
            if sha256(source.read_bytes()).hexdigest() != receipt["sha256"]:
                raise ValueError(f"source checksum mismatch: {name}")


def roster_data(directory):
    parties, names, aliases = {}, {}, defaultdict(set)
    for term in (17, 18):
        for language in ("en", "hi"):
            source = read(directory / f"roster-{term}-{language}.raw")
            for row in source["membersDtoList"]:
                mp = row["mpsno"]
                first_last = row.get("mpFirstLastName") or ""
                if language == "en":
                    parties[term, mp] = row.get("partySname")
                    names[mp] = first_last
                aliases[term, mp].update(k for k in (
                    key(first_last), key(row.get("mpLastFirstName") or ""),
                    key(f"{row.get('firstName') or ''} {row.get('lastName') or ''}"),
                ) if len(k) >= 4)
    return parties, names, aliases


def paragraphs(body):
    # The official fragment may start with closing tags from its original document.
    soup = BeautifulSoup("<article>" + body + "</article>", "html.parser")
    return [normalize(p.get_text(" ", strip=True)) for p in soup.find_all("p")]


def pdf_transcript(path, specification, names, term):
    import pymupdf

    segments = []
    with pymupdf.open(path, filetype="pdf") as document:
        first, last = specification["included_pdf_pages"]
        for index in range(first - 1, last):
            page_lines = document[index].get_text().splitlines()[2:]
            boundary = re.compile(r"^\s*(?:SHRI(?:MATI)?|SUSHRI|DR\.|SMT\.|HON\.)\s+[A-Z][A-Z .'-]+")
            current = []
            paragraph = 0
            for line in page_lines:
                if not line.strip() or (current and boundary.match(line)):
                    if current:
                        paragraph += 1
                        segments.append((f"PDF page {index + 1}, text block {paragraph}", normalize(" ".join(current))))
                        current = []
                if line.strip():
                    current.append(line)
            if current:
                segments.append((f"PDF page {index + 1}, text block {paragraph + 1}", normalize(" ".join(current))))
    participants = [{"mpCode": mp, "mpName": names[mp]} for mp in specification["term_members"]]
    return {"debateDate": specification["date"], "mpPartDetailList": participants, "segments": segments}


def headline_match(heading, aliases):
    identities = set()
    names = [heading, *re.findall(r"\(([^)]+)\)", heading), heading.split("(", 1)[0]]
    for name in names:
        if key(name) in aliases:
            identities.update(aliases[key(name)])
    return next(iter(identities)) if len(identities) == 1 else None


def screen_debate(transcript, term, source, issues, parties, names, known_aliases):
    members = {x["mpCode"]: x["mpName"] for x in transcript["mpPartDetailList"] if x.get("mpCode")}
    aliases = defaultdict(set)
    for mp, name in members.items():
        for label in {key(name), *known_aliases[term, mp]}:
            if label:
                aliases[label].add(mp)
    day = datetime.strptime(transcript["debateDate"], "%d/%m/%Y").date().isoformat()
    grouped = defaultdict(list)
    tally = Counter()
    current = None
    speaker_heading = None
    speaker_heading_locator = None
    entries = transcript.get("segments")
    if entries is None:
        entries = [(f"Normalized paragraph {i}", line)
                   for i, line in enumerate(paragraphs(transcript["debateDesc"]), 1)]
    for number, (locator, line) in enumerate(entries, 1):
        line = re.sub(r"^\s*(?:\*m\d+\s*)+", "", line, flags=re.I)
        # PDF footnote/translation markers sometimes put a new speaker inside the same block.
        inline = re.search(r"[\uf02a*]\s*((?:SHRIMATI|SHRI|DR\.)\s+[A-Z][^:]{2,130}:)", line)
        if inline:
            line = line[inline.start(1):]
        heading, colon, body = line.partition(":")
        if colon and 3 < len(heading) < 280:
            found = headline_match(heading, aliases)
            if found is not None or TITLE.search(heading) or PROCEDURAL.search(heading) or "मंत्री (" in heading:
                current = found
                speaker_heading = heading
                speaker_heading_locator = locator
                tally["resolved_headings" if found is not None else "unresolved_or_procedural_headings"] += 1
                line = body.strip()
        if current is None or parties.get((term, current)) not in PARTIES or len(line) < 42:
            continue
        for issue in issues:
            match = re.search(ISSUES[issue][2], line, re.I)
            if match:
                group = grouped[current, issue]
                if not any(entry["text"] == line for entry in group):
                    group.append({"paragraph": number, "locator": locator, "text": line,
                                  "speaker_heading": speaker_heading, "speaker_heading_locator": speaker_heading_locator})
    result = [
        {"id": f"{source}:{mp}:{issue}", "source": source, "term": term, "occurred_on": day,
         "person_id": mp, "person": names.get(mp) or members[mp], "party": parties[term, mp],
         "issue": issue, "passages": matches}
        for (mp, issue), matches in sorted(grouped.items())
    ]
    roster_ids = {mp for member_term, mp in parties if member_term == term}
    return result, {"date": day, "participants": len(members), **tally,
                    "roster_join_failures": len(set(members) - roster_ids)}


def coverage(rows):
    parties = {}
    for party in PARTIES:
        values = [row for row in rows if row["party"] == party]
        people = defaultdict(set)
        actor_issue = defaultdict(set)
        for row in values:
            month = row["occurred_on"][:7]
            people[row["person_id"]].add(month)
            actor_issue[row["person_id"], row["issue"]].add(month)
        parties[party] = {
            "speaker_debate_propositions": len(values), "identified_speakers": len(people),
            "recurring_speakers": sum(len(s) > 1 for s in people.values()),
            "recurring_speaker_propositions": sum(len(s) > 1 for s in actor_issue.values()),
            "months": sorted({row["occurred_on"][:7] for row in values}),
            "by_issue": dict(Counter(row["issue"] for row in values)),
            "actor_issue_months": {f"{mp}:{issue}": sorted(s) for (mp, issue), s in sorted(actor_issue.items())},
        }
    return parties


def screen(root, config):
    directory = root / "sources"
    receipts = read(directory / "receipts.json")
    load_sources(directory, receipts)
    parties, names, aliases = roster_data(directory)
    found, checks = [], {}
    for source, issues in config["debates"].items():
        term = int(source.split("-")[1])
        path = directory / f"{source}.raw"
        if source in config.get("pdfs", {}):
            spec = {**config["pdfs"][source], "term_members": sorted(mp for t, mp in parties if t == term)}
            transcript = pdf_transcript(path, spec, names, term)
        else:
            transcript = read(path)
        segment, checks[source] = screen_debate(transcript, term, source, issues, parties, names, aliases)
        if "segments" in transcript:
            checks[source].pop("participants")
            checks[source]["name_lookup"] = "term roster; published section pages only"
        found.extend(segment)
    write_json(root / "candidates.json", found)
    write_json(root / "feasibility.json", {"scope": "named keyword candidates, no stance implied",
                                            "source_checks": checks, "party_coverage": coverage(found)})
    for party, count in coverage(found).items():
        print(party, {k: v for k, v in count.items() if k != "actor_issue_months"})


def build(root, config):
    receipt = read(root / "sources" / "receipts.json")
    load_sources(root / "sources", receipt)
    candidates = {row["id"]: row for row in read(root / "candidates.json")}
    decisions_path = root / "source_review.json"
    decisions = read(decisions_path)
    review_hash = sha256(decisions_path.read_bytes()).hexdigest()
    cutoff = date.fromisoformat(config["reviewed_on"])
    org = config["selected_party"].lower()
    corpus = {name: [] for name in Corpus.model_fields if name != "cutoff"}
    corpus["cutoff"] = cutoff
    corpus["organizations"] = [{"id": org, "name": PARTIES[org.upper()]}]
    corpus["issues"] = [{"id": f"in-{key}", "title": val[0], "proposition": val[1]} for key, val in ISSUES.items()]
    role_key = f"{org}-member-lok-sabha"
    corpus["roles"] = [{"id": role_key, "organization_id": org, "title": "Member of Lok Sabha"}]
    source_docs = {}
    persons = {}
    role_sightings = {}
    offices = {}
    reviewed_metadata = []
    for verdict in decisions:
        row = candidates[verdict["id"]]
        if row["party"].lower() != org:
            raise ValueError(f"review from a different party: {verdict['id']}")
        passage = next((p for p in row["passages"] if p["paragraph"] == verdict["paragraph"]), None)
        if (verdict.get("attribution") != "confirmed" or not passage or not passage["speaker_heading"]
                or not verdict["span"].strip()
                or verdict["span"] not in passage["text"]
                or not verdict["rationale"].strip()):
            raise ValueError(f"evidence span must be an exact normalized substring: {verdict['id']}")
        source = row["source"]
        roster = f"roster-{row['term']}-en"
        for ref in (source, roster):
            if ref in source_docs:
                continue
            item = receipt[ref]
            acquired = datetime.fromisoformat(item["captured_at"]).date()
            source_docs[ref] = {
                "id": ref, "url": item["url"], "title": ref.replace("-", " ").title(),
                "publisher": "Lok Sabha Secretariat", "language": "en" if ref == roster else "mul",
                "source_type": "public_record", "available_on": acquired, "retrieved_at": item["captured_at"],
                "access_method": "http", "body_sha256": item["sha256"],
            }
        person = f"ls-mp-{row['person_id']}"
        identifier = row["id"]
        evid, roster_id = f"passage-{identifier}", f"roster-{row['term']}-{person}"
        corpus["evidence"].append({
            "id": evid, "document_id": source, "locator": passage["locator"],
            "evidence_summary": verdict["span"], "available_on": source_docs[source]["available_on"],
        })
        if roster_id not in persons.setdefault(person, {"id": person, "name": row["person"], "evidence_ids": []})["evidence_ids"]:
            persons[person]["evidence_ids"].append(roster_id)
            corpus["evidence"].append({
                "id": roster_id, "document_id": roster, "locator": f"Lok Sabha {row['term']} member ID {row['person_id']}",
                "evidence_summary": f"Official roster lists this member for {row['party']}.",
                "available_on": source_docs[roster]["available_on"],
            })
        occurred = date.fromisoformat(row["occurred_on"])
        role_sightings.setdefault((person, occurred), (roster_id, evid))
        for office in config.get("office_cues", []):
            if office["cue"] in passage["speaker_heading"]:
                office_id = f"{org}-office-{office['id']}"
                offices[office_id] = office["title"]
                role_evidence = f"office-proof:{identifier}:{office_id}"
                corpus["evidence"].append({
                    "id": role_evidence, "document_id": source, "locator": passage["speaker_heading_locator"],
                    "evidence_summary": office["cue"], "available_on": source_docs[source]["available_on"],
                })
                role_sightings[person, occurred, office_id] = (role_evidence,)
        corpus["statements"].append({
            "id": identifier, "organization_id": org, "person_id": person, "occurred_on": occurred,
            "summary": verdict["summary"], "evidence_ids": [evid], "attribution": "direct_quotation",
        })
        corpus["observations"].append({
            "id": f"rating-{identifier}", "statement_id": identifier, "issue_id": f"in-{row['issue']}",
            "evidence_ids": [evid], "rating": verdict.get("rating"), "zero_subtype": verdict.get("zero_subtype"),
            "epsilon_reason": verdict.get("epsilon_reason"), "annotation_status": "ai", "available_on": cutoff,
            "review_id": f"phase-a-source-review:{review_hash[:16]}:{identifier}",
        })
        reviewed_metadata.append(row)
    corpus["roles"].extend({"id": r, "organization_id": org, "title": title} for r, title in offices.items())
    for sighting, evidence in sorted(role_sightings.items()):
        person, day, role = sighting if len(sighting) == 3 else (*sighting, role_key)
        corpus["role_assignments"].append({
            "id": f"{role}:{person}:{day}", "role_id": role, "person_id": person,
            "observed_on": day, "evidence_ids": list(evidence),
        })
    for person, profile in persons.items():
        for roster_ref in profile["evidence_ids"]:
            corpus["relationships"].append({
                "id": f"affiliation:{roster_ref}", "organization_id": org, "source_person_id": person,
                "target_organization_id": org, "relation": "party_affiliation", "evidence_ids": [roster_ref],
            })
    corpus["persons"] = list(persons.values())
    corpus["documents"] = list(source_docs.values())
    model = Corpus.model_validate(corpus)
    write_json(root / "corpus_ai.json", model.model_dump(mode="json"))
    write_json(root / "released_coverage.json", {
        "data_kind": "source_verified_ai_review", "records": len(model.observations),
        "coverage": coverage(reviewed_metadata), "rating_counts": dict(Counter(
            str(o.rating) if o.rating is not None else str(o.epsilon_reason) for o in model.observations)),
        "source_review_sha256": review_hash, "role_sightings": len(role_sightings),
        "roster_affiliations": len(model.relationships),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "build"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    config = read(args.directory / "config.json")
    {"screen": screen, "build": build}[args.stage](args.directory, config)
