"""Collect and join a bounded, unlabelled UK Commons pilot using public records."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import sha256
from html import unescape
from itertools import combinations
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen
from xml.etree import ElementTree


API = {
    "debate": "https://hansard-api.parliament.uk/debates/debate/{}.json",
    "division": "https://commonsvotes-api.parliament.uk/data/division/{}.json",
    "biography": "https://members-api.parliament.uk/api/Members/{}/Biography",
    "committee": "https://committees-api.parliament.uk/api/Committees/{}/Members?Take=100",
    "bill": "https://bills-api.parliament.uk/api/v1/Bills/{}",
    "parlamint": "https://raw.githubusercontent.com/clarin-eric/ParlaMint/v4.1/Samples/ParlaMint-GB/{}",
}


def fetch(job, root, offline, retry_timeouts=False, fetch_missing=False):
    key, url = job
    raw = root / f"{key}.raw"
    meta = root / f"{key}.json"
    if offline and (meta.exists() or not fetch_missing):
        receipt = json.loads(meta.read_text(encoding="utf-8"))
        if receipt["url"] != url:
            raise ValueError(f"source URL changed for {key}")
        if receipt["status"] != "retrieved":
            if retry_timeouts and "timed out" in receipt.get("error", "").lower():
                original = root / f"{key}.initial.json"
                if not original.exists():
                    original.write_bytes(meta.read_bytes())
                    return fetch(job, root, offline=False)
            return key, None
        body = raw.read_bytes()
        if sha256(body).hexdigest() != receipt["sha256"]:
            raise ValueError(f"source checksum changed for {key}")
        return key, body
    receipt = {"id": key, "url": url}
    try:
        request = Request(url, headers={"User-Agent": "StanceGraph research pilot/0.2"})
        with urlopen(request, timeout=15) as response:
            body = response.read(8_000_001)
        if len(body) > 8_000_000:
            raise ValueError("response exceeded bounded retrieval size")
        raw.write_bytes(body)
        receipt.update(status="retrieved", sha256=sha256(body).hexdigest(), bytes=len(body))
    except (OSError, ValueError) as exc:
        receipt.update(status="unavailable", error=str(exc))
        body = None
    receipt["retrieved_at"] = datetime.now(timezone.utc).isoformat()
    meta.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return key, body


def fetch_all(jobs, root, offline, retry_timeouts=False, fetch_missing=False):
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(lambda job: fetch(job, root, offline, retry_timeouts, fetch_missing), jobs.items()))


def text_of(html):
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", html or "")).split())


def speech_turns(debate):
    info = debate["Overview"]
    day = info["Date"][:10]
    turns = []
    active = None
    for item in debate["Items"]:
        if item["ItemType"] == "Timestamp":
            continue
        if item["ItemType"] != "Contribution":
            active = None
            continue
        text = text_of(item.get("Value"))
        if item["MemberId"] and text:
            active = {
                "turn_id": str(item["ItemId"]), "speaker_id": int(item["MemberId"]),
                "speaker_name": item["AttributedTo"], "date": day,
                "debate_id": info["ExtId"], "turn_anchor": item.get("ExternalId"),
                "text": text, "procedural": "speaker" in (item["AttributedTo"] or "").lower(),
                "reiteration": bool(item.get("IsReiteration")),
            }
            turns.append(active)
        elif item["HRSTag"] in {"hs_Para", "hs_brev"} and active:
            # Stop before unassigned motions rather than attribute them to the previous MP.
            if text.startswith(("Question put", "Question accordingly", "Amendment proposed")):
                active = None
            elif text:
                active["text"] += "\n" + text
        elif item["HRSTag"] != "hs_ColumnNumber":
            active = None
    return turns


def covers(row, day):
    start, end = row.get("startDate"), row.get("endDate")
    return bool(start and start[:10] <= day and (not end or day < end[:10]))


def parlamint_crosswalk(raw):
    if raw is None:
        return {}
    ns = {"t": "http://www.tei-c.org/ns/1.0"}
    refs = defaultdict(set)
    for person in ElementTree.fromstring(raw).findall(".//t:person", ns):
        for ident in person.findall("t:idno", ns):
            match = re.search(r"members\.parliament\.uk/member/(\d+)", ident.text or "")
            if match:
                refs[int(match[1])].add(person.attrib["{http://www.w3.org/XML/1998/namespace}id"])
    return {key: sorted(names) for key, names in refs.items()}


def write_csv(path, rows, fields=None):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(config, out, offline, retry_timeouts=False, fetch_missing=False):
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "raw"
    raw.mkdir(exist_ok=True)
    jobs = {
        **{f"debate-{row['id']}": API["debate"].format(row["id"]) for row in config["debates"]},
        **{f"division-{row['id']}": API["division"].format(row["id"]) for row in config["divisions"]},
        "committee": API["committee"].format(config["committee_id"]),
        "bill": API["bill"].format(config["bill_id"]),
        "parlamint-persons": API["parlamint"].format("ParlaMint-GB-listPerson.xml"),
        "parlamint-sample": API["parlamint"].format(config["parlamint_sample"]),
    }
    bodies = fetch_all(jobs, raw, offline, retry_timeouts, fetch_missing)
    crosswalk = parlamint_crosswalk(bodies["parlamint-persons"])
    sample_raw = bodies["parlamint-sample"]
    sample_speakers = {row["Speaker_ID"] for row in csv.DictReader(
        sample_raw.decode("utf-8-sig").splitlines(), delimiter="\t"
    )} if sample_raw else set()
    debate_by_day, all_turns = {}, []
    for row in config["debates"]:
        debate = json.loads(bodies[f"debate-{row['id']}"])
        if debate["Overview"]["Date"][:10] != row["date"]:
            raise ValueError("Hansard sitting date mismatch")
        debate_by_day[row["date"]] = debate
        all_turns.extend(speech_turns(debate))

    pattern = re.compile(config["keyword_regex"], re.IGNORECASE)
    turns = [turn for turn in all_turns if not turn["procedural"] and not turn["reiteration"]
             and pattern.search(turn["text"])]
    members = sorted({turn["speaker_id"] for turn in turns})
    if len(members) > config["max_biographies"]:
        raise ValueError("candidate cohort exceeds the bounded biography budget")
    biographies = fetch_all({str(key): API["biography"].format(key) for key in members}, raw,
                            offline, retry_timeouts, fetch_missing)
    biogs = {int(key): json.loads(body)["value"] for key, body in biographies.items() if body}
    intervals = []
    roles = ("partyAffiliations", "houseMemberships", "governmentPosts", "oppositionPosts", "otherPosts")
    for key, biog in sorted(biogs.items()):
        for kind in roles:
            for item in biog.get(kind, []):
                if any(covers(item, day) for day in debate_by_day):
                    intervals.append({
                        "speaker_id": key, "kind": kind, "title": item["name"], "source_role_id": item["id"],
                        "valid_from": item["startDate"][:10], "valid_until": (item.get("endDate") or "")[:10],
                        "source_url": API["biography"].format(key), "historical_available_on": "",
                    })

    membership = json.loads(bodies["committee"])
    if membership["totalResults"] != len(membership["items"]):
        raise ValueError("committee API results exceed one bounded page")
    committee_rows = []
    unmapped_memberships = 0
    for item in membership["items"]:
        key = (item.get("memberInfo") or {}).get("mnisId")
        for period in item["roles"]:
            if any(covers(period, day) for day in debate_by_day):
                if not key:
                    unmapped_memberships += 1
                    continue
                committee_rows.append({
                    "speaker_id": key, "committee_id": config["committee_id"],
                    "role": period["role"]["name"], "valid_from": period["startDate"][:10],
                    "valid_until": (period.get("endDate") or "")[:10],
                    "source_url": jobs["committee"], "historical_available_on": "",
                })

    coverage = defaultdict(Counter)
    speech_rows = []
    proposition_hits = defaultdict(list)
    screens = {row["id"]: [re.compile(regex, re.I) for regex in row["requirements"]]
               for row in config.get("proposition_screens", [])}
    for turn in turns:
        member, day = turn["speaker_id"], turn["date"]
        biog = biogs.get(member, {})
        parties = sorted({item["name"] for item in biog.get("partyAffiliations", []) if covers(item, day)})
        houses = {item["name"] for item in biog.get("houseMemberships", []) if covers(item, day)}
        post_titles = sorted({item["name"] for slot in ("governmentPosts", "oppositionPosts", "otherPosts")
                              for item in biog.get(slot, []) if covers(item, day)})
        committees = [item for item in committee_rows if item["speaker_id"] == member
                      and item["valid_from"] <= day and
                      (not item["valid_until"] or day < item["valid_until"])]
        matches = crosswalk.get(member, [])
        signal = pattern.search(turn["text"])
        proposition_ids = [
            key for key, requirements in screens.items()
            if all(requirement.search(turn["text"]) for requirement in requirements)
        ]
        for key in proposition_ids:
            proposition_hits[key].append((member, day))
        day_count = coverage[day]
        day_count["candidate_turns"] += 1
        day_count["single_party"] += len(parties) == 1
        day_count["commons_role"] += "Commons" in houses
        day_count["committee_member_turns"] += bool(committees)
        speech_rows.append({
            "turn_id": turn["turn_id"], "speaker_id": member, "speaker_name": turn["speaker_name"],
            "date": day, "party": parties[0] if len(parties) == 1 else "",
            "party_match_count": len(parties), "in_commons_term": "Commons" in houses,
            "historical_posts": " | ".join(post_titles),
            "committee_roles": " | ".join(sorted({row["role"] for row in committees})),
            "parlamint_ids": " | ".join(matches),
            "matched_term": signal.group(0),
            "proposition_screen": " | ".join(proposition_ids),
            "short_source_excerpt": turn["text"][max(0, signal.start() - 65):signal.end() + 90],
            "hansard_url": f"https://hansard.parliament.uk/Commons/{day}/debates/{turn['debate_id']}"
                           + (f"#{turn['turn_anchor']}" if turn["turn_anchor"] else ""),
        })

    votes, divisions = [], []
    for expected in config["divisions"]:
        payload = bodies[f"division-{expected['id']}"]
        if payload is None:
            continue
        division = json.loads(payload)
        day = division["Date"][:10]
        number = division["Number"]
        hansard_numbers = {int(row["Value"].split("|")[0]) for row in debate_by_day[day]["Items"]
                           if row["ItemType"] == "Division"}
        expected_identity = (expected["id"], expected["date"], expected["number"])
        if (division["DivisionId"], day, number) != expected_identity or number not in hansard_numbers:
            raise ValueError("division IDs, sittings and numbers do not agree")
        party_counts = defaultdict(Counter)
        for side in ("Ayes", "Noes", "AyeTellers", "NoTellers"):
            for voter in division.get(side) or []:
                if not voter.get("MemberId"):
                    continue
                # Tellers retain their own category and are excluded from party Aye/No counts.
                party_counts[voter["Party"]][side] += 1
                votes.append({"division_id": expected["id"], "speaker_id": voter["MemberId"],
                              "date": day, "side": side, "recorded_party": voter["Party"]})
        divisions.append({
            **expected, "title": division["Title"], "published_update": division["PublicationUpdated"],
            "aye_count": division["AyeCount"], "no_count": division["NoCount"],
            "recorded_party_counts": dict(party_counts), "source_url": jobs[f"division-{expected['id']}"],
        })
    participant_days = {(row["speaker_id"], row["date"]) for row in speech_rows}
    ordinary_votes = [row for row in votes if row["side"] in {"Ayes", "Noes"}]
    speakers_by_day = {day: {row["speaker_id"] for row in speech_rows if row["date"] == day}
                      for day in debate_by_day}
    bill_data = json.loads(bodies["bill"]) if bodies["bill"] else {}
    stats = {
        "debate_turns": dict(Counter(row["date"] for row in all_turns)),
        "candidate_coverage_by_day": {day: {**count, "speakers": len(speakers_by_day[day])}
                                      for day, count in coverage.items()},
        "candidate_turns": len(speech_rows), "speakers": len(members),
        "speakers_both_dates": sorted(set.intersection(*speakers_by_day.values())),
        "speakers_two_or_more_dates": sorted(
            key for key, n in Counter(key for key, _ in participant_days).items() if n >= 2),
        "speaker_overlap_by_date_pair": {
            f"{a}/{b}": sorted(speakers_by_day[a] & speakers_by_day[b])
            for a, b in combinations(sorted(speakers_by_day), 2)
        },
        "proposition_screen": {
            key: {
                "lexical_candidates": len(proposition_hits[key]),
                "speakers_by_date": {day: sorted({member for member, date in proposition_hits[key] if date == day})
                                     for day in sorted(speakers_by_day)},
                "recurring_speakers": sorted(member for member, count in Counter(
                    member for member, _ in set(proposition_hits[key])).items() if count >= 2),
                "interpretation": "lexical screen only; requires manual proposition and stance review",
            } for key in screens
        },
        "missing_biographies": sorted(set(members) - biogs.keys()),
        "candidate_turns_unresolved_party": sum(row["party_match_count"] != 1 for row in speech_rows),
        "candidate_turns_without_commons_term": sum(not row["in_commons_term"] for row in speech_rows),
        "speaker_date_pairs": len(participant_days), "dated_party_or_role_intervals": len(intervals),
        "role_intervals_by_type": dict(Counter(row["kind"] for row in intervals)),
        "speakers_with_parlamint_id": sum(len(crosswalk.get(key, [])) == 1 for key in members),
        "ambiguous_parlamint_ids": sum(len(crosswalk.get(key, [])) > 1 for key in members),
        "parlamint_sample_distinct_speakers": len(sample_speakers),
        "parlamint_sample_overlap_with_candidate_speakers": sorted(
            sample_speakers & {alias for key in members for alias in crosswalk.get(key, [])}),
        "committee_source_entries": len(membership["items"]),
        "committee_intervals_overlapping_sittings": len(committee_rows),
        "committee_unmapped_intervals": unmapped_memberships,
        "candidate_speakers_with_overlapping_committee_history": len(
            set(members) & {item["speaker_id"] for item in committee_rows}),
        "committee_attached_speaker_dates": len({(row["speaker_id"], row["date"]) for row in speech_rows
                                                 if row["committee_roles"]}),
        "divisions_retrieved": len(divisions), "division_member_records": len(votes),
        "ordinary_member_votes": len(ordinary_votes),
        "speaker_date_pairs_with_ordinary_vote": len(participant_days & {
            (row["speaker_id"], row["date"]) for row in ordinary_votes}),
        "matched_ordinary_votes": sum((row["speaker_id"], row["date"]) in participant_days
                                      for row in ordinary_votes),
        "division_vote_join": {str(item["id"]): len({row["speaker_id"] for row in ordinary_votes
                                                    if row["division_id"] == item["id"]
                                                    and (row["speaker_id"], row["date"]) in participant_days})
                               for item in divisions},
        "bill_sponsors_listed_without_historical_start": len(bill_data.get("sponsors", [])),
        "division_issue_screen": {str(row["id"]): row["issue_relationship"] for row in divisions},
    }
    for path, rows in [("speech_candidates.csv", speech_rows), ("party_role_intervals.csv", intervals),
                       ("committee_memberships.csv", committee_rows), ("individual_votes.csv", votes)]:
        if rows:
            write_csv(out / path, rows)
    for path, value in [("divisions.json", divisions), ("audit.json", stats)]:
        (out / path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offline", action="store_true", help="verify and reuse the local source receipts")
    parser.add_argument("--fetch-missing", action="store_true",
                        help="retrieve only sources without receipts during an offline extension")
    parser.add_argument("--retry-timeouts", action="store_true", help="reuse receipts and retry each timeout once")
    args = parser.parse_args()
    if (args.retry_timeouts or args.fetch_missing) and not args.offline:
        parser.error("--retry-timeouts and --fetch-missing require --offline")
    run(json.loads(args.config.read_text(encoding="utf-8-sig")), args.output, args.offline,
        args.retry_timeouts, args.fetch_missing)
