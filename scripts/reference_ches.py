"""Bounded Dutch ParlaMint–CHES identity, date and proposition feasibility audit."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
from hashlib import file_digest
import io
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from stancegraph.cli import write_json


WAVES = {"2014": ("2013-12-01", "2014-12-01"),
         "2019": ("2019-01-01", "2020-01-01"),
         "2024": ("2023-10-10", "2024-10-10")}
DIMENSION = "immigrate_policy"
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"


def read_reference(folder):
    groups = {}
    for org in ET.parse(folder / "pm-org.xml").findall(".//{*}org"):
        names = {x.text for x in org.findall("{*}orgName") if x.get("full") == "abb"}
        ids = {x.get("key") for x in org.findall("{*}state") if x.get("type") == "CHES" and x.get("key")}
        if len(ids) == 1:
            for name in names:
                groups.setdefault(name, set()).update(ids)
    # Organization state elements contribute only keys. Their embedded scores are never inputs.
    parties = {name: next(iter(ids)) for name, ids in groups.items() if len(ids) == 1}
    with (folder / "pm-parties.tsv").open(encoding="utf-8-sig", newline="") as stream:
        crosswalk = [r for r in csv.DictReader(stream, delimiter="\t") if r["country"] == "NL"]
    with (folder / "ches.csv").open(encoding="utf-8-sig", newline="") as stream:
        expert_rows = [r for r in csv.DictReader(stream) if r["country"] == "10" and r["year"] in WAVES]
    outcomes = {(r["year"], r["party_id"]): r[DIMENSION] for r in expert_rows if r[DIMENSION]}
    if len(outcomes) != sum(bool(r[DIMENSION]) for r in expert_rows):
        raise ValueError("duplicate CHES party-wave keys")
    persons = {person.get(XML_ID) for person in ET.parse(folder / "pm-person.xml").findall(".//{*}person")}
    return parties, persons, crosswalk, expert_rows, outcomes


def audit_ches(folder):
    parties, persons, crosswalk, expert_rows, outcomes = read_reference(folder)
    counts = defaultdict(Counter)
    actors = defaultdict(set)
    grouped = defaultdict(Counter)
    exact_matches = defaultdict(set)
    annual = Counter()
    first, last = date.max.isoformat(), date.min.isoformat()
    target_topic = "Immigration"
    with ZipFile(folder / "pm-nl-metadata.zip") as package:
        with package.open("cda1055_dat_ParlaCAP-NL_speeches_no_text.tsv") as file:
            reader = csv.DictReader(io.TextIOWrapper(file, encoding="utf-8"), delimiter="\t")
            for row in reader:
                day = row["date"]
                first, last = min(first, day), max(last, day)
                annual[day[:4]] += 1
                for wave, (a, b) in WAVES.items():
                    if not a <= day < b:
                        continue
                    count = counts[wave]
                    count["all_turns"] += 1
                    if row["CAP_category"] != target_topic:
                        continue
                    count["topic_turns"] += 1
                    if row["speaker_MP"] != "MP" or row["speaker_role"] != "Regular":
                        continue
                    count["topic_regular_mp_turns"] += 1
                    if row["speaker_id"] not in persons:
                        count["speaker_missing_in_person_registry"] += 1
                        continue
                    count["topic_mp_turns_with_speaker_match"] += 1
                    party = parties.get(row["speaker_party"])
                    if not party:
                        count["unresolved_or_multivalued_group"] += 1
                        continue
                    count["topic_mp_turns_with_party_id"] += 1
                    if (wave, party) not in outcomes:
                        count["without_same_wave_expert_value"] += 1
                        continue
                    count["topic_mp_turns_with_party_and_expert_value"] += 1
                    grouped[wave][party] += 1
                    actors[wave].add(row["speaker_id"])
                    exact_matches[wave].add((party, row["speaker_party"]))
    mappable = {r["party_id"] for r in expert_rows if r["party_id"] in parties.values()}
    return {
        "data_kind": "expert_survey_reference_feasibility", "country": "Netherlands", "ches_country_code": 10,
        "survey_dimension": DIMENSION, "survey_scale": "0 liberal immigration policy to 10 restrictive policy",
        "eligible_speech": "Comparative Agendas immigration topic, regular turn by a named MP, explicit group",
        "pre_fieldwork_windows": WAVES, "speech_scope": {"first": first, "last": last, "turns": sum(annual.values()),
                                                        "turns_by_year": dict(sorted(annual.items()))},
        "people_in_reference_metadata": len(persons), "mapped_group_names": len(parties),
        "unique_coded_ches_parties": len(set(parties.values())),
        "published_crosswalk_nl_rows": len(crosswalk), "matched_metadata_party_ids": sorted(mappable),
        "waves": {wave: {"expert_parties": sum(r["year"] == wave for r in expert_rows),
                         "expert_nonmissing_dimension": sum(yr == wave for yr, _ in outcomes),
                         "parties_with_coded_speech_and_outcome": len(grouped[wave]),
                         "unique_matched_speakers": len(actors[wave]), "counts": dict(counts[wave]),
                         "speech_counts_by_party_id": dict(grouped[wave]),
                         "party_identifiers": sorted(exact_matches[wave])} for wave in WAVES},
        "party_pairs_with_matched_speech_in_adjacent_reference_waves": [
            {"first": a, "second": b, "n": len(grouped[a].keys() & grouped[b].keys())}
            for a, b in zip(WAVES, list(WAVES)[1:])],
        "validated_directional_speech_observations": 0, "organization_level_evaluation": None,
        "reason": "Speech topic tags show attention. Direction toward the CHES dimension and a second "
                  "aligned speech wave are not established by these inputs.",
        "sources": {
            "parlamint": "https://www.clarin.si/repository/xmlui/handle/11356/2004",
            "parlacap": "https://doi.org/10.23669/1ZTELP",
            "ches": "https://www.chesdata.eu/ches-europe/",
        },
        "sha256": {name: _digest(folder / name) for name in
                   ("pm-nl-metadata.zip", "pm-org.xml", "pm-person.xml", "pm-parties.tsv", "ches.csv")},
    }


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    write_json(opts.output, audit_ches(opts.inputs))
