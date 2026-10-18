"""Audit candidate European speech/questionnaire alignment without assigning labels."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from zipfile import ZipFile

from stancegraph.cli import write_json


SCREEN = {
    4: r"\basylum.seekers?.{0,100}\b(?:quota|proportion|distribut|relocat)|"
       r"\b(?:quota|proportion|distribut|relocat).{0,100}\basylum.seekers?",
    17: r"\b(?:strengthen|stronger|reinforce|common).{0,75}\b(?:defen[sc]e|security) policy",
}
WINDOWS = {"2014": ("2013-05-01", "2014-05-21"), "2019": ("2018-05-01", "2019-05-22")}


def group(value):
    return "EPP" if value == "PPE" else value


def run(root):
    with ZipFile(root / "eu2019.zip") as archive:
        questions = [json.loads(line) for line in archive.open("euandi_2019_questionnaire.jsonl")]
        parties = [json.loads(line) for line in archive.open("euandi_2019_parties.jsonl")]
    compatible = defaultdict(list)
    for party in parties:
        compatible[group(party["euro_party"])].append(f"{party['country_iso']}:{party['party_name']}")
    pattern = {item: re.compile(regex, re.I) for item, regex in SCREEN.items()}
    dates = Counter()
    speeches_by_group = Counter()
    hits = defaultdict(Counter)
    speakers = defaultdict(set)
    with ZipFile(root / "eu-speech.zip") as archive, archive.open("train.jsonl") as corpus:
        for line in corpus:
            row = json.loads(line)
            dates[row["year"]] += 1
            political_group = group(row["speaker_party"])
            speeches_by_group[political_group] += 1
            window = next((year for year, (first, last) in WINDOWS.items() if first <= row["date"] <= last), None)
            if window is None or political_group not in compatible or political_group in {"N/A", "NI"}:
                continue
            text = row["text"] if row["original_language"] == "en" else row.get("translated_text") or ""
            for item, rule in pattern.items():
                if rule.search(text):
                    key = (item, window)
                    hits[key][political_group] += 1
                    speakers[key].add(row["speaker_name"])
    return {
        "kind": "external_alignment_feasibility",
        "reference_2019": {"parties": len(parties), "country_count": len({r["country_iso"] for r in parties}),
                           "propositions": len(questions),
                           "native_answer_counts": dict(Counter(str(p["statement_4"]["answer"]) for p in parties)),
                           "mapped_group_cardinality": {key: len(value) for key, value in sorted(compatible.items())}},
        "speech_rows": sum(dates.values()), "speech_years": dict(sorted(dates.items())),
        "speech_group_counts": dict(speeches_by_group), "windows": WINDOWS,
        "documents_do_not_contain": ["national_party_id", "stable_parliament_member_id"],
        "proposition_screens": [
            {"questionnaire_statement_id": item, "window": year, "candidate_turns": sum(hits[item, year].values()),
             "named_speakers": len(speakers[item, year]), "by_eu_group": dict(hits[item, year]),
             "is_validated_proposition_match": False}
            for item in SCREEN for year in WINDOWS
        ],
        "three_wave_trend_file": {"availability": "repository access denied on verified canonical endpoint",
                                  "published_parties": 411, "published_countries": 28, "published_party_years": 768,
                                  "published_common_propositions": 15},
        "conclusion": "Speech metadata has supranational groups, while the reference labels national parties. "
                      "Lexical relatedness and one reference wave cannot establish independent transitions.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, run(args.source))
