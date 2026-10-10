"""Compare fresh Milestone 2 outputs and audit candidate duplicate crossovers."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import re
from io import BytesIO
from zipfile import ZipFile

from stance_benchmarks_m2 import (
    LABELS, VAST_NAMES, SEM_NAMES, SEM_TEST, evaluate, model_factory, prepared, vast, semeval, verified,
)
from stancegraph.cli import write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def normalized(text):
    text = re.sub(r"https?://\S+|@[\w]+|#semst\b", " ", text.casefold())
    return " ".join(re.findall(r"\w+", text))


def shingles(text):
    words = normalized(text).split()
    return {tuple(words[i:i+4]) for i in range(len(words) - 3)}


def overlap(a, b):
    indexed = defaultdict(list)
    groups = {row.group for row in b}
    right_docs = [shingles(row.text) for row in b]
    for i, doc in enumerate(right_docs):
        for shingle in doc:
            indexed[shingle].append(i)
    normalized_right = defaultdict(list)
    for right in b:
        normalized_right[normalized(right.text)].append(right.id)
    exact, similar, shared = [], [], []
    for row in a:
        if row.group in groups:
            shared.append(row.id)
        normal = normalized(row.text)
        if normal and normal in normalized_right:
            exact.append({"left": row.id, "right": normalized_right[normal]})
        doc = shingles(row.text)
        candidates = {i for gram in doc for i in indexed[gram]}
        for i in candidates:
            other = right_docs[i]
            if min(len(doc), len(other)) < 3 or min(len(doc), len(other)) / max(len(doc), len(other)) < .88:
                continue
            similarity = len(doc & other) / len(doc | other)
            if similarity >= .88 and normal != normalized(b[i].text):
                similar.append({"left": row.id, "right": b[i].id, "jaccard": similarity})
    return {"rows_left": len(a), "rows_right": len(b), "normalized_exact_candidates": exact,
            "cross_group_candidates": shared, "near_text_candidates": similar}


def benchmark_split_audit(root):
    payload, _ = verified(root / "vast")
    train, dev, test = (vast(payload[name]) for name in VAST_NAMES)
    output = {"vast_train_test": overlap(train, test), "vast_development_test": overlap(dev, test),
              "vast_train_development": overlap(train, dev)}
    payload, _ = verified(root / "semeval")
    with ZipFile(BytesIO(payload[SEM_NAMES[1]])) as archive:
        test = semeval(archive.read(SEM_TEST))
    output["semeval_original_train_test"] = overlap(semeval(payload[SEM_NAMES[0]]), test)
    return output


def crossover_ids(report):
    return ({row["left"] for row in report["normalized_exact_candidates"] + report["near_text_candidates"]}
            | set(report["cross_group_candidates"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("replayed_cjp", type=Path)
    parser.add_argument("replayed_benchmark", type=Path)
    parser.add_argument("benchmark_data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clean-baseline", type=Path)
    args = parser.parse_args()
    cases = {
        file.name: {
            "identical": file.read_bytes() == (args.results / "cjp" / file.name).read_bytes(),
            "sha256": sha256(file.read_bytes()).hexdigest(),
        }
        for file in args.replayed_cjp.glob("*.json")
    }
    benchmark_file = args.results / "stance_benchmarks.json"
    cases["stance_benchmarks.json"] = {
        "identical": read(benchmark_file) == read(args.replayed_benchmark),
        "sha256": sha256(args.replayed_benchmark.read_bytes()).hexdigest(),
    }
    checks = benchmark_split_audit(args.benchmark_data)
    write_json(args.output, {"results": cases, "split_checks": checks,
                             "translation_limit": "Published English datasets carry no aligned translation metadata; surface matching cannot certify semantic or translated independence."})
    print("Exact output matches:", sum(x["identical"] for x in cases.values()), "/", len(cases))
    for key, value in checks.items():
        print(key, {k: len(v) for k, v in value.items() if isinstance(v, list)})
    if args.clean_baseline:
        original = read(args.replayed_benchmark)
        payload, _ = verified(args.benchmark_data / "semeval")
        with ZipFile(BytesIO(payload[SEM_NAMES[1]])) as archive:
            test = semeval(archive.read(SEM_TEST))
        excluded = crossover_ids(checks["semeval_original_train_test"])
        train = [row for row in semeval(payload[SEM_NAMES[0]]) if row.id not in excluded]
        model = model_factory("target_tfidf_logistic")
        model.fit([prepared(row, True) for row in train], [row.label for row in train])
        run = original["datasets"]["semeval"]
        run["train_used"] = len(train)
        run["phase_a_excluded_training_ids"] = sorted(excluded)
        run["models"]["target_tfidf_logistic"]["test"] = evaluate(model, test, LABELS["semeval"], True, "semeval")
        original["phase_a_revision"] = "recalculated SemEval target TF-IDF result after stricter copy screening"
        write_json(args.clean_baseline, original)


if __name__ == "__main__":
    main()
