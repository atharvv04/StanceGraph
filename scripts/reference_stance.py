"""Evaluate binary polarity conditional on an Eder gold span and target claim."""

import argparse
from collections import Counter
from datetime import date
from importlib.metadata import version
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from import_reference import EDER_REVISION, eder_records
from stance_benchmarks_m2 import Example
from stance_nli_m3 import Encoder, HYPOTHESES, MAX_LENGTH, native_diagnostics
from stancegraph.cli import write_json
from stancegraph.reference import ReferenceCorpus


TEST_FROM = date(2003, 3, 17)
LABELS = ["opposition", "support"]


def lexical(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def shingle_set(text):
    words = lexical(text).split()
    return set(zip(words, words[1:], words[2:], words[3:]))


def split_annotations(corpus, passages):
    groups = [[], []]
    for row in corpus.records:
        if lexical(passages[row.id]):
            instance = Example(row.id, passages[row.id], corpus.claims[row.claim_id],
                               corpus.labels[row.native_label], str(row.day))
            groups[int(row.day >= TEST_FROM)].append(instance)
    train, test = groups
    exact = {lexical(row.text) for row in test}
    test_shingles = [shingle_set(row.text) for row in test]
    keep, excluded = [], Counter()
    for row in train:
        if lexical(row.text) in exact:
            excluded["exact"] += 1
            continue
        train_shingles = shingle_set(row.text)
        if len(train_shingles) >= 4 and any(
                len(train_shingles & other) / len(train_shingles | other) >= .88 for other in test_shingles):
            excluded["near"] += 1
            continue
        keep.append(row)
    return keep, test, dict(excluded)


def run(corpus, passages, model_dir, threads):
    train, test, excluded = split_annotations(corpus, passages)
    y_train, y_test = ([row.label for row in rows] for rows in (train, test))
    majority = np.array([float(label == Counter(y_train).most_common(1)[0][0]) for label in LABELS])
    result = {"majority": native_diagnostics(y_test, np.tile(majority, (len(test), 1)), LABELS)}
    encode = lambda rows: [f"{row.target} [PROPOSITION] {row.text}" for row in rows]
    model = LogisticRegression(max_iter=1500, random_state=211)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    started = perf_counter()
    model.fit(vec.fit_transform(encode(train)), y_train)
    fitted = perf_counter() - started
    started = perf_counter()
    tfidf = model.predict_proba(vec.transform(encode(test)))
    result["target_tfidf"] = {**native_diagnostics(y_test, tfidf, LABELS),
                             "fit_seconds": fitted, "test_seconds": perf_counter()-started}
    nli = Encoder(model_dir, "deberta-xsmall", threads)
    features, train_seconds = nli.features(train, 16)
    target, test_seconds = nli.features(test, 16)
    directional = target[:, (0, 3)]
    zero_shot = directional / directional.sum(axis=1, keepdims=True)
    result["nli_directional_rule"] = native_diagnostics(y_test, zero_shot, LABELS)
    model.fit(features, y_train)
    result["nli_train_fitted_binary_head"] = native_diagnostics(y_test, model.predict_proba(target), LABELS)
    return {
        "data_kind": "published_human_span_conditioned_polarity",
        "dataset_id": corpus.dataset_id, "source_version": EDER_REVISION,
        "training_n": len(train), "test_n": len(test), "train_days": sorted({r.group for r in train}),
        "test_days": sorted({r.group for r in test}), "train_label_counts": dict(Counter(y_train)),
        "test_label_counts": dict(Counter(y_test)), "labels": LABELS, "train_rows_purged": excluded,
        "test_ids": [r.id for r in test], "train_ids": [r.id for r in train],
        "hypotheses": HYPOTHESES, "max_sequence": MAX_LENGTH, "threads": threads, "batch": 16,
        "classification_scope": "supplied human-selected passages and claims; binary direction only",
        "checkpoint": nli.receipt, "nli_training_inference_seconds": train_seconds,
        "nli_test_seconds": test_seconds, "versions": {
            key: version(key) for key in ("scikit-learn", "onnxruntime", "numpy", "tokenizers")},
        "results": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    corpus = ReferenceCorpus.model_validate_json(args.corpus.read_bytes())
    upstream, passages = eder_records(args.database)
    if corpus.records != upstream:
        raise ValueError("annotation source differs from the imported corpus")
    results = run(corpus, passages, args.model_dir, args.threads)
    write_json(args.output, results)
    print(results["training_n"], results["test_n"],
          {key: round(val["macro_f1"], 4) for key, val in results["results"].items()})


if __name__ == "__main__":
    main()
