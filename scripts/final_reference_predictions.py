"""Recreate Eder classifier scores with separate training, calibration and test periods."""

import argparse
from collections import Counter
from datetime import date
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from import_reference import eder_records
from reference_stance import lexical, shingle_set
from stance_benchmarks_m2 import Example
from stance_nli_m3 import Encoder, HYPOTHESES, MAX_LENGTH, native_diagnostics
from stancegraph.cli import write_json
from stancegraph.reference import ReferenceCorpus


LABELS = ["opposition", "support"]
CALIBRATION_START = date(2003, 1, 1)
TEST_START = date(2003, 3, 1)


def purge(earlier, later):
    duplicate = Counter()
    exact = {lexical(row.text) for row in later}
    shingles = [shingle_set(row.text) for row in later]
    kept = []
    for row in earlier:
        if lexical(row.text) in exact:
            duplicate["normalized_exact"] += 1
            continue
        local = shingle_set(row.text)
        if len(local) >= 4 and any(len(local & other)/len(local | other) >= .88 for other in shingles):
            duplicate["near_shingles"] += 1
            continue
        kept.append(row)
    return kept, dict(duplicate)


def run(corpus, passages, model_root, threads):
    train, calibration, test = [], [], []
    for r in corpus.records:
        if not lexical(passages[r.id]):
            continue
        example = Example(r.id, passages[r.id], corpus.claims[r.claim_id],
                          corpus.labels[r.native_label], r.day.isoformat())
        (test if r.day >= TEST_START else calibration if r.day >= CALIBRATION_START else train).append(example)
    calibration, cal_purge = purge(calibration, test)
    train, train_purge = purge(train, calibration + test)
    training_labels = [r.label for r in train]
    model = LogisticRegression(max_iter=1500, random_state=211)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    encode = lambda items: [f"{r.target} [PROPOSITION] {r.text}" for r in items]
    model.fit(vectorizer.fit_transform(encode(train)), training_labels)
    started = perf_counter()
    tfidf = [model.predict_proba(vectorizer.transform(encode(items))) for items in (calibration, test)]
    tfidf_seconds = perf_counter()-started
    encoder = Encoder(model_root, "deberta-xsmall", threads)
    train_nli, train_seconds = encoder.features(train, 16)
    model.fit(train_nli, training_labels)
    x, cal_seconds = encoder.features(calibration, 16)
    y, test_seconds = encoder.features(test, 16)
    nli = [model.predict_proba(z) for z in (x, y)]
    return {
        "data_kind": "actual_model_predictions_on_published_human_spans", "dataset_id": corpus.dataset_id,
        "labels": LABELS, "calibration_start": CALIBRATION_START.isoformat(), "test_start": TEST_START.isoformat(),
        "counts": [len(train), len(calibration), len(test)], "held_out_independent_study": False,
        "purged": {"train": train_purge, "calibration": cal_purge},
        "predictions": {
            name: {phase: {r.id: p.tolist() for r, p in zip(rows, scores)}
                   for phase, rows, scores in zip(("calibration", "test"), (calibration, test), model_scores)}
            for name, model_scores in (("tfidf", tfidf), ("deberta", nli))},
        "test_diagnostics": {
            name: native_diagnostics([r.label for r in test], scores[1], LABELS)
            for name, scores in (("tfidf", tfidf), ("deberta", nli))},
        "hypotheses": HYPOTHESES, "max_sequence": MAX_LENGTH, "checkpoint": encoder.receipt, "threads": threads,
        "packages": {p: version(p) for p in ("numpy", "scikit-learn", "tokenizers", "onnxruntime")},
        "seconds": {"nli_train": train_seconds, "nli_calibration": cal_seconds,
                    "nli_test": test_seconds, "tfidf_calibration_and_test": tfidf_seconds},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    corpus = ReferenceCorpus.model_validate_json(args.corpus.read_bytes())
    original, spans = eder_records(args.database)
    if original != corpus.records:
        raise ValueError("Eder source differs from the reference corpus")
    out = run(corpus, spans, args.model_dir, args.threads)
    write_json(args.output, out)
    print(out["counts"], {k: round(v["macro_f1"], 4) for k, v in out["test_diagnostics"].items()})
