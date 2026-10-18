"""Check English–Hindi transfer on a grouped split of the published corpus."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from audit_m2_replay import crossover_ids, normalized, overlap
from stance_benchmarks_m2 import Example, LABELS
from stance_nli_m3 import Encoder, digest_file, native_diagnostics
from stancegraph.cli import write_json


TARGET = "the demonetisation of high-denomination Indian banknotes"
LABEL_ORDER = list(LABELS["semeval"])


def pairs(path):
    body = path.read_text(encoding="utf-8-sig")
    records = list(re.finditer(r"(?m)^(\d{16,20}|\d+\.\d+E\+\d+)[ \t]*$", body))
    parsed = {item[1]: body[item.end():records[i+1].start() if i + 1 < len(records) else len(body)].strip()
              for i, item in enumerate(records)}
    if not records or len(parsed) != len(records) or any(not value for value in parsed.values()):
        raise ValueError(f"missing or duplicate source ID/text in {path}")
    return parsed


def run(source, models, threads):
    text_file, label_file = (source / f"eh-{name}.raw" for name in ("texts", "labels"))
    texts, labels = pairs(text_file), pairs(label_file)
    if texts.keys() != labels.keys() or set(labels.values()) - set(LABEL_ORDER):
        raise ValueError("misjoined native source ID or label scheme")
    rows = [Example(key, text, TARGET, labels[key], normalized(text) or key)
            for key, text in sorted(texts.items()) if key.isdecimal()]
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=78109)
    train_ids, test_ids = next(split.split(rows, [row.label for row in rows], [row.group for row in rows]))
    train, test = ([rows[i] for i in idx] for idx in (train_ids, test_ids))
    assert not ({row.group for row in train} & {row.group for row in test})
    excluded = crossover_ids(overlap(train, test))
    train = [r for r in train if r.id not in excluded]
    train_labels, test_labels = ([row.label for row in group] for group in (train, test))
    tfidf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                          max_features=30000),
                          LogisticRegression(max_iter=600, C=1, solver="lbfgs"))
    tfidf.fit([row.text for row in train], train_labels)
    scores = tfidf.predict_proba([row.text for row in test])[:, [list(tfidf.classes_).index(label) for label in LABEL_ORDER]]
    output = {"word_tfidf": native_diagnostics(test_labels, scores, LABEL_ORDER)}
    dev = sorted(train, key=lambda x: sha256(f"codemix34:{x.id}".encode()).hexdigest())[:900]
    encoder = Encoder(models, "multilingual-minilm", threads)
    dev_features, dev_seconds = encoder.features(dev, 12)
    test_features, test_seconds = encoder.features(test, 12)
    head = LogisticRegression(C=3.0, max_iter=500, solver="lbfgs").fit(dev_features, [row.label for row in dev])
    position = [list(head.classes_).index(label) for label in LABEL_ORDER]
    output["multilingual_minilm"] = native_diagnostics(
        test_labels, head.predict_proba(test_features)[:, position], LABEL_ORDER)
    majority = Counter(train_labels).most_common(1)[0][0]
    majority_predict = np.zeros((len(test), len(LABEL_ORDER)))
    majority_predict[:, LABEL_ORDER.index(majority)] = 1.
    output["majority"] = native_diagnostics(test_labels, majority_predict, LABEL_ORDER)
    return {
        "data_kind": "published_human_static_stance_study_split",
        "source_sha256": {path.name: digest_file(path) for path in (text_file, label_file)},
        "split": "first fold of 5-fold stratified grouped split; normalized text groups; seed 78109",
        "rows": len(rows), "training_rows": len(train), "test_rows": len(test),
        "excluded_rounded_scientific_notation_ids": len(texts) - len(rows),
        "excluded_training_copy_candidates": sorted(excluded),
        "native_label_order": LABEL_ORDER, "development_ids": [row.id for row in dev],
        "test_ids": [row.id for row in test], "models": output,
        "inference_seconds": {"development": dev_seconds, "test": test_seconds},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    write_json(args.output, run(args.source, args.models, args.threads))
