"""Run CPU stance baselines in the published native label spaces."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import io
import json
from pathlib import Path
import re
from urllib.request import urlopen
from zipfile import ZipFile

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

from stancegraph.annotations import read_sheet
from stancegraph.cli import write_json
from stancegraph.inference import InferenceInput, NativeTextModel, benchmark_input

VAST_REVISION = "e7c4775182b184730f350995f8260579c9e066fe"
VAST_BASE = ("https://raw.githubusercontent.com/emilyallaway/zero-shot-stance/"
             f"{VAST_REVISION}/data/VAST/")
SEM_BASE = "https://alt.qcri.org/semeval2016/task6/data/uploads/"
VAST_NAMES = tuple(f"vast_{split}.csv" for split in ("train", "dev", "test"))
SEM_NAMES = ("semeval2016-task6-trainingdata.txt", "semeval2016-task6-testdata-gold.zip")
SEM_TEST = "SemEval2016-Task6-subtaskA-testdata-gold.txt"
LABELS = {"vast": ("CON", "PRO", "NEUTRAL"), "semeval": ("AGAINST", "FAVOR", "NONE")}
VECTORIZER = {"ngram_range": (1, 2), "min_df": 2, "sublinear_tf": True, "max_features": 30000}
LOGISTIC = {"C": 1.0, "solver": "lbfgs", "max_iter": 600}
PROBABILITY_CUTOFFS = (.34, .40, .50, .60, .70, .80, .90)


@dataclass(frozen=True)
class Example:
    id: str
    text: str
    target: str
    label: str
    group: str
    unseen: bool = False


def fetch(root):
    for dataset, base, names in (("vast", VAST_BASE, VAST_NAMES), ("semeval", SEM_BASE, SEM_NAMES)):
        directory = root / dataset
        directory.mkdir(parents=True, exist_ok=True)
        receipts = []
        for name in names:
            with urlopen(base + name, timeout=35) as response:
                payload = response.read(40_000_001)
            if len(payload) > 40_000_000:
                raise ValueError(f"published dataset response too large: {name}")
            (directory / name).write_bytes(payload)
            receipts.append({"name": name, "url": base + name, "bytes": len(payload),
                             "sha256": sha256(payload).hexdigest()})
        write_json(directory / "receipt.json", {
            "revision": VAST_REVISION if dataset == "vast" else None, "files": receipts,
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
        })


def verified(root):
    receipt = json.loads((root / "receipt.json").read_text(encoding="utf-8"))
    files = receipt["files"]
    if isinstance(files, dict):
        files = [{"name": name, **value} for name, value in files.items()]
    payloads = {}
    allowed = VAST_NAMES if root.name == "vast" else SEM_NAMES
    base = VAST_BASE if root.name == "vast" else SEM_BASE
    if len(files) != len(allowed):
        raise ValueError(f"incorrect source receipt set: {root}")
    for entry in files:
        name = entry["name"]
        if name not in allowed or entry["url"] != base + name:
            raise ValueError(f"unrecognized published benchmark source: {name}")
        payload = (root / name).read_bytes()
        if len(payload) != entry["bytes"] or sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError(f"checksum mismatch: {root / name}")
        payloads[name] = payload
    return payloads, files


def vast(payload):
    names = LABELS["vast"]
    return [Example(row["new_id"], row["post"], row["new_topic"], names[int(row["label"])],
                    row["arc_id"], row["seen?"] == "0")
            for row in csv.DictReader(io.StringIO(payload.decode("utf-8-sig")))]


def semeval(payload):
    try:
        decoded = payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        decoded = payload.decode("latin-1")
    return [Example(row["ID"], row["Tweet"], row["Target"], row["Stance"],
                    row["ID"])
            for row in csv.DictReader(io.StringIO(decoded), delimiter="\t", quoting=csv.QUOTE_NONE)]


def lexical_key(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def prepared(example, include_target):
    return benchmark_input(InferenceInput(
        text=example.text, target=example.target, text_kind="benchmark_text"
    ), include_target=include_target)


def evaluate(model, examples, labels, target, dataset):
    texts = [prepared(row, target) for row in examples]
    y_true = [row.label for row in examples]
    predicted = model.predict(texts)
    scores = model.predict_proba(texts).max(axis=1)
    selective = []
    for threshold in PROBABILITY_CUTOFFS:
        mask = scores >= threshold
        n = int(mask.sum())
        error = 1 - accuracy_score([y for y, keep in zip(y_true, mask) if keep], predicted[mask]) if n else None
        selective.append({"threshold": threshold, "coverage": n / len(y_true), "error": error, "n": n})
    metrics = {
        "n": len(y_true), "support": dict(Counter(y_true)),
        "accuracy": accuracy_score(y_true, predicted),
        "macro_f1": f1_score(y_true, predicted, labels=labels, average="macro", zero_division=0),
        "confusion": confusion_matrix(y_true, predicted, labels=labels).tolist(),
        "risk_coverage": selective,
    }
    if dataset == "semeval":
        metrics["official_favor_against_f1"] = f1_score(
            y_true, predicted, labels=labels[:2], average="macro", zero_division=0)
    return metrics


def model_factory(name):
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    return make_pipeline(TfidfVectorizer(**VECTORIZER), LogisticRegression(**LOGISTIC))


def compare_cjp(model, packet):
    _, rows = read_sheet(packet)
    predictions, expected, kinds = [], [], Counter()
    baseline = NativeTextModel(model, f"scikit-learn-{version('scikit-learn')}:semeval-tfidf-logistic",
                               "SemEval-2016-Task6-A")
    for row in rows.values():
        if row["rating"] not in {"-2", "-1", "1", "2"}:
            continue
        item = InferenceInput(text=row["statement_text"], target=row["target_proposition"],
                              text_kind="researcher_summary" if row["text_kind"].startswith("researcher")
                              else "verbatim", attribution="confirmed")
        # The frozen packet mixes summaries and excerpts and does not identify each input's language.
        predictions.append(baseline.predict(item))
        expected.append("FAVOR" if int(row["rating"]) > 0 else "AGAINST")
        kinds[item.text_kind] += 1
    predicted = [item.native_label for item in predictions]
    scores = [item.score for item in predictions]
    signed = [i for i, label in enumerate(predicted) if label != "NONE"]
    return {
        "label_origin": "ai", "interpretation": "exploratory directional agreement with AI labels",
        "n": len(expected), "input_kinds": dict(kinds),
        "predicted_none": len(expected) - len(signed), "directional_coverage": len(signed) / len(expected),
        "directional_agreement_among_signed": (
            sum(predicted[i] == expected[i] for i in signed) / len(signed) if signed else None),
        "agreement_all_pairs": accuracy_score(expected, predicted),
        "raw_score_above_0_70": sum(score >= .70 for score in scores),
        "confusion_against_favor_none": confusion_matrix(expected, predicted, labels=LABELS["semeval"]).tolist(),
    }


def run(root, cjp):
    datasets = {}
    cjp_result = None
    for dataset, labels in LABELS.items():
        payloads, receipts = verified(root / dataset)
        if dataset == "vast":
            train, dev, test = (vast(payloads[name]) for name in VAST_NAMES)
        else:
            train = semeval(payloads[SEM_NAMES[0]])
            with ZipFile(io.BytesIO(payloads[SEM_NAMES[1]])) as archive:
                test = semeval(archive.read(SEM_TEST))
            dev = []
        group_holdout = {row.group for row in dev + test}
        lexical_holdout = {lexical_key(row.text) for row in dev + test}
        kept = [row for row in train if row.group not in group_holdout
                and lexical_key(row.text) not in lexical_holdout]
        dev_lexical = {lexical_key(row.text) for row in dev}
        results = {}
        for name in ("majority", "text_tfidf_logistic", "target_tfidf_logistic"):
            include_target = name == "target_tfidf_logistic"
            model = model_factory(name)
            model.fit([prepared(row, include_target) for row in kept], [row.label for row in kept])
            splits = {"test": test}
            if dev:
                splits.update(development=dev, test_author_marked_unseen=[row for row in test if row.unseen])
            results[name] = {
                split: evaluate(model, examples, labels, include_target, dataset)
                for split, examples in splits.items()
            }
            if dataset == "semeval" and include_target and cjp:
                cjp_result = compare_cjp(model, cjp)
        datasets[dataset] = {
            "native_label_order": labels, "receipts": receipts, "train_original": len(train),
            "train_used": len(kept), "excluded_train_source_id": sum(row.group in group_holdout for row in train),
            "excluded_train_exact_normalized_text": sum(lexical_key(row.text) in lexical_holdout for row in train),
            "dev_test_exact_normalized_text_overlap": sum(lexical_key(row.text) in dev_lexical for row in test),
            "models": results,
        }
    return {
        "schema_version": "1", "validation": "published_human_labels_native_static_stance",
        "packages": {name: version(name) for name in ("scikit-learn", "numpy", "scipy")},
        "settings": {"tfidf": VECTORIZER, "logistic_regression": LOGISTIC,
                     "score_semantics": "uncalibrated maximum logistic probability",
                     "target_text": "target [target_end] statement; benchmark context empty",
                     "fit": "official train after source-ID/exact-text leakage audit; no test tuning"},
        "datasets": datasets, "cjp_transfer": cjp_result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--cjp", type=Path)
    args = parser.parse_args()
    if args.fetch:
        fetch(args.root)
    write_json(args.output, run(args.root, args.cjp))


if __name__ == "__main__":
    main()
