"""Evaluate frozen NLI encoders with a development-only native stance mapping."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from tokenizers import Tokenizer

from audit_m2_replay import crossover_ids, overlap
from fetch_nli_m3 import MODELS
from stance_benchmarks_m2 import LABELS, SEM_NAMES, SEM_TEST, VAST_NAMES, lexical_key, semeval, vast, verified
from stancegraph.cli import write_json


HYPOTHESES = ("The author opposes {target}.", "The author supports {target}.")
MAX_LENGTH = 160
NATIVE_RANK_ORDER = ("entailment", "contradiction", "neutral")
SEM_LABEL_CALIBRATION_CAP = 900


def digest_file(path):
    with path.open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream, "sha256").hexdigest()


class Encoder:
    def __init__(self, root, name, threads):
        directory = root / name
        receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
        repo, revision, _ = MODELS[name]
        if (receipt["model"], receipt["revision"]) != (repo, revision):
            raise ValueError(f"unexpected model revision for {name}")
        files = {"config.json", "tokenizer.json", "model_quantized.onnx"}
        if {item["path"] for item in receipt["files"]} != files:
            raise ValueError("model receipt does not enumerate the required files")
        for item in receipt["files"]:
            path = directory / item["path"]
            if path.stat().st_size != item["bytes"] or digest_file(path) != item["sha256"]:
                raise ValueError(f"changed checkpoint file: {path}")
        self.receipt = receipt
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        labels = {label.casefold(): int(i) for i, label in config["id2label"].items()}
        if set(labels) != set(NATIVE_RANK_ORDER):
            raise ValueError(f"unexpected NLI labels: {labels}")
        self.columns = [labels[v] for v in NATIVE_RANK_ORDER]
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_LENGTH, strategy="only_first")
        pad_id = config["pad_token_id"]
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token=self.tokenizer.id_to_token(pad_id))
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory / "model_quantized.onnx"),
                                            sess_options=options, providers=["CPUExecutionProvider"])

    def features(self, examples, batch):
        arrays = []
        started = perf_counter()
        for first in range(0, len(examples), batch):
            chunk = examples[first:first + batch]
            inputs = [(row.text, template.format(target=row.target.rstrip(".")))
                      for row in chunk for template in HYPOTHESES]
            encodings = self.tokenizer.encode_batch(inputs)
            attrs = {"input_ids": "ids", "attention_mask": "attention_mask",
                     "token_type_ids": "type_ids"}
            feed = {item.name: np.asarray([getattr(code, attrs[item.name]) for code in encodings], dtype=np.int64)
                    for item in self.session.get_inputs()}
            raw = self.session.run(None, feed)[0][:, self.columns]
            exp = np.exp(raw - raw.max(axis=1, keepdims=True))
            probs = exp / exp.sum(axis=1, keepdims=True)
            arrays.append(probs.reshape(len(chunk), 6))
        return np.vstack(arrays), perf_counter() - started


def native_diagnostics(truth, scores, labels):
    indices = np.argmax(scores, axis=1)
    prediction = [labels[index] for index in indices]
    report = classification_report(truth, prediction, labels=labels, zero_division=0, output_dict=True)
    conf = scores.max(axis=1)
    outcome = np.array([a == b for a, b in zip(prediction, truth)])
    gold = np.array([labels.index(item) for item in truth])
    bins = []
    for left in np.arange(0, 1, .1):
        flag = (conf >= left) & (conf < left + .1 if left < .9 else conf <= 1)
        if flag.any():
            bins.append({"n": int(flag.sum()), "score": float(conf[flag].mean()),
                         "accuracy": float(outcome[flag].mean())})
    return {
        "n": len(truth), "accuracy": float(outcome.mean()), "macro_f1": report["macro avg"]["f1-score"],
        "confusion": confusion_matrix(truth, prediction, labels=labels).tolist(),
        "per_class": {label: report[label] for label in labels},
        "multiclass_brier": float(np.square(scores - np.eye(len(labels))[gold]).sum(axis=1).mean()),
        "ece_10": sum(row["n"] * abs(row["accuracy"] - row["score"]) for row in bins) / len(truth),
        "reliability_bins": bins,
        "abstention_curve": [
            {"threshold": threshold, "accepted": int(mask.sum()),
             "accuracy": float(outcome[mask].mean()) if mask.any() else None}
            for threshold in (.34, .45, .55, .65, .80, .90) for mask in (conf >= threshold,)
        ],
    }


def prepare_splits(root):
    data = {}
    for name, labels in LABELS.items():
        raw, receipt = verified(root / name)
        if name == "vast":
            _, development, test = (vast(raw[file]) for file in VAST_NAMES)
        else:
            with ZipFile(BytesIO(raw[SEM_NAMES[1]])) as archive:
                test = semeval(archive.read(SEM_TEST))
            development = semeval(raw[SEM_NAMES[0]])
        test_keys = {lexical_key(row.text) for row in test}
        test_groups = {row.group for row in test}
        flagged = crossover_ids(overlap(development, test))
        keep = [row for row in development if lexical_key(row.text) not in test_keys
                and row.group not in test_groups and row.id not in flagged]
        # A deterministic native-label-balanced development subset limits English inference cost.
        def order_key(row):
            return sha256(f"stancegraph-a-development:{row.id}".encode()).hexdigest()
        if name == "semeval":
            keep = [row for label in labels for row in sorted(
                (r for r in keep if r.label == label), key=order_key
            )[:SEM_LABEL_CALIBRATION_CAP // len(labels)]]
        data[name] = (list(labels), keep, test, receipt)
    return data


def run_model(root, name, splits, threads, batch):
    encoder = Encoder(root, name, threads)
    result = {}
    for dataset, (labels, develop, test, receipt) in splits.items():
        x_dev, t_dev = encoder.features(develop, batch)
        x_test, t_test = encoder.features(test, batch)
        y_test = [row.label for row in test]
        # The residual represents lack of directional evidence. NLI-neutral is never relabeled as stance-neutral.
        fallback = 1 - x_test[:, (0, 3)].max(axis=1)
        zero_shot = np.column_stack((x_test[:, 0], x_test[:, 3], fallback))
        zero_shot /= zero_shot.sum(axis=1, keepdims=True)
        head = LogisticRegression(C=3.0, max_iter=500, solver="lbfgs").fit(x_dev, [row.label for row in develop])
        fitted = head.predict_proba(x_test)[:, [list(head.classes_).index(label) for label in labels]]
        entry = {
            "labels": labels, "native_residual_rule": native_diagnostics(y_test, zero_shot, labels),
            "development_fitted_native_head": native_diagnostics(y_test, fitted, labels),
            "development_rows": len(develop), "development_ids": [row.id for row in develop],
            "test_rows": len(test), "source_receipts": receipt,
            "inference_seconds_development": t_dev, "inference_seconds_test": t_test,
            "test_examples_per_second": len(test) / t_test,
            "uncertainty": "Brier and ECE measured on test; no assertion of transferable calibration",
        }
        if dataset == "vast":
            unseen = [i for i, row in enumerate(test) if row.unseen]
            entry["author_marked_unseen"] = native_diagnostics([y_test[i] for i in unseen], fitted[unseen], labels)
        result[dataset] = entry
        print(name, dataset, round(entry["development_fitted_native_head"]["macro_f1"], 4),
              round(entry["test_examples_per_second"], 1), flush=True)
    return {"checkpoint": encoder.receipt, "datasets": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--dataset", choices=LABELS, action="append")
    args = parser.parse_args()
    if args.threads < 1 or args.batch < 1:
        parser.error("threads and batch must be positive")
    models = args.model or list(MODELS)
    splits = prepare_splits(args.data)
    if args.dataset:
        splits = {key: splits[key] for key in args.dataset}
    with ThreadPoolExecutor(max_workers=len(models)) as executor:
        futures = {name: executor.submit(run_model, args.models, name, splits, args.threads, args.batch)
                   for name in models}
        results = {name: future.result() for name, future in futures.items()}
    write_json(args.output, {
        "data_kind": "published_human_stance_benchmark",
        "configuration": {"role_of_test": "evaluation only", "hypotheses": HYPOTHESES,
                          "native_features_order": NATIVE_RANK_ORDER, "premise_max_pair_length": MAX_LENGTH,
                          "threads_per_encoder": args.threads, "examples_per_batch": args.batch,
                          "head": {"solver": "lbfgs", "C": 3.0, "max_iter": 500},
                          "packages": {p: version(p) for p in ("onnxruntime", "tokenizers", "numpy", "scikit-learn")}},
        "models": results,
    })


if __name__ == "__main__":
    main()
