"""Cross-check standard unweighted quantifiers with optional QuaPy 0.2.3."""

import argparse
from collections import defaultdict
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from quapy import functional
from quapy.method.aggregative import ACC, EMQ

from final_quantification import load_reference
from stancegraph.cli import write_json
from stancegraph.quantification import calibrate, quantify


def check(reference, predictions):
    records, _ = load_reference(reference)
    published = {r.id: r for r in records}
    sets = json.loads(predictions.read_bytes())["predictions"]
    methods = []
    for model, phases in sets.items():
        cal = [published[k].prediction(tuple(v)) for k, v in phases["calibration"].items()]
        labels = [published[k].gold for k in phases["calibration"]]
        dev = calibrate(cal, labels, 2)
        groups = defaultdict(list)
        for ident, values in phases["test"].items():
            row = published[ident]
            groups[row.claim].append(row.prediction(tuple(values)))
        for claim, rows in sorted(groups.items()):
            if len(rows) < 5:
                continue
            local = quantify(rows, dev)
            soft = np.asarray([r.scores for r in rows])
            cc = functional.prevalence_from_labels(soft.argmax(axis=1), np.arange(2))
            pcc = functional.prevalence_from_probabilities(soft)
            vendor = {"cc": cc, "pcc": pcc}
            for method, data, source in (("acc", cc, dev.hard), ("pacc", pcc, dev.soft)):
                unbounded = ACC.solve_adjustment(np.asarray(source).T, data, method="inversion", solver="exact-raise")
                vendor[method] = np.clip(unbounded, 0., 1.)
            vendor["emq"], _ = EMQ.EM(np.asarray(dev.priors), soft, epsilon=1e-8)
            methods.append({"model": model, "claim": claim, "n": len(rows),
                            "absolute_difference": {k: float(np.max(np.abs(v-local[k]))) if local[k] is not None else None
                                                    for k, v in vendor.items()}})
    return {"quapy_version": version("quapy"), "prediction_sha256": _digest(predictions),
            "task": "binary Eder test groups of five or more records, validation-only error estimates",
            "groups": methods, "groups_n": len(methods),
            "maximum_absolute_difference": {name: max((d["absolute_difference"][name] for d in methods
                    if d["absolute_difference"][name] is not None), default=None)
                    for name in ("cc", "pcc", "acc", "pacc", "emq")}}


def _digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, check(args.corpus, args.predictions))
