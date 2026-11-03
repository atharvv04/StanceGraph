"""Run frozen native-polarity reconstruction on imported public reference corpora."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from stancegraph.cli import write_json
from stancegraph.reconstruction import run_reconstruction
from stancegraph.reference import ReferenceCorpus


FROZEN_PROTOCOL = "6f7a5a22c06567973c0fa906398cacb3a64d420d5657326933ba5b555bfb7a88"


def semeval_confusion(path):
    inputs = json.loads(path.read_bytes())
    scores = inputs["models"]["deberta-xsmall"]["datasets"]["semeval"]
    if scores["labels"] != ["AGAINST", "FAVOR", "NONE"]:
        raise ValueError("SemEval confusion order changed")
    return scores["development_fitted_native_head"]["confusion"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("--noise-benchmark", type=Path, default=Path("results/m3-a/nli_semeval_clean.json"))
    parser.add_argument("--protocol", type=Path, default=Path("docs/REFERENCE_PROTOCOL.md"))
    args = parser.parse_args()
    protocol_digest = sha256(args.protocol.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if protocol_digest != FROZEN_PROTOCOL:
        raise ValueError("the pre-evaluation protocol digest changed")
    scores = semeval_confusion(args.noise_benchmark)
    for path in sorted(args.inputs.glob("*/corpus.json")):
        corpus = ReferenceCorpus.model_validate_json(path.read_bytes())
        raw = run_reconstruction(corpus, scores)
        raw["protocol_sha256"] = protocol_digest
        raw["noise_artifact_sha256"] = sha256(args.noise_benchmark.read_bytes()).hexdigest()
        write_json(args.outputs / f"{corpus.dataset_id}.json", raw)
        print(corpus.dataset_id, raw["panels_by_split"], len(raw["trials"]))


if __name__ == "__main__":
    main()
