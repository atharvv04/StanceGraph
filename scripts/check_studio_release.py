"""Audit the deployable metadata and verify selected results against frozen outputs."""
import argparse
import hashlib
import json
from pathlib import Path

from prepare_studio import FINAL, INDIA, PHASE, REFERENCE, REFS, read

BLOCKED_FIELDS = {
    "quote", "full_text", "raw_text", "article_text", "body", "html", "evidence_summary",
    "review_packet_sha256", "review_id", "credentials", "private_key", "seed_actors",
}
LOCAL_MARKERS = ("C:\\\\Users\\\\", "file:///", '"raw_passage":', '"credential":')


def keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from keys(item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--build", type=Path, default=Path("frontend/dist"))
    parser.add_argument("--profile", choices=("public", "local-review"), default="public")
    args = parser.parse_args()
    registry = read(args.bundle / "registry.json")
    assert registry["profile"] == args.profile
    expected = {"registry.json", "research.json"}
    for entry in registry["experiments"]:
        expected.add(f"experiments/{entry['id']}.json")
    for dataset in registry["datasets"]:
        base = f"datasets/{dataset['id']}"
        expected.update(f"{base}/{resource}.json" for resource in dataset["resources"])
        for mode in dataset["graphs"]:
            key = "discursive" if mode.startswith("actor_") else mode
            expected.update(f"{base}/graph/{mode}/{window['id']}.json" for window in dataset["windows"][key])
        if args.profile == "public" and dataset["id"] in (*INDIA, REFS[0]):
            assert not dataset["graphs"] and dataset["resources"] == ["coverage"]
    hashes = {}
    for file in sorted(args.bundle.rglob("*")):
        assert not file.is_symlink(), file
        if file.is_dir():
            continue
        assert file.relative_to(args.bundle).as_posix() in expected, file
        content = file.read_bytes()
        text = content.decode("utf-8")
        body = json.loads(text)
        assert not any(marker in text for marker in LOCAL_MARKERS), file
        assert not (BLOCKED_FIELDS & set(keys(body))), file
        hashes[file.relative_to(args.bundle).as_posix()] = hashlib.sha256(content).hexdigest()
    assert set(hashes) == expected
    assert len(registry["datasets"]) == 5
    assert all(d["id"] != "parlamint_ches" for d in registry["datasets"])
    uri_checks = 0
    for base in (REFERENCE, FINAL):
        for item in read(base / "datasets.json")["payload"]:
            relative = item.get("path") or item.get("prior_contract")
            candidates = list(item.get("resources", {}).values()) + ([relative] if relative else [])
            assert all((base / filename).resolve().exists() for filename in candidates)
            uri_checks += len(candidates)
    for dataset in REFS if args.profile == "local-review" else REFS[1:]:
        raw = read(REFERENCE / dataset / "evidence.json")["payload"]
        projected = read(args.bundle / "datasets" / dataset / "evidence.json")["payload"]
        assert [(row["id"], row["native_label"], row["day"]) for row in raw["records"]] == [
            (row["id"], row["native_label"], row["day"]) for row in projected]
    raw = read(FINAL / "angst_actual.json")["payload"]["summary"]
    projected = read(args.bundle / "research.json")["evaluations"][0]
    assert projected["joint"] == raw["errors"]["fixed_clean_roster"]["joint_acc"]["change_mae"]
    assert projected["equal_actor"] == raw["errors"]["fixed_clean_roster"]["equal_actor_cc"]["change_mae"]
    assert projected["blocks"] == raw["claim_blocks"]
    historic = read(args.bundle / "experiments/benchmark_m2.json")["payload"]
    donor = read(PHASE / "benchmark_m2.json")["payload"]
    assert historic["datasets"]["vast"]["models"] == donor["datasets"]["vast"]["models"]
    assert not {"scores", "reproducibility", "cjp_transfer"} & historic.keys()
    for dataset in ("cjp", "bjp"):
        graph_dir = args.bundle / "datasets" / dataset / "graph" / "operational"
        for file in graph_dir.glob("*.json"):
            body = read(file)
            assert body["as_of"] == file.stem
            for edge in body["payload"]["edges"]:
                if edge["kind"] == "statement_issue":
                    pp = edge["properties"]
                    assert pp["annotation_status"] in ("human", "machine")
                    assert pp.get("available_on") and pp["available_on"] <= body["as_of"]
    assert (args.build / "index.html").exists()
    allowed_assets = {".js", ".css", ".woff", ".woff2", ".png"}
    for item in args.build.rglob("*"):
        assert not item.is_symlink(), item
        if item.is_file() and item != args.build / "index.html":
            assert item.relative_to(args.build).parts[0] == "assets" and item.suffix in allowed_assets, item
    print(json.dumps({"profile": args.profile, "files": len(hashes), "registry_references": uri_checks, "labels_and_samples": "verified",
                      "sensitive_fields": "excluded", "case_operational_ratings": "availability-checked",
                      "bundle_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()

