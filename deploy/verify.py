"""Smoke test the isolated same-origin release using the standard library."""
import argparse
import json
from time import perf_counter
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8767")
    parser.add_argument("--profile", choices=("public", "local-review"), default="public")
    args = parser.parse_args()
    checked = 0

    def fetch(path, *, status=200, settings=None):
        nonlocal checked
        data = None if settings is None else json.dumps(settings).encode()
        request = Request(args.base + path, data=data, headers={"Content-Type": "application/json"} if data else {})
        try:
            response = urlopen(request, timeout=12)
        except HTTPError as error:
            response = error
        with response:
            assert response.status == status, (path, response.status, status)
            contents = response.read()
            checked += 1
            return json.loads(contents) if "application/json" in response.headers.get("content-type", "") else contents

    health = fetch("/api/health")
    registry = fetch("/api/v1/registry")
    assert health["status"] == "ready" and health["datasets"] == len(registry["datasets"])
    assert registry["profile"] == args.profile
    assert fetch("/api/v1/research")["evaluations"]
    assert "/api/v1/laboratory" in fetch("/api/openapi.json")["paths"]
    for route in ("/", "/studio", "/studio/overview", "/studio/graph", "/studio/stance",
                  "/studio/measurement", "/studio/evidence", "/studio/laboratory", "/studio/experiments"):
        assert '<div id="root">' in fetch(route + "?dataset=german-nuclear-phaseout").decode()
    for dataset in registry["datasets"]:
        base = "/api/v1/datasets/" + dataset["id"]
        for resource in dataset["resources"]:
            if resource == "evidence":
                assert len(fetch(base + "/evidence?limit=2")["payload"]["rows"]) <= 2
            else:
                assert fetch(f"{base}/resources/{resource}")["schema_version"]
        for mode in dataset["graphs"]:
            key = "discursive" if mode.startswith("actor_") else mode
            for window in dataset["windows"][key]:
                query = urlencode({"window": window["id"], "mode": mode})
                assertions = fetch(f"{base}/graph?{query}&limit=2")
                assert assertions["payload"] is None or len(assertions["payload"]["nodes"]) <= 2
                assert fetch(f"{base}/lookup?{query}&limit=1")["schema_version"]
                if mode == "actor_claim":
                    matrix = fetch(base + "/matrix?" + urlencode({"window": window["id"]}))
                    assert matrix["payload"] is None or len(matrix["payload"]["actors"]) <= 16
    for e in registry["experiments"]:
        assert fetch("/api/v1/experiments/" + e["id"])["kind"] == e["kind"]
    if args.profile == "public":
        for dataset in ("cjp", "bjp", "eder-iraq-commons"):
            assert fetch(f"/api/v1/datasets/{dataset}/evidence")["state"] == "unavailable"
    for private in ("/work/production/review/BROWSER_CHECKS.json", "/data/cjp-m2/corpus_ai.json",
                    "/results/final-research/payloads/datasets.json", "/models/config.json",
                    "/assets/review-data.json", "/.env"):
        fetch(private, status=404)
    settings = {"seed": 713, "contribution_multiplier": 4, "missing_fraction": .16,
                "rating_noise_probability": .2, "copies_per_selected_statement": 2}
    start = perf_counter()
    result = fetch("/api/v1/laboratory", settings=settings)
    latency = (perf_counter() - start) * 1000
    assert result["kind"] == "synthetic_demonstration" and result["payload"]["trace"]
    assert fetch("/api/v1/laboratory", settings=settings) == result
    fetch("/api/v1/laboratory", settings={"seed": -1}, status=422)
    print(json.dumps({"profile": args.profile, "http_checks": checked,
                      "first_combined_lab_ms": round(latency, 1)}))


if __name__ == "__main__":
    main()

