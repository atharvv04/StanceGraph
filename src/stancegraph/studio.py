"""Read-only service over the separately prepared Studio bundle."""

from collections import defaultdict
from functools import lru_cache
from itertools import zip_longest
import json
import os
from pathlib import Path
from threading import BoundedSemaphore
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, JsonValue, ValidationError

from .laboratory import LabParameters, run_lab
from .product import LabPayload, Response

Text = Annotated[str, Query(max_length=120)]
Limit = Annotated[int, Query(ge=1, le=200)]
Offset = Annotated[int, Query(ge=0, le=10000)]
Resource = Literal["coverage", "trajectories", "comparisons", "sensitivity"]


class Envelope(BaseModel):
    schema_version: str
    kind: str
    dataset_id: str | None = None
    view: str | None = None
    as_of: str | None = None
    state: str
    reason: str | None = None
    payload: JsonValue = None


class TraceChange(BaseModel):
    id: str
    stage: str
    before: tuple[str, int] | None
    after: tuple[str, int] | None


class LabRun(LabPayload):
    trace: list[TraceChange]


def normalize_text(value):
    return str(value or "").casefold()


def create_app(root: Path, web: Path | None = None):
    app = FastAPI(title="StanceGraph Studio API", version="1.0", docs_url="/api/docs", redoc_url=None,
                  openapi_url="/api/openapi.json")
    root = root.resolve()
    web = web.resolve() if web is not None else None
    worker_slots = BoundedSemaphore(2)

    @lru_cache(maxsize=24)
    def load(*segments):
        path = root.joinpath(*segments).resolve()
        if not path.is_relative_to(root):
            raise HTTPException(404, "Unknown resource.")
        try:
            return json.loads(path.read_bytes())
        except (OSError, ValueError) as error:
            raise HTTPException(503, "This Studio resource could not be read from the release bundle.") from error

    def entry(dataset_id):
        return next((d for d in load("registry.json")["datasets"] if d["id"] == dataset_id), None)

    def dataset(dataset_id):
        result = entry(dataset_id)
        if result is None:
            raise HTTPException(404, "Unknown discourse dataset.")
        return result

    def unavailable(dataset_id, reason, *, kind="resource"):
        return Envelope(schema_version="1.0", kind=kind, dataset_id=dataset_id,
                        state="unavailable", reason=reason).model_dump()

    def stored(dataset_id, resource):
        config = dataset(dataset_id)
        if resource not in config["resources"]:
            return unavailable(dataset_id, "This dataset does not supply the requested resource.")
        return load("datasets", config["id"], resource + ".json")

    def with_payload(blob, payload):
        return {**blob, "payload": payload}

    def graph_data(config, mode, window):
        if mode not in config["graphs"]:
            return unavailable(config["id"], "This dataset does not supply this graph projection.", kind="graph")
        key = "discursive" if mode.startswith("actor_") else mode if mode in config["windows"] else "all"
        if window not in {item["id"] for item in config["windows"][key]}:
            raise HTTPException(404, "Unknown graph window for this mode.")
        return load("datasets", config["id"], "graph", mode, window + ".json")

    @app.middleware("http")
    async def cache_and_headers(request, call_next):
        result = await call_next(request)
        result.headers["X-Content-Type-Options"] = "nosniff"
        result.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        result.headers["X-Frame-Options"] = "DENY"
        if request.url.path == "/" or request.url.path.startswith("/studio"):
            result.headers["Content-Security-Policy"] = (
                "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
            )
        if request.url.path.startswith("/api/"):
            result.headers["Cache-Control"] = (
                "public, max-age=120" if request.method == "GET" and result.status_code == 200
                and request.url.path != "/api/health" else "no-store"
            )
        if request.url.path.startswith("/assets/") and result.status_code == 200:
            result.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return result

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, error):
        return JSONResponse({"detail": [{key: item[key] for key in ("type", "loc", "msg")}
                                        for item in error.errors()]}, status_code=422)

    @app.get("/api/health")
    def health():
        try:
            registry = load("registry.json")
            if not isinstance(registry.get("datasets"), list) or not (root / "research.json").is_file():
                raise HTTPException(503)
            if web is not None and (not (web / "index.html").is_file() or not (web / "assets").is_dir()):
                raise HTTPException(503)
        except (HTTPException, AttributeError, KeyError):
            return JSONResponse({"status": "unavailable", "reason": "Studio release is incomplete"}, status_code=503)
        return {"status": "ready", "bundle_version": registry["version"], "datasets": len(registry["datasets"])}

    @app.get("/api/v1/registry")
    def registry():
        return load("registry.json")

    @app.get("/api/v1/research")
    def research():
        return load("research.json")

    @app.get("/api/v1/datasets/{dataset_id}/resources/{resource}", response_model=Envelope)
    def resource_data(dataset_id: str, resource: Resource, claim: Text = "", entity: Text = "", level: Text = ""):
        blob = stored(dataset_id, resource)
        content = blob["payload"]
        if claim or entity or level:
            if isinstance(content, list):
                selected = [row for row in content if (not claim or claim in (row.get("claim_id"), row.get("issue_id")))
                            and (not entity or entity == row.get("entity"))
                            and (not level or level == row.get("level"))]
                return with_payload(blob, selected)
            if isinstance(content, dict) and resource == "trajectories" and "points" in content:
                return with_payload(blob, {**content, "points": [r for r in content["points"] if r["claim"] == claim]})
        return blob

    @app.get("/api/v1/datasets/{dataset_id}/evidence", response_model=Envelope)
    def evidence(dataset_id: str, q: Text = "", actor: Text = "", claim: Text = "", label: Text = "",
                 statement: Text = "", source: Text = "", window: Text = "", offset: Offset = 0, limit: Limit = 25):
        config = dataset(dataset_id)
        blob = stored(dataset_id, "evidence")
        if blob["payload"] is None:
            return blob
        term = normalize_text(q)
        selected_window = None
        if window:
            candidates = config["windows"].get("discursive", []) + [w for w in config["windows"].get("heterogeneous", [])
                                                                    if w["id"] != "all"]
            selected_window = next((w for w in candidates if w["id"] == window), None)
            if selected_window is None:
                raise HTTPException(404, "Unknown evidence window.")
        def matches(row):
            when = row.get("day")
            if selected_window:
                if not when:
                    return False
                if "start" in selected_window:
                    if not selected_window["start"] <= when < selected_window["stop"]:
                        return False
                elif when[:7] != selected_window["id"]:
                    return False
            return (
                (not actor or row["actor_id"] == actor)
                and (not claim or row.get("claim_id") == claim)
                and (not label or row.get("native_label") == label)
                and (not statement or row.get("statement_id") == statement)
                and (not source or str(row.get("document_id")) == source)
                and (not term or any(term in normalize_text(row.get(key)) for key in
                                     ("actor", "organization", "claim_id", "locator", "publisher", "statement_id")))
            )
        rows = [row for row in blob["payload"] if matches(row)]
        return with_payload(blob, {"rows": rows[offset:offset + limit], "total": len(rows), "offset": offset, "limit": limit})

    @app.get("/api/v1/datasets/{dataset_id}/lookup", response_model=Envelope)
    def lookup(dataset_id: str, mode: Text, window: Text, node: Text = "", q: Text = "", kind: Text = "",
               offset: Offset = 0, limit: Limit = 50):
        config = dataset(dataset_id)
        blob = graph_data(config, mode, window)
        if blob["payload"] is None:
            return blob
        data = blob["payload"]
        term = normalize_text(q)
        rows = [n for n in data["nodes"] if (not kind or n["kind"] == kind)
                and (not node or n["id"] == node)
                and (not term or term in normalize_text(n["label"]) or term in normalize_text(n["id"]))]
        payload = {"rows": rows[offset:offset + limit], "total": len(rows), "offset": offset, "limit": limit}
        if node and rows:
            payload["relationships"] = [e for e in data["edges"] if node in (e["source"], e["target"])][:100]
        return with_payload(blob, payload)

    @app.get("/api/v1/datasets/{dataset_id}/graph", response_model=Envelope)
    def graph(dataset_id: str, mode: Text, window: Text, claim: Text = "", focus: Text = "", kind: Text = "",
              relation: Text = "", offset: Offset = 0, limit: Limit = 125,
              depth: Annotated[int, Query(ge=1, le=3)] = 1):
        config = dataset(dataset_id)
        blob = graph_data(config, mode, window)
        if not (data := blob["payload"]):
            return blob
        all_nodes = data["nodes"]
        all_edges = data["edges"]
        edges = [e for e in all_edges if not relation or e.get("kind", e.get("native_label")) == relation]
        eligible = {n["id"] for n in all_nodes}
        if claim:
            marker = f"claim:{claim}" if mode == "actor_claim" else f"issue:{claim}"
            if marker not in eligible:
                eligible = set()
            else:
                eligible = {marker}
                for e in edges:
                    if marker in (e["source"], e["target"]):
                        eligible.update((e["source"], e["target"]))
                if mode in ("heterogeneous", "role-chain"):
                    statements = eligible.copy()
                    eligible.update(v for e in edges if e["source"] in statements or e["target"] in statements
                                    for v in (e["source"], e["target"]))
                    eligible.update(e["source"] for e in edges if e.get("kind") == "role_assignment" and e["target"] in eligible)
        if focus:
            if focus not in eligible:
                eligible = set()
            else:
                neighbors = {focus}
                for _ in range(depth):
                    neighbors |= {v for e in edges
                                  if e["source"] in neighbors or e["target"] in neighbors
                                  for v in (e["source"], e["target"])}
                eligible &= neighbors
        if kind:
            selected = {n["id"] for n in all_nodes if n["kind"] == kind and n["id"] in eligible}
            eligible &= selected | {v for e in edges if e["source"] in selected or e["target"] in selected
                                    for v in (e["source"], e["target"])}
        edges = [e for e in edges if e["source"] in eligible and e["target"] in eligible]
        if relation:
            eligible &= {v for e in edges for v in (e["source"], e["target"])}
        strata = defaultdict(list)
        for node in sorted(all_nodes, key=lambda item: item["id"]):
            if node["id"] in eligible:
                strata[node["kind"]].append(node)
        ordered = [n for row in zip_longest(*strata.values()) for n in row if n is not None]
        if focus:
            ordered.sort(key=lambda n: n["id"] != focus)
        nodes = ordered[offset:offset + limit]
        shown = {n["id"] for n in nodes}
        displayed = [e for e in edges if e["source"] in shown and e["target"] in shown]
        return with_payload(blob, {
            "projection": data["projection"], "window": data.get("window"),
            "nodes": nodes, "edges": displayed[:600],
            "window_nodes": len(all_nodes), "window_edges": len(all_edges),
            "eligible_nodes": len(ordered), "eligible_edges": len(edges),
            "page_edges": len(displayed), "offset": offset, "limit": limit,
            "kinds": sorted({n["kind"] for n in all_nodes}),
            "relations": sorted({v for e in all_edges if (v := e.get("kind", e.get("native_label"))) is not None}),
        })

    @app.get("/api/v1/experiments/{experiment_id}", response_model=Envelope)
    def experiment(experiment_id: str):
        if experiment_id not in {row["id"] for row in load("registry.json")["experiments"]}:
            raise HTTPException(404, "Unknown experiment.")
        return load("experiments", experiment_id + ".json")

    @app.get("/api/v1/datasets/{dataset_id}/matrix", response_model=Envelope)
    def matrix(dataset_id: str, window: Text, claim: Text = "", actor: Text = "", offset: Offset = 0,
               claim_offset: Offset = 0):
        config = dataset(dataset_id)
        blob = graph_data(config, "actor_claim", window)
        if not (data := blob["payload"]):
            return blob
        nodes = sorted(data["nodes"], key=lambda node: node["label"].casefold())
        marker = f"claim:{claim}"
        claims = [node for node in nodes if node["kind"] == "claim" and (not claim or node["id"] == marker)]
        eligible_actors = {edge["source"] for edge in data["edges"] if not claim or edge["target"] == marker}
        actors = [node for node in nodes if node["id"] in eligible_actors and (not actor or node["id"] == actor)]
        rows = actors[offset:offset + 16]
        columns = claims[claim_offset:claim_offset + 7]
        left = {node["id"] for node in rows}
        right = {node["id"] for node in columns}
        return with_payload(blob, {
            "actors": rows, "claims": columns, "actor_total": len(actors), "claim_total": len(claims),
            "edges": [edge for edge in data["edges"] if edge["source"] in left and edge["target"] in right],
            "offset": offset, "claim_offset": claim_offset,
        })

    @lru_cache(maxsize=20)
    def lab_result(settings):
        data = run_lab(settings, include_trace=True)
        payload = LabRun.model_validate({k: v for k, v in data.items() if k not in {"schema_version", "data_kind"}})
        return Response[LabRun](kind="synthetic_demonstration", view="demonstration", state="ready", payload=payload)

    @app.post("/api/v1/laboratory", response_model=Response[LabRun],
              openapi_extra={"requestBody": {"required": True, "content": {
                  "application/json": {"schema": LabParameters.model_json_schema()}
              }}})
    async def laboratory(request: Request):
        from starlette.concurrency import run_in_threadpool
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            raise HTTPException(415, "A JSON settings object is required.")
        declared_size = request.headers.get("content-length", "").lstrip("0")
        if declared_size.isdecimal() and (len(declared_size) > 4 or int(declared_size) > 2048):
            raise HTTPException(413, "Laboratory settings exceed the 2 KiB request limit.")
        contents = bytearray()
        async for chunk in request.stream():
            if len(contents) + len(chunk) > 2048:
                raise HTTPException(413, "Laboratory settings exceed the 2 KiB request limit.")
            contents.extend(chunk)
        try:
            settings = LabParameters.model_validate_json(contents)
        except ValidationError as error:
            raise RequestValidationError(error.errors(include_input=False, include_context=False)) from error
        if not worker_slots.acquire(blocking=False):
            raise HTTPException(429, "The laboratory is busy. Try again shortly.", headers={"Retry-After": "1"})
        try:
            return await run_in_threadpool(lab_result, settings)
        finally:
            worker_slots.release()

    if web is not None:
        if (web / "assets").is_dir():
            app.mount("/assets", StaticFiles(directory=web / "assets"), name="studio-assets")

        @app.get("/", include_in_schema=False)
        @app.get("/studio", include_in_schema=False)
        @app.get("/studio/{screen}", include_in_schema=False)
        def web_shell(screen: str = ""):
            if screen and screen not in {"overview", "graph", "stance", "measurement", "evidence", "laboratory", "experiments"}:
                raise HTTPException(404, "Unknown Studio screen.")
            if not (web / "index.html").is_file():
                raise HTTPException(503, "The Studio frontend is unavailable.")
            return FileResponse(web / "index.html", headers={"Cache-Control": "no-cache"})
    return app


def create():
    data = Path(os.environ.get("STANCEGRAPH_STUDIO_DATA", "work/production/studio-data"))
    web = os.environ.get("STANCEGRAPH_STUDIO_WEB")
    return create_app(data, Path(web) if web else None)

