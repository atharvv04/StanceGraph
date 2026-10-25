"""Versioned analytical responses for local consumers and future HTTP transport."""

import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path
import re
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from .change import events_near
from .cli import write_json
from .corpus import Corpus, attributable
from .laboratory import LabParameters, run_lab
from .measurement import measurements, monthly
from .projections import cytoscape, projection
from .research import comparisons, source_bundle
from .schema import Document, Issue, Person, Provenance, Role, RoleAssignment, StanceObservation, Statement
from .selective import run_selective


T = TypeVar("T")
Origin = Literal["ai", "human", "human_reviewed_ai", "machine"]
Kind = Literal["observed_corpus", "ai_adjudicated_measurements", "human_measurements",
               "human_reviewed_ai_measurements", "machine_predictions", "synthetic_demonstration",
               "controlled_experiment", "human_label_benchmark", "dataset_registry"]


class Response(BaseModel, Generic[T]):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.1"] = "1.1"
    kind: Kind
    dataset_id: str | None = None
    view: Literal["retrospective", "operational_as_of", "evaluation", "demonstration"]
    as_of: date | None = None
    state: Literal["ready", "empty", "insufficient_evidence"]
    reason: str | None = None
    payload: T | None

    @model_validator(mode="after")
    def consistent(self):
        if (self.view == "operational_as_of") != (self.as_of is not None):
            raise ValueError("operational views require a cutoff")
        if self.state != "ready" and not self.reason:
            raise ValueError("explain unavailable or insufficient evidence")
        if self.state == "ready" and self.payload is None:
            raise ValueError("ready responses require a payload")
        return self


class GraphElement(BaseModel):
    id: str
    kind: str
    properties: dict[str, JsonValue]


class GraphEdge(GraphElement):
    source: str
    target: str


class CytoscapeNode(BaseModel):
    data: GraphElement


class CytoscapeEdge(BaseModel):
    data: GraphEdge


class GraphElements(BaseModel):
    nodes: list[CytoscapeNode]
    edges: list[CytoscapeEdge]


class GraphPayload(BaseModel):
    projection: str
    elements: GraphElements
    evidence: list[dict[str, JsonValue]]


class CoveragePayload(BaseModel):
    cutoff: date
    entities: dict[str, int]
    speakers: int
    by_source_type: dict[str, int]
    by_language: dict[str, int]
    by_origin: dict[str, int]
    by_issue: dict[str, int]


class PersonPayload(BaseModel):
    person: Person
    roles: list[Role]
    role_history: list[RoleAssignment]
    statement_ids: list[str]


class EvidenceRecord(Provenance):
    document: Document


class EvidencePayload(BaseModel):
    statement: Statement
    evidence: list[EvidenceRecord]
    measurements: list[StanceObservation]


class RolePayload(BaseModel):
    role: Role
    assignments: list[RoleAssignment]


class IssuePayload(BaseModel):
    issue: Issue
    observation_count: int = Field(ge=0)
    statement_ids: list[str]


class EventPayload(BaseModel):
    events: list[dict[str, JsonValue]]
    interpretation: Literal["context_only"] = "context_only"


class AggregatePayload(BaseModel):
    actors: int
    evidence: int
    documents: int
    distribution: dict[int, float] | None
    mean_score: float | None
    disagreement_tv: float | None
    actor_profiles: dict[str, dict[str, JsonValue]] | None = None


class TrajectoryRow(BaseModel):
    organization_id: str
    issue_id: str
    month: str = Field(pattern=r"^\d{4}-\d{2}$")
    label_origin: Origin
    level: Literal["organization", "role", "person"]
    entity: str
    policies: dict[str, AggregatePayload]


class TransitionPayload(BaseModel):
    model_config = ConfigDict(extra="allow")

    status: Literal["insufficient_evidence", "evidence_supported_change",
                    "evidence_supported_stability", "composition_associated_change"]
    reason: str
    eligible_actors: list[str]
    matched_actors: int
    publishers_by_window: tuple[int, int]
    contrast: str
    estimate: float | None
    interval: tuple[float, float] | None
    observed_change: float | None


class ContrastPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    first: float
    second: float
    observed_change: float
    within_overlap: float
    weight_overlap: float
    newly_observed: float
    no_longer_observed: float
    matched_equal_change: float | None
    fixed_baseline_change: float | None
    reconstruction_residual: float


class DecompositionPayload(BaseModel):
    policy: str
    continuing: list[str]
    newly_observed: list[str]
    no_longer_observed: list[str]
    continuing_observed_role_coverage: dict[str, dict[str, list[str]]]
    metrics: dict[str, ContrastPayload | None]


class CompositionRow(BaseModel):
    organization_id: str
    issue_id: str
    months: tuple[str, str]
    counts: tuple[int, int]
    assessment: TransitionPayload
    events: list[dict[str, JsonValue]]
    decomposition: dict[str, DecompositionPayload]


class LabPayload(BaseModel):
    parameters: LabParameters
    reference_matched_support_shift: float
    changed_fixture_actors: list[str]
    counts: dict[str, JsonValue]
    methods: dict[str, DecompositionPayload]
    assessment: TransitionPayload
    interpretation: str


class BenchmarkScore(BaseModel):
    dataset: str
    method: str
    split: str
    native_labels: list[str]
    n: int = Field(ge=1)
    macro_f1: float = Field(ge=0, le=1)
    accuracy: float = Field(ge=0, le=1)
    confusion: list[list[int]]
    calibration_ece: float | None = None
    multiclass_brier: float | None = None
    test_examples_per_second: float | None = None

    @model_validator(mode="after")
    def matrix(self):
        width = len(self.native_labels)
        if (not width or len(self.confusion) != width or any(len(row) != width for row in self.confusion)
                or any(n < 0 for row in self.confusion for n in row)
                or sum(map(sum, self.confusion)) != self.n):
            raise ValueError("confusion matrix dimensions or denominator disagree")
        return self


class BenchmarkPayload(BaseModel):
    scores: list[BenchmarkScore]
    reproducibility: dict[str, JsonValue]


class SelectivePoint(BaseModel):
    model_config = ConfigDict(extra="allow")

    total: int = Field(ge=1)
    positives: int = Field(ge=0)
    negatives: int = Field(ge=0)
    accepted: int = Field(ge=0)
    tp: int
    tn: int
    fp: int
    fn: int
    abstained_positives: int
    abstained_negatives: int
    coverage: float
    accepted_error_rate: float | None
    false_alert_rate_all_negatives: float | None
    recall_all_positives: float | None


class MatchedCoveragePayload(BaseModel):
    decision_margin: float
    unfiltered: dict[str, SelectivePoint]
    matched_coverage: dict[str, SelectivePoint]
    curves: dict[str, list[SelectivePoint]]


class ControlledPayload(BaseModel):
    settings: dict[str, JsonValue]
    development: MatchedCoveragePayload
    evaluation: list[MatchedCoveragePayload]
    subgroups: list[dict[str, JsonValue]]


class RobustnessPayload(BaseModel):
    settings: dict[str, JsonValue]
    seed_actors: list[str]
    seed_ratings: int
    results: dict[str, dict[str, JsonValue]]


def benchmark_payload(raw):
    scores = []
    if raw.get("data_kind") == "published_human_stance_benchmark":
        for name, model in raw["models"].items():
            for dataset, item in model["datasets"].items():
                scores.append(score_row(dataset, name, "official_test", item["labels"],
                                        item["development_fitted_native_head"], item["test_examples_per_second"]))
    elif raw.get("data_kind") == "published_human_static_stance_study_split":
        for name, item in raw["models"].items():
            scores.append(score_row("english_hindi", name, "grouped_test", raw["native_label_order"], item))
    elif "datasets" in raw:
        for dataset, item in raw["datasets"].items():
            for name, partitions in item["models"].items():
                scores.append(score_row(dataset, name, "official_test", item["native_label_order"], partitions["test"]))
    else:
        raise ValueError("unknown benchmark artifact format")
    return BenchmarkPayload(scores=scores, reproducibility=raw)


def score_row(dataset, name, split, labels, entry, speed=None):
    return BenchmarkScore(
        dataset=dataset, method=name, split=split, native_labels=labels,
        n=entry["n"], macro_f1=entry["macro_f1"], accuracy=entry["accuracy"], confusion=entry["confusion"],
        calibration_ece=entry.get("ece_10"), multiclass_brier=entry.get("multiclass_brier"),
        test_examples_per_second=speed,
    )


def operational_graph(corpus, day, *, structural=False):
    """Use M2's availability filter and remove retrospective descriptive fields."""
    graph = projection(corpus, as_of=day, structural=structural)
    for record in graph["nodes"] + graph["edges"]:
        record["properties"] = {
            k: v for k, v in record["properties"].items()
            if k not in {"retrieved_at", "summary", "evidence_summary", "duplicate_group",
                         "duplicate_cluster", "duplicate_kind"}
        }
    graph["edges"] = [
        edge for edge in graph["edges"] if edge["kind"] != "statement_issue"
        or edge["properties"]["annotation_status"] in {"human", "machine"}
    ]
    endpoints = {edge[key] for edge in graph["edges"] for key in ("source", "target")}
    graph["nodes"] = [node for node in graph["nodes"] if node["id"] in endpoints]
    refs = {key for record in graph["nodes"] + graph["edges"]
            for key in record["properties"].get("evidence_ids", []) + record["properties"].get("end_evidence_ids", [])}
    refs.update(edge["properties"]["evidence_id"] for edge in graph["edges"] if "evidence_id" in edge["properties"])
    graph["evidence"] = [{k: v for k, v in row.items() if k != "evidence_summary"}
                         for row in graph["evidence"] if row["id"] in refs]
    return GraphPayload(projection=graph["projection"], elements=cytoscape(graph), evidence=graph["evidence"])


def record_response(path, model, payload, *, kind, view, dataset_id=None, day=None,
                    state="ready", reason=None):
    response = Response[model](kind=kind, view=view, state=state, reason=reason, payload=payload,
                               dataset_id=dataset_id, as_of=day)
    write_json(path, response.model_dump(mode="json"))


def laboratory_response(parameters: LabParameters) -> Response[LabPayload]:
    result = run_lab(parameters)
    payload = LabPayload.model_validate({k: v for k, v in result.items()
                                         if k not in {"data_kind", "schema_version"}})
    return Response[LabPayload](kind="synthetic_demonstration", view="demonstration",
                                state="ready", payload=payload)


def export_corpus(root, dataset_id, corpus, *, origin: Origin = "ai", disputed_groups=()):
    tabs = corpus.tables()
    corpus_out = root / dataset_id
    def emit(name, model, payload, **meta):
        record_response(corpus_out / f"{name}.json", model, payload, dataset_id=dataset_id,
                        kind=meta.pop("kind", "observed_corpus"), view=meta.pop("view", "retrospective"), **meta)
    observed = [item for item in corpus.statements if attributable(item)]
    emit("coverage", CoveragePayload, {
        "cutoff": corpus.cutoff, "entities": {key: len(value) for key, value in tabs.items()},
        "speakers": len({row.person_id for row in observed if row.person_id}),
        "by_source_type": dict(Counter(row.source_type for row in corpus.documents)),
        "by_language": dict(Counter(row.language for row in corpus.documents)),
        "by_origin": dict(Counter(row.annotation_status for row in corpus.observations)),
        "by_issue": dict(Counter(row.issue_id for row in corpus.observations)),
    })
    for name, structured in (("graph", False), ("structure", True)):
        retrospective = projection(corpus, structural=structured)
        for key in ("elements", "evidence", "projection"):
            if key not in retrospective:
                raise ValueError(f"incomplete graph contract: {key}")
        empty = not retrospective["elements"]["edges"]
        emit(name, GraphPayload, {k: retrospective[k] for k in ("elements", "evidence", "projection")},
             **({"state": "empty", "reason": "no_eligible_graph_edges"} if empty else {}))
    emit("graph_operational", GraphPayload, operational_graph(corpus, corpus.cutoff),
         view="operational_as_of", day=corpus.cutoff)
    if person := next((row for row in corpus.persons if any(s.person_id == row.id for s in observed)), None):
        role_history = [row for row in corpus.role_assignments if row.person_id == person.id]
        roles = [tabs["roles"][role_id] for role_id in sorted({a.role_id for a in role_history})]
        emit("person", PersonPayload, {"person": person, "roles": roles, "role_history": role_history,
                                      "statement_ids": [row.id for row in observed if row.person_id == person.id]})
    if corpus.roles:
        role = max(corpus.roles, key=lambda x: sum(a.role_id == x.id for a in corpus.role_assignments))
        emit("role", RolePayload, {"role": role,
                                  "assignments": [a for a in corpus.role_assignments if a.role_id == role.id]})
    if observed:
        bundle = source_bundle(corpus, observed[0].id)
        emit("statement", EvidencePayload, {key: bundle[key] for key in ("statement", "evidence", "measurements")})
    if corpus.observations:
        issue_id = Counter(row.issue_id for row in corpus.observations).most_common(1)[0][0]
        emit("issue", IssuePayload, {"issue": tabs["issues"][issue_id],
                                     "observation_count": sum(r.issue_id == issue_id for r in corpus.observations),
                                     "statement_ids": sorted({r.statement_id for r in corpus.observations if r.issue_id == issue_id})})
    related = []
    for row in corpus.external_events:
        if row.occurred_on and row.issue_ids:
            related = events_near(corpus, row.issue_ids[0], row.occurred_on, as_of=corpus.cutoff)
        if related:
            break
    emit("events", EventPayload, {"events": related},
         **({"state": "empty", "reason": "no_eligible_documented_event"} if not related else {}))
    rows, _ = measurements(corpus, origin=origin, disputed_groups=disputed_groups)
    kind = {"ai": "ai_adjudicated_measurements", "human": "human_measurements",
            "human_reviewed_ai": "human_reviewed_ai_measurements", "machine": "machine_predictions"}[origin]
    emit("trajectories", list[TrajectoryRow], monthly(rows), kind=kind,
         **({"state": "empty", "reason": "no_eligible_rated_statements"} if not rows else {}))
    windows = comparisons(rows, corpus)
    supported = any(row["assessment"]["status"] != "insufficient_evidence" for row in windows)
    emit("comparisons", list[CompositionRow], windows, kind=kind,
         **({"state": "insufficient_evidence", "reason": "no_windows_passed_evidence_gate"} if not supported else {}))


def export_bundle(root, sources, evaluation, disputed_groups):
    registry = []
    for dataset_id, path in sources.items():
        corpus = Corpus.model_validate_json(path.read_bytes())
        export_corpus(root, dataset_id, corpus, disputed_groups=disputed_groups.get(dataset_id, ()))
        registry.append({"dataset_id": dataset_id, "organizations": [
            {"id": org.id, "name": org.name} for org in corpus.organizations if org.parent_id is None],
                         "cutoff": str(corpus.cutoff), "default_view": "retrospective"})
    record_response(root / "datasets.json", list[dict[str, JsonValue]], registry,
                    kind="dataset_registry", view="retrospective")
    for name, path in evaluation.items():
        raw = json.loads(path.read_text(encoding="utf-8"))
        evaluation_type = raw.get("data_kind")
        if evaluation_type == "controlled_latent_reference_simulation":
            model, payload, kind = ControlledPayload, raw, "controlled_experiment"
        elif evaluation_type == "controlled_simulation_real_ai_rating_profiles":
            model, payload, kind = RobustnessPayload, raw, "controlled_experiment"
        else:
            model, payload, kind = BenchmarkPayload, benchmark_payload(raw), "human_label_benchmark"
        record_response(root / f"{name}.json", model, payload, view="evaluation", kind=kind)
    demo = laboratory_response(LabParameters(known_change_actors=4, copies_per_selected_statement=2))
    write_json(root / "laboratory.json", demo.model_dump(mode="json"))
    write_json(root / "schemas.json", {
        name: Response[model].model_json_schema()
        for name, model in {"coverage": CoveragePayload, "graph": GraphPayload, "issue": IssuePayload,
                            "evidence": EvidencePayload, "person": PersonPayload, "role": RolePayload, "events": EventPayload,
                            "trajectory": list[TrajectoryRow], "comparison": list[CompositionRow],
                            "laboratory": LabPayload, "benchmark": BenchmarkPayload,
                            "controlled": ControlledPayload, "robustness": RobustnessPayload}.items()
    })


def parse_pairs(values):
    result = {}
    for item in values:
        key, path = item.split("=", 1)
        if not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,63}", key) or key in result:
            raise ValueError(f"invalid or duplicate resource ID: {key}")
        result[key] = Path(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("output", type=Path)
    export.add_argument("--corpus", action="append", required=True, metavar="DATASET_ID=PATH")
    export.add_argument("--evaluation", action="append", metavar="RESULT_ID=PATH", default=[])
    export.add_argument("--disputed-group", action="append", metavar="DATASET_ID=GROUP", default=[])
    lab = sub.add_parser("lab")
    lab.add_argument("input", type=Path)
    lab.add_argument("output", type=Path)
    selective = sub.add_parser("selective")
    selective.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "lab":
        response = laboratory_response(LabParameters.model_validate_json(args.input.read_bytes()))
        write_json(args.output, response.model_dump(mode="json"))
    elif args.command == "selective":
        write_json(args.output, run_selective())
    else:
        groups = {}
        for item in args.disputed_group:
            dataset, group = item.split("=", 1)
            groups.setdefault(dataset, []).append(group)
        export_bundle(args.output, parse_pairs(args.corpus), parse_pairs(args.evaluation), groups)


if __name__ == "__main__":
    main()
