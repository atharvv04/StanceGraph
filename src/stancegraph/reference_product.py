"""Additive v1.2 responses for native human discourse and expert feasibility."""

import argparse
from collections import Counter
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, JsonValue, model_validator

from .cli import write_json
from .reference import ReferenceCorpus, ReferenceRecord, ReferenceWindow, alignment_edges, coverage, group_windows, signed_edges


T = TypeVar("T")
Projection = Literal["actor_claim", "actor_agreement", "actor_disagreement"]
PROJECTIONS = ("actor_claim", "actor_agreement", "actor_disagreement")
Kind = Literal["dataset_registry", "published_human_annotations", "observational_reconstruction",
               "expert_survey_reference", "discourse_alignment_graph", "structural_graph"]


class ReferenceResponse(BaseModel, Generic[T]):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.2"] = "1.2"
    kind: Kind
    dataset_id: str | None = None
    view: Literal["retrospective", "evaluation", "operational_as_of"]
    as_of: date | None = None
    state: Literal["ready", "empty", "insufficient_evidence"] = "ready"
    reason: str | None = None
    payload: T | None = None

    @model_validator(mode="after")
    def check_state(self):
        if (self.view == "operational_as_of") != (self.as_of is not None):
            raise ValueError("operational views require a cutoff")
        if (self.state == "ready") != (self.payload is not None):
            raise ValueError("only ready responses have payloads")
        if self.state != "ready" and not self.reason:
            raise ValueError("explain unavailable analysis")
        return self


class DatasetEntry(BaseModel):
    id: str
    origin: Literal["ai_adjudicated", "published_human", "expert_survey"]
    scale: Literal["five_point_ordinal", "native_binary_polarity", "expert_0_to_10"]
    path: str
    version: str
    capabilities: list[str]


class Node(BaseModel):
    id: str
    label: str
    kind: Literal["person", "organization", "claim"]


class Edge(BaseModel):
    id: str
    source: str
    target: str
    count: int
    native_label: str | None = None


class AlignmentGraph(BaseModel):
    projection: Projection
    window: ReferenceWindow
    nodes: list[Node]
    edges: list[Edge]


class SupportPoint(BaseModel):
    claim_id: str
    window_id: str
    native_label_counts: dict[str, int]
    support_share: float | None
    n: int
    actors: int


class ActorClaimCell(BaseModel):
    actor_id: str
    claim_id: str
    window_id: str
    count: int


class PanelCoverage(BaseModel):
    claim_id: str
    first: str
    second: str
    split: Literal["development", "evaluation"]
    codes: tuple[int, int]
    continuing: int


class ReferenceCoverage(BaseModel):
    observations: int
    actors: int
    actors_by_kind: dict[str, int]
    organizations: int
    claims: int
    days: int
    first_day: date | None
    last_day: date | None
    documents: int
    publishers: int
    label_counts: dict[str, int]
    actor_claim_pairs: int
    repeated_actor_claim_pairs: int
    multiwindow_actor_claim_pairs: int
    adjacent_actor_claim_recurrences: int
    actor_claim_window_cells: list[ActorClaimCell]
    missing: dict[str, int]
    out_of_window_observations: int
    document_date_corrections: int
    independent_structural_edges: int
    eligible_panels: list[PanelCoverage]


class DecisionScore(BaseModel):
    n: int
    positive: int
    negative: int
    accepted: int
    coverage: float
    tp: int
    fp: int
    tn: int
    fn: int
    missed_including_abstention: int
    abstained_positive: int
    abstained_negative: int
    risk_accepted: float | None
    false_alert_all_negatives: float | None
    recall_all_positives: float | None
    missed_fraction_all_positives: float | None
    precision: float | None


class RankedDecision(DecisionScore):
    requested_n: int


class TransitionScores(BaseModel):
    natural: dict[str, DecisionScore]
    ranked: dict[str, list[RankedDecision]] | None = None
    margin_sensitivity: dict[str, dict[str, DecisionScore]] | None = None


class ReconstructionError(BaseModel):
    level_mae_total_variation: float | None
    level_n: int
    change_mae: float | None
    change_n: int
    mean_spearman: float | None = None
    claims: int | None = None


class ReconstructionScenario(BaseModel):
    trials: int
    errors: dict[str, dict[str, ReconstructionError]]
    transitions: dict[str, TransitionScores]
    reconstruction_residual_max: float | None
    decomposition_n: int
    signed_edge_recovery: dict[str, int | float | None]
    gate_failure_reasons: dict[str, int]
    paired_effects: list[dict[str, JsonValue]]


class ReconstructionSummary(BaseModel):
    dataset_id: str
    protocol_sha256: str
    reference_margin: float
    panels_by_split: dict[str, int]
    pooling: dict[str, JsonValue]
    scenarios: dict[str, ReconstructionScenario]


def alignment_response(corpus: ReferenceCorpus, window_id: str, projection: Projection = "actor_claim"):
    window = next(w for w in corpus.windows if w.id == window_id)
    if projection not in PROJECTIONS:
        raise ValueError("unknown discourse alignment projection")
    rows = [r for r in corpus.records if window.start <= r.day < window.stop]
    common = {"kind": "discourse_alignment_graph", "dataset_id": corpus.dataset_id, "view": "retrospective"}
    if not rows:
        return ReferenceResponse[AlignmentGraph](**common, state="empty", reason="no_coded_discourse_in_window")
    actors = {r.actor_id: r.actor_kind for r in rows}
    nodes = [Node(id=f"actor:{actor}", label=actor, kind=kind) for actor, kind in sorted(actors.items())]
    if projection == "actor_claim":
        nodes.extend(Node(id=f"claim:{claim}", label=corpus.claims[claim], kind="claim")
                     for claim in sorted({r.claim_id for r in rows}))
        counts = [(f"actor:{a}", f"claim:{c}", label, count)
                  for (a, c, label), count in sorted(signed_edges(rows).items())]
    else:
        pairs = alignment_edges(rows, opposing=projection == "actor_disagreement")
        counts = [(f"actor:{a}", f"actor:{b}", None, count) for (a, b), count in sorted(pairs.items())]
    edges = [Edge(id=sha256(json.dumps([projection, s, t, label]).encode()).hexdigest(),
                  source=s, target=t, native_label=label, count=n) for s, t, label, n in counts]
    return ReferenceResponse[AlignmentGraph](
        **common, payload=AlignmentGraph(projection=projection, window=window, nodes=nodes, edges=edges))


def structural_response(corpus):
    return ReferenceResponse[AlignmentGraph](
        kind="structural_graph", dataset_id=corpus.dataset_id, view="retrospective",
        state="insufficient_evidence", reason="no_independently_documented_structural_edges")


def operational_response(corpus, cutoff: date):
    return ReferenceResponse[list[ReferenceRecord]](
        kind="published_human_annotations", dataset_id=corpus.dataset_id, view="operational_as_of", as_of=cutoff,
        state="insufficient_evidence", reason="historical_availability_of_annotations_and_sources_unverified")


def support_response(corpus):
    points = []
    for claim, groups in group_windows(corpus).items():
        for window, rows in zip(corpus.windows, groups):
            counts = dict(Counter(r.native_label for r in rows))
            points.append(SupportPoint(
                claim_id=claim, window_id=window.id, n=len(rows),
                actors=len({r.actor_id for r in rows}), native_label_counts=counts,
                support_share=sum(counts.get(k, 0) for k in corpus.support_labels)/len(rows) if rows else None))
    return ReferenceResponse[list[SupportPoint]](
        kind="published_human_annotations", dataset_id=corpus.dataset_id, view="retrospective", payload=points)


def export_reference(target, corpora, results, prior_registry):
    def save(name, response):
        write_json(target / name, response.model_dump(mode="json"))

    registry = [
        DatasetEntry(id=old["dataset_id"], origin="ai_adjudicated", scale="five_point_ordinal",
                     path=f"../../payloads/{old['dataset_id']}", version="1.1",
                     capabilities=["coverage", "temporal_graph", "ordinal_trajectories", "observed_composition"])
        for old in prior_registry["payload"]
    ]
    for corpus in corpora:
        identifier = corpus.dataset_id
        registry.append(DatasetEntry(id=identifier, origin="published_human", scale="native_binary_polarity",
                                     path=identifier, version=corpus.source_version, capabilities=[
                                         "coverage", "evidence", *PROJECTIONS, "support_trajectories",
                                         "controlled_reconstruction"]))
        common = {"kind": "published_human_annotations", "dataset_id": identifier, "view": "retrospective"}
        save(f"{identifier}/evidence.json", ReferenceResponse[ReferenceCorpus](**common, payload=corpus))
        save(f"{identifier}/structural.json", structural_response(corpus))
        save(f"{identifier}/operational.json", operational_response(corpus, corpus.windows[-1].stop))
        save(f"{identifier}/trajectories.json", support_response(corpus))
        save(f"{identifier}/coverage.json", ReferenceResponse[ReferenceCoverage](
            **common, payload=ReferenceCoverage.model_validate(coverage(corpus))))
        for window in corpus.windows:
            for mode in PROJECTIONS:
                save(f"{identifier}/graphs/{window.id}/{mode}.json", alignment_response(corpus, window.id, mode))
        summary = ReconstructionSummary.model_validate_json((results / f"{identifier}.json").read_bytes())
        if summary.dataset_id != identifier:
            raise ValueError("unexpected reconstruction dataset ID")
        save(f"{identifier}/reconstruction.json", ReferenceResponse[ReconstructionSummary](
            kind="observational_reconstruction", dataset_id=identifier, view="evaluation", payload=summary))
    expert_path = results / "parlamint_ches.json"
    if expert_path.exists():
        registry.append(DatasetEntry(
            id="parlamint-ches-nl", origin="expert_survey", scale="expert_0_to_10",
            path="parlamint_ches.json", version="CHES trend CSV v2 and ParlaMint v5.0",
            capabilities=["identity_and_temporal_feasibility"]))
        save("parlamint_ches.json", ReferenceResponse[dict[str, JsonValue]](
            kind="expert_survey_reference", dataset_id="parlamint-ches-nl", view="evaluation",
            payload=json.loads(expert_path.read_bytes())))
    save("datasets.json", ReferenceResponse[list[DatasetEntry]](kind="dataset_registry",
         view="retrospective", payload=registry))
    write_json(target / "schemas.json", {
        name: ReferenceResponse[model].model_json_schema() for name, model in (
            ("datasets", list[DatasetEntry]), ("coverage", ReferenceCoverage), ("evidence", ReferenceCorpus),
            ("alignment_graph", AlignmentGraph), ("binary_trajectory", list[SupportPoint]),
            ("reconstruction", ReconstructionSummary), ("expert_feasibility", dict[str, JsonValue]))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("prior_registry", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    corpora = [ReferenceCorpus.model_validate_json(p.read_bytes()) for p in sorted(args.inputs.glob("*/corpus.json"))]
    export_reference(args.output, corpora, args.results, json.loads(args.prior_registry.read_bytes()))
