"""Versioned snapshots for the quantification and sensitivity research extension."""

import argparse
import json
from pathlib import Path
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, JsonValue, model_validator

from .cli import write_json


T = TypeVar("T")
Kind = Literal["research_registry", "actual_classifier_reconstruction", "controlled_reconstruction",
               "published_replication", "ai_adjudicated_sensitivity", "classifier_diagnostics", "temporal_resolution"]


class Response(BaseModel, Generic[T]):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.3"] = "1.3"
    kind: Kind
    dataset_id: str | None = None
    state: Literal["ready", "insufficient_evidence"] = "ready"
    reason: str | None = None
    payload: T | None = None

    @model_validator(mode="after")
    def validate_availability(self):
        if (self.state == "ready") != (self.payload is not None) or (self.payload is None and not self.reason):
            raise ValueError("declare why a research result is unavailable")
        return self


class Dataset(BaseModel):
    id: str
    label_origin: Literal["published_human", "ai_adjudicated"]
    native_scale: Literal["ordinal_5", "binary_polarity", "three_native_labels"]
    prior_contract: str | None = None
    resources: dict[str, str]
    limitations: list[str]


class Decisions(BaseModel):
    total: int
    accepted: int
    coverage: float | None
    reference_positive: int
    reference_negative: int
    fp: int
    tp: int
    fn_among_accepted: int
    missed_including_abstention: int
    error_among_accepted: float | None


class RiskPoint(Decisions):
    requested_fraction: float


class ErrorMetrics(BaseModel):
    level_mae: float | None
    level_n: int
    change_mae: float | None
    change_n: int
    boundary_level_estimates: int
    decisions: dict[str, Decisions]
    risk_coverage: list[RiskPoint]


class SensitivityMetrics(BaseModel):
    n: int
    contains_reference: int
    mean_width: float
    support_budget_exceedances: int
    transition: Decisions
    level_coverage: dict[str, int | float]


class Summary(BaseModel):
    n: int
    claim_blocks: int
    claim_window_comparisons: int
    errors: dict[str, dict[str, ErrorMetrics]]
    bounds: dict[str, SensitivityMetrics]
    paired_change_mae: dict[str, dict[str, JsonValue]]
    signed_edges: dict[str, float | int | None]


class Study(BaseModel):
    scope: str
    native_labels: list[str]
    protocol_sha256: str
    reference_margin: float
    summary: Summary
    variants: dict[str, Summary] = {}
    factorial: list[dict[str, JsonValue]] = []


class CaseWindow(BaseModel):
    organization: str
    claim: str
    month: str
    observations: int
    actors: int
    estimates: dict[str, dict[str, JsonValue]]
    conditional_missing_actor_mass: dict[str, tuple[float, float]]


class CaseSensitivity(BaseModel):
    rating_scale: list[int]
    support_contrast: str
    error_correction_available: Literal[False]
    calibration_status: str
    missingness_status: str
    audit: dict[str, int]
    windows: list[CaseWindow]
    adjacent_comparisons: list[dict[str, JsonValue]]
    strict_status_counts: dict[str, int]


def export(target, results, audit):
    def read(path):
        return json.loads(path.read_bytes())

    def save(filename, kind, model, payload, dataset_id=None):
        response = Response[model](kind=kind, dataset_id=dataset_id, payload=payload)
        write_json(target / filename, response.model_dump(mode="json"))

    def create_study(source, stats, variants=None, factorial=None):
        return Study(scope=source["scope"], native_labels=source["native_labels"],
                     protocol_sha256=source["protocol_sha256"], reference_margin=source["reference_margin"],
                     summary=stats, variants=variants or {}, factorial=factorial or [])

    registry = []
    for dataset in ("cjp", "bjp"):
        path = f"{dataset}_sensitivity.json"
        save(path, "ai_adjudicated_sensitivity", CaseSensitivity, read(results / path), dataset)
        registry.append(Dataset(
            id=dataset, label_origin="ai_adjudicated", native_scale="ordinal_5",
            prior_contract=f"../../m3-a/payloads/{dataset}", resources={"conditional_sensitivity": path},
            limitations=["no_independent_ordinal_calibration", "unknown_roster_coverage"]))
    target_id = "angst-zurich-transport"
    angst = read(results / "angst_quantification.json")
    control = angst["controlled"]
    resources = {"coverage_and_replication": "angst_replication.json", "actual": "angst_actual.json",
                 "controlled": "angst_controlled.json", "classifier_diagnostics": "angst_errors.json",
                 "temporal_resolution": "angst_temporal.json"}
    save(resources["coverage_and_replication"], "published_replication", dict[str, JsonValue],
         {"audit": read(audit / "audit.json"), "replication": read(audit / "replication.json")}, target_id)
    save(resources["actual"], "actual_classifier_reconstruction", Study,
         create_study(angst, angst["actual_paired"]["summary"], {"full_human_frame": angst["actual_full"]["summary"]}),
         target_id)
    save(resources["controlled"], "controlled_reconstruction", Study,
         create_study(angst, control["overall"], control["scenarios"], control["ablation"]), target_id)
    save(resources["classifier_diagnostics"], "classifier_diagnostics", dict[str, JsonValue],
         {"calibration": angst["calibration"], "error_diagnostics": angst["error_diagnostics"]}, target_id)
    save(resources["temporal_resolution"], "temporal_resolution", dict[str, JsonValue], angst["temporal"], target_id)
    registry.append(Dataset(
        id=target_id, label_origin="published_human", native_scale="three_native_labels", resources=resources,
        limitations=["hard_extractor_labels_only", "organization_mentions_are_evidence_units",
                     "no_independent_structural_edges", "historical_availability_unverified"]))
    for identifier, files in (("eder-iraq-commons", ("eder_tfidf", "eder_deberta")),
                              ("german-nuclear-phaseout", ("nuclear_all", "nuclear_people"))):
        resources = {}
        for name in files:
            source = read(results / f"{name}_quantification.json")
            if "actual_paired" in source:
                path = f"{name}_actual.json"
                save(path, "actual_classifier_reconstruction", Study,
                     create_study(source, source["actual_paired"]["summary"]), identifier)
                resources[f"{name}_actual"] = path
                path = f"{name}_errors.json"
                save(path, "classifier_diagnostics", dict[str, JsonValue],
                     {key: source[key] for key in ("calibration", "error_diagnostics", "diagnostics")}, identifier)
                resources[f"{name}_errors"] = path
            if "controlled" in source:
                path = f"{name}_controlled.json"
                controlled = source["controlled"]
                save(path, "controlled_reconstruction", Study,
                     create_study(source, controlled["overall"], controlled["scenarios"], controlled["ablation"]),
                     identifier)
                resources[f"{name}_controlled"] = path
        registry.append(Dataset(
            id=identifier, label_origin="published_human", native_scale="binary_polarity",
            prior_contract=f"../../m3-a/reference-validation/payloads/{identifier}", resources=resources,
            limitations=["used_in_earlier_exploratory_work",
                         "no_document_passages" if identifier.startswith("german") else "supplied_passage_and_claim"]))
    save("datasets.json", "research_registry", list[Dataset], registry)
    write_json(target / "schemas.json", {
        name: Response[model].model_json_schema() for name, model in (
            ("registry", list[Dataset]), ("study", Study), ("case_sensitivity", CaseSensitivity),
            ("diagnostics_or_audit", dict[str, JsonValue]))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("angst_audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.output, args.results, args.angst_audit)
