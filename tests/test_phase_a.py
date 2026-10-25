import json
from datetime import date

import pytest
from pydantic import ValidationError

from stancegraph.corpus import Corpus
from stancegraph.laboratory import LabParameters, run_lab
from stancegraph.product import CoveragePayload, GraphPayload, Response, export_bundle, operational_graph
from stancegraph.selective import (
    REFERENCE_MARGIN, Trial, compare, generate, interval_decision, outcomes,
)
from test_foundation import synthetic


def test_operational_graph_hides_retrospective_text_dates_and_labels(synthetic):
    synthetic["observations"][0].update(rating=1, annotation_status="ai", review_id="fixture",
                                        available_on="2025-01-14")
    corpus = Corpus.model_validate(synthetic)
    result = operational_graph(corpus, date(2025, 1, 16)).model_dump(mode="json")
    kinds = [row["data"]["id"] for row in result["elements"]["edges"]]
    assert "statement_issue:o1" not in kinds
    assert "statement_issue:o2" in kinds
    assert all("retrieved_at" not in row["data"]["properties"] for row in result["elements"]["nodes"])
    assert all("summary" not in row["data"]["properties"] for row in result["elements"]["nodes"])
    assert all("evidence_summary" not in row for row in result["evidence"])


def test_payload_state_and_operational_date_are_required():
    with pytest.raises(ValidationError, match="require a cutoff"):
        Response[GraphPayload](kind="observed_corpus", view="operational_as_of", state="empty",
                               reason="empty", payload=None)
    with pytest.raises(ValidationError, match="explain"):
        Response[GraphPayload](kind="observed_corpus", view="retrospective", state="insufficient_evidence",
                               payload=None)


def test_exports_register_two_datasets_and_publish_schema(tmp_path, synthetic):
    sample = tmp_path / "sample.json"
    sample.write_text(Corpus.model_validate(synthetic).model_dump_json(), encoding="utf-8")
    output = tmp_path / "responses"
    export_bundle(output, {"example-a": sample, "example-b": sample}, {}, {})
    reply = Response[CoveragePayload].model_validate_json((output / "example-b" / "coverage.json").read_bytes())
    assert reply.payload.speakers == 1
    assert reply.payload.entities["statements"] == 1
    items = json.loads((output / "datasets.json").read_text(encoding="utf-8"))["payload"]
    assert [row["dataset_id"] for row in items] == ["example-a", "example-b"]
    assert (output / "laboratory.json").exists()
    assert (output / "schemas.json").exists()


def test_laboratory_deduplicates_and_reports_its_latent_intervention():
    config = LabParameters(known_change_actors=4, copies_per_selected_statement=2)
    result = run_lab(config)
    assert result == run_lab(config)
    assert result["data_kind"] == "synthetic_demonstration"
    assert result["counts"]["second_raw"] > result["counts"]["second_canonical"] == 24
    assert result["reference_matched_support_shift"] == .5
    for result in result["methods"].values():
        assert abs(result["metrics"]["p_ge_1"]["reconstruction_residual"]) < 1e-12


def test_lab_rejects_unbounded_and_invalid_parameters():
    with pytest.raises(ValidationError):
        LabParameters(copies_per_selected_statement=1000)
    with pytest.raises(ValidationError):
        LabParameters(rating_noise_probability=float("nan"))


def fixed_trial(index, truth):
    return Trial(index, 5, 4, 0., 0., .5, "diffuse", truth, .1, .2, .3, .2, (.16, .5))


def test_selective_denominators_track_abstained_positives():
    packets = [fixed_trial(0, .2), fixed_trial(1, -.3), fixed_trial(2, .05), fixed_trial(3, 0.)]
    split = outcomes(packets, [True, None, None, True])
    assert split["coverage"] == .5 and split["accepted_error_rate"] == .5
    assert split["recall_all_positives"] == .5 and split["recall_accepted_positives"] == 1.
    assert split["false_alert_rate_all_negatives"] == .5
    assert split["false_alert_rate_accepted_negatives"] == 1.
    empty = outcomes(packets, [None] * 4)
    assert empty["accepted_error_rate"] is None and empty["missed_or_abstained_rate_all_positives"] == 1.


def test_margin_equivalence_and_matched_coverage():
    assert interval_decision((-.02, .12), REFERENCE_MARGIN) is False
    assert interval_decision((-.35, -.18), REFERENCE_MARGIN) is True
    assert interval_decision((-.35, .02), REFERENCE_MARGIN) is None
    trials = [fixed_trial(i, .3 if i % 2 else 0.) for i in range(8)]
    report = compare(trials, REFERENCE_MARGIN)
    assert {point["accepted"] for point in report["matched_coverage"].values()} == {8}
    assert report["unfiltered"]["abstain_all"]["accepted"] == 0


def test_selective_seed_reproduction():
    assert generate(3, 456, evaluation=True) == generate(3, 456, evaluation=True)
    assert generate(3, 456, evaluation=True) != generate(3, 558, evaluation=True)
