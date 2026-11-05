from datetime import date
from random import Random

import pytest
from pydantic import ValidationError

from stancegraph.change import TransitionSettings, decompose_contrast
from stancegraph.reconstruction import edge_recovery, estimates, perturb, reference_pair, run_reconstruction
from stancegraph.reference import ReferenceCorpus, ReferenceRecord, ReferenceWindow, coverage, eligibility
from stancegraph.reference_product import alignment_response, operational_response, structural_response, support_response


def fixture():
    windows = [ReferenceWindow(id=str(i), start=date(1999, i, 1), stop=date(1999, i+1, 1))
               for i in (1, 2, 3)]
    rows = [
        ReferenceRecord(id=f"{claim}:{month}:{actor}:{repeat}", actor_id=actor, actor_kind="person",
                        claim_id=claim, document_id=str(month), publisher="source",
                        day=date(1999, month, 4), date_semantics="debate_occurrence",
                        native_label=("yes" if (month == 2 or actor == "a") else "no"),
                        locator="synthetic test")
        for claim in ("a", "b")
        for month, cohort in ((1, "abcd"), (2, "abce"))
        for actor in cohort
        for repeat in range(2)
    ]
    return ReferenceCorpus(dataset_id="fixture", source_url="https://example.invalid", source_version="test",
                           source_hashes={}, license="fixture", retrieved_on=date(2026, 1, 1), language="en",
                           labels={"yes": "support", "no": "opposition"}, claims={"a": "A", "b": "B"},
                           windows=windows, records=rows)


def test_native_validation_coverage_and_payload():
    corpus = fixture()
    assert coverage(corpus)["label_counts"] == {"yes": 20, "no": 12}
    assert coverage(corpus)["multiwindow_actor_claim_pairs"] == 6
    with pytest.raises(ValidationError, match="duplicate"):
        ReferenceCorpus.model_validate({**corpus.model_dump(), "records": corpus.records * 2})
    with pytest.raises(ValidationError, match="native label"):
        ReferenceCorpus.model_validate({**corpus.model_dump(), "records": [
            corpus.records[0].model_copy(update={"native_label": "neutral"})]})
    assert all(point.support_share is None for point in support_response(corpus).payload if point.n == 0)
    assert alignment_response(corpus, "3").state == "empty"
    links = alignment_response(corpus, "1").payload.edges
    assert {edge.native_label for edge in links} == {"yes", "no"}
    assert structural_response(corpus).state == "insufficient_evidence"
    assert operational_response(corpus, date(2026, 2, 1)).payload is None


def test_shared_decomposition_with_observed_entry_and_exit():
    result = decompose_contrast({"both": 0., "exit": 1.}, {"both": 1., "entry": .5},
                                {"both": 1., "exit": 1.}, {"both": 2., "entry": 1.})
    assert result["observed_change"] == pytest.approx(1/3)
    assert result["within_overlap"] == pytest.approx(7/12)
    assert result["newly_observed"] == pytest.approx(1/6)
    assert result["no_longer_observed"] == -.5
    assert result["matched_equal_change"] == 1.
    assert result["reconstruction_residual"] == pytest.approx(0.)


def test_replay_and_contribution_weights_use_distinct_paths():
    corpus = fixture()
    pair = eligibility(corpus)[0][0][-2:]
    positive = corpus.support_labels
    first, second = pair
    shifted = [r.model_copy(update={"native_label": "no"}) if r.actor_id == "e" else r for r in second]
    pair = (first, shifted)
    expected = estimates(pair, [{}, {}], positive, 0)
    repeated = (first, shifted + [r for r in shifted if r.actor_id == "e"] * 3)
    raw = estimates(repeated, [{}, {}], positive, 0)
    assert raw["changes"]["raw_statement"] != expected["changes"]["raw_statement"]
    assert raw["changes"]["canonical_statement"] == expected["changes"]["canonical_statement"]
    weighted = estimates(pair, [{}, {r.id: 4 for r in shifted if r.actor_id == "e"}], positive, 0)
    assert weighted["changes"]["canonical_statement"] == raw["changes"]["raw_statement"]
    assert weighted["changes"]["equal_actor"] == expected["changes"]["equal_actor"]
    assert edge_recovery(pair, repeated)[0] == edge_recovery(pair, pair)[0]
    assert reference_pair(pair, positive)["continuing"] == (1/3, 1.)


def test_grouped_deterministic_benchmark_has_abstention_denominators():
    corpus = fixture()
    scores = [[301, 204, 210], [57, 183, 64]]
    result = run_reconstruction(corpus, scores, repetitions=2)
    assert result == run_reconstruction(corpus, scores, repetitions=2)
    assert set(result["split_by_claim"].values()) == {"development", "evaluation"}
    summary = result["scenarios"]["all_perturbed"]
    assert summary["trials"] == 16
    strict = summary["transitions"]["continuing"]["natural"]["strict_gate"]
    assert strict["accepted"] == 0
    assert strict["risk_accepted"] is None
    assert strict["missed_including_abstention"] == strict["positive"]
    assert summary["reconstruction_residual_max"] < 1e-12


def test_missing_windows_and_label_noise():
    corpus = fixture()
    pair = eligibility(corpus)[0][0][-2:]
    labels = ("no", "yes", None)
    observed, weights = perturb("classifier_noise", pair, Random(12), labels,
                                {"yes": [0, 0, 1], "no": [0, 0, 1]})
    output = estimates(observed, weights, corpus.support_labels, 2, TransitionSettings())
    assert output["changes"]["equal_actor"] is None
    assert output["changes"]["matched_actor"] is None
    assert output["composition"] is None
    assert output["interval"] is None


def test_strict_native_gate_when_publishers_and_overlap_are_documented():
    sample = fixture().records[0]
    pair = [
        [sample.model_copy(update={"actor_id": actor, "id": f"{t}:{actor}:{source}",
                                  "publisher": source, "document_id": f"{t}:{source}", "native_label": direction})
         for actor in "abcd" for source in ("p1", "p2")]
        for t, direction in enumerate(("no", "yes"))
    ]
    prediction = estimates(pair, [{}, {}], frozenset({"yes"}), 0, TransitionSettings(bootstrap_trials=100))
    assert prediction["interval"] == [1., 1.]
    assert prediction["gate_reason"] is None
