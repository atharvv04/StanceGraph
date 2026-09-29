from dataclasses import replace
from datetime import date

import pytest
from pydantic import ValidationError

from stancegraph.annotations import packet, publish_human_reviewed_ai, write_sheet
from stancegraph.change import TransitionSettings, decompose, events_near, transition
from stancegraph.corpus import Corpus
from stancegraph.inference import InferenceInput, InferenceResult, NativeTextModel, nli_decision
from stancegraph.measurement import Measurement, aggregate, canonicalize, measurements, roles_at
from stancegraph.projections import projection, stance_similarity
from stancegraph.research import source_bundle
from stancegraph.robustness import run_robustness
from test_foundation import synthetic


JAN = date(2025, 1, 14)
FEB = date(2025, 2, 14)


def sample(actor, score, day=JAN, i=0, **changes):
    identity = f"{actor}-{day}-{i}"
    base = Measurement(identity, identity, "org", actor, "exam", day, score,
                       "ai", f"publisher-{i}", identity)
    return replace(base, **changes)


def test_ai_annotations_require_lineage_and_a_distinct_availability_date(synthetic):
    synthetic["observations"][0].update(rating=1, annotation_status="ai", available_on="2025-02-17")
    with pytest.raises(ValidationError, match="require review provenance"):
        Corpus.model_validate(synthetic)
    synthetic["observations"][0]["review_id"] = "ai-fixture-v1"
    corpus = Corpus.model_validate(synthetic)
    rows, counts = measurements(corpus, origin="ai")
    assert rows[0].rating == 1 and rows[0].roles == ("r1",)
    assert counts["numeric_measurements"] == 1
    assert measurements(corpus, origin="ai", as_of=date(2025, 1, 31))[0] == []
    assert measurements(corpus, origin="ai", reviewed_through=date(2025, 2, 16))[0] == []


def test_ai_epsilon_does_not_create_numeric_evidence(synthetic):
    synthetic["observations"][0].update(epsilon_reason="unclear_target", annotation_status="ai",
                                        review_id="ai-fixture-v1", available_on="2025-02-17")
    corpus = Corpus.model_validate(synthetic)
    rows, counts = measurements(corpus, origin="ai")
    assert not rows and counts["epsilon:unclear_target"] == 1
    assert aggregate(rows)["mean_score"] is None
    assert aggregate(rows)["distribution"] is None


def test_human_reviewed_ai_stays_separate_from_independent_human(synthetic, tmp_path):
    base = Corpus.model_validate(synthetic)
    row = packet(base, {"issues": {"i1": {"proposition": "Example", "boundary": "Scope"}}}, "fixture", {"o1"})[0]
    template, completed = (tmp_path / name for name in ("frozen.csv", "review.csv"))
    write_sheet(template, [row])
    write_sheet(completed, [{**row, "rating": "2", "attribution_check": "confirmed",
                             "evidence_source_id": "d1", "evidence_span": "Example span",
                             "evidence_locator": "Example paragraph"}])
    synthetic["observations"][0].update(rating=1, annotation_status="ai",
                                        review_id="ai-fixture-v1", available_on="2025-02-17")
    original = Corpus.model_validate(synthetic)
    updated = publish_human_reviewed_ai(original, template, completed,
                                        reviewed_on=date(2025, 2, 18), human_review_code="fixture")
    assert updated.observations[0].annotation_status == "human_reviewed_ai"
    assert updated.observations[0].review_id.endswith("ai-fixture-v1")
    assert updated.observations[0].rating == 2 and original.observations[0].rating == 1
    assert updated.observations[1].annotation_status == "human"

def test_prerelease_graph_hides_label_and_unavailable_account(synthetic):
    synthetic["official_accounts"] = [{"id": "acct", "organization_id": "org", "channel": "website",
                                        "url": "https://example.org", "evidence_ids": ["e2"]}]
    synthetic["statements"][0].update(person_id=None, organization_voice=True, account_id="acct")
    synthetic["observations"][0].update(rating=1, annotation_status="ai",
                                        review_id="ai-fixture-v1", available_on="2025-02-17")
    corpus = Corpus.model_validate(synthetic)
    observed = projection(corpus, as_of=date(2025, 1, 15))
    assert not any(node["kind"] == "account" for node in observed["nodes"])
    assert not any(edge["id"] == "statement_issue:o1" for edge in observed["edges"])
    assert source_bundle(corpus, "s1", as_of=date(2025, 1, 15))["statement"]["account_id"] is None
    assert {edge["kind"] for edge in projection(corpus)["edges"]} >= {"operates_account", "statement_issue"}


def test_role_requires_evidence_before_cutoff_and_respects_end(synthetic):
    corpus = Corpus.model_validate(synthetic)
    assert not roles_at(corpus, "p1", "org", JAN, date(2025, 1, 9))
    assert roles_at(corpus, "p1", "org", JAN, date(2025, 1, 10)) == ("r1",)
    end = date(2025, 1, 22)
    assert roles_at(corpus, "p1", "org", end, end) == ("r1",)
    assert not roles_at(corpus, "p1", "org", end, date(2025, 1, 23))


def test_source_query_excludes_future_refs(synthetic):
    synthetic["statements"][0]["evidence_ids"] += ["e2"]
    corpus = Corpus.model_validate(synthetic)
    assert source_bundle(corpus, "s1", as_of=date(2025, 1, 9)) is None
    observed = source_bundle(corpus, "s1", as_of=date(2025, 1, 10))
    assert [item["id"] for item in observed["evidence"]] == ["e1"]
    assert not observed["measurements"]


def test_structural_projection_excludes_stance_and_source_edges(synthetic):
    synthetic["relationships"] = [{
        "id": "r", "organization_id": "org", "source_person_id": "p1",
        "target_organization_id": "org", "relation": "committee_membership",
        "occurred_on": "2025-01-07", "evidence_ids": ["e1"],
    }]
    corpus = Corpus.model_validate(synthetic)
    exported = projection(corpus, as_of=date(2025, 1, 30), structural=True)
    assert [edge["kind"] for edge in exported["edges"]] == ["committee_membership"]
    assert len(exported["elements"]["nodes"]) == 2
    assert [ref["id"] for ref in exported["evidence"]] == ["e1"]


def test_stance_similarity_requires_shared_issues_and_stays_descriptive():
    rows = [sample(actor, 1, i=i, issue_id=issue)
            for actor in ("a", "b") for i in range(2) for issue in ("one", "two", "three")]
    assert stance_similarity(rows)["elements"]["edges"][0]["data"]["properties"]["similarity"] == 1
    assert stance_similarity(rows[:4])["status"] == "insufficient_shared_issue_coverage"


def test_duplicate_variants_do_not_inflate_or_reconcile_conflicting_labels():
    original = sample("a", -1, duplicate_group="dup")
    duplicate = replace(original, observation_id="later", statement_id="other", day=FEB)
    assert canonicalize([original, duplicate]) == ([original], {"duplicate_pair": 1})
    assert canonicalize([original, replace(duplicate, rating=1)]) == ([], {"conflicting_duplicate_pair": 2})
    assert canonicalize([original], ["dup"]) == ([], {"disputed_version_pair": 1})


def test_aggregation_preserves_ordinal_distribution_and_origin_boundary():
    a = sample("a", 2, official=True, roles=("role",))
    b = [sample("b", -1, i=i) for i in range(3)]
    assert aggregate([a, *b])["distribution"] == {-2: 0., -1: .75, 0: 0., 1: 0., 2: .25}
    assert aggregate([a, *b], "equal_actor")["mean_score"] == .5
    assert aggregate([a, *b], "role_aware", {"role": 2})["mean_score"] == pytest.approx(1)
    assert aggregate([a, *b], "official_only")["mean_score"] == 2
    assert aggregate([a, *b])["disagreement_tv"] == 1
    with pytest.raises(ValueError, match="origin"):
        aggregate([a, replace(b[0], origin="human")])


def test_decomposition_reconstructs_each_ordinal_contrast():
    first = [sample("c", -1), sample("exit", 2)]
    second = [sample("c", 1, FEB, i=i) for i in range(2)] + [sample("entry", -2, FEB)]
    out = decompose(first, second)
    result = out["metrics"]["score_mean"]
    assert out["continuing"] == ["c"] and out["newly_observed"] == ["entry"]
    assert out["no_longer_observed"] == ["exit"]
    assert result["observed_change"] == pytest.approx(-.5)
    assert result["within_overlap"] == pytest.approx(7 / 6)
    assert result["weight_overlap"] == 0
    assert result["newly_observed"] == pytest.approx(-2 / 3)
    assert result["no_longer_observed"] == -1
    assert result["matched_equal_change"] == result["fixed_baseline_change"] == 2
    assert all(abs(m["reconstruction_residual"]) < 1e-12 for m in out["metrics"].values())


def test_no_overlap_has_aggregate_but_no_matched_change():
    out = decompose([sample("a", -2)], [sample("b", 1, FEB)])
    assert out["metrics"]["score_mean"]["observed_change"] == 3
    assert out["metrics"]["score_mean"]["matched_equal_change"] is None
    assert decompose([], [sample("b", 1, FEB)])["metrics"]["score_mean"] is None


def test_transition_separates_change_stability_missing_and_composition():
    config = TransitionSettings(bootstrap_trials=100)
    first = [sample(actor, -1, i=i) for actor in "abcd" for i in range(3)]
    stable = [sample(actor, -1, FEB, i=i) for actor in "abcd" for i in range(3)]
    change = [replace(row, rating=1) for row in stable]
    composition = stable + [sample(actor, 1, FEB, i=i) for actor in "efgh" for i in range(3)]
    assert transition(first, stable, config)["status"] == "evidence_supported_stability"
    assert transition(first, change, config)["status"] == "evidence_supported_change"
    assert transition(first, [], config)["status"] == "insufficient_evidence"
    assert transition(first, composition, config)["status"] == "composition_associated_change"


def test_source_leave_out_can_prevent_a_change_claim():
    settings = TransitionSettings(bootstrap_trials=100)
    first = [sample(actor, -1, i=i) for actor in "abcd" for i in range(3)]
    second = [sample(actor, 2 if i == 2 else -1, FEB, i=i) for actor in "abcd" for i in range(3)]
    result = transition(first, second, settings)
    assert result["estimate"] == pytest.approx(1 / 3)
    assert result["status"] == "insufficient_evidence"
    assert result["sensitivity_envelope"][0] == 0.


def test_events_respect_date_issue_and_release(synthetic):
    corpus = Corpus.model_validate(synthetic)
    assert not events_near(corpus, "i1", JAN, as_of=date(2025, 1, 9))
    assert not events_near(corpus, "i2", JAN, as_of=JAN)
    assert events_near(corpus, "i1", JAN, as_of=JAN)[0]["association"] == "temporal_context"


def test_inference_baseline_keeps_abstention_and_nli_separate_from_stance():
    item = InferenceInput(text="Synthetic passage", target="Synthetic target", text_kind="benchmark_text")
    output = nli_decision(item, {"entailment": .1, "neutral": .85, "contradiction": .05}, model_version="fixture")
    assert output.outcome == "native_class" and output.rating is None
    uncertain = item.model_copy(update={"attribution": "uncertain"})
    assert nli_decision(uncertain, {"entailment": .1, "neutral": .85, "contradiction": .05},
                        model_version="fixture").abstention_reason == "uncertain_attribution"
    with pytest.raises(ValidationError):
        InferenceResult(outcome="ordinal", rating=0, model_version="fixture", label_space="ordinal")


def test_native_classifier_preserves_classes_and_flags_unvalidated_inputs():
    class Classifier:
        classes_ = ["AGAINST", "FAVOR", "NONE"]

        def predict_proba(self, values):
            assert values == ["Synthetic target [target_end] Fixture text Fixture context"]
            return [[.05, .15, .80]]

    baseline = NativeTextModel(Classifier(), "fixture", "SemEval", minimum_score=.7)
    item = InferenceInput(text="Fixture text", target="Synthetic target", context="Fixture context",
                          text_kind="benchmark_text", language="en")
    predicted = baseline.predict(item)
    assert predicted.native_label == "NONE" and predicted.epsilon_reason is None
    assert predicted.score_kind == "uncalibrated"
    assert baseline.predict(item.model_copy(update={"language": "hi"})).abstention_reason == "unsupported_language"


def test_controlled_suite_recovers_known_change_and_reproducible_duplicate_result():
    rows = [sample("a", -2), sample("b", 2)]
    runs = run_robustness(rows, trials=3, seed=90)
    assert runs == run_robustness(rows, trials=3, seed=90)
    duplicate = runs["results"]["duplicate_injection"]["methods"]
    assert duplicate["canonical_statement"]["absolute_error_mean_among_answered"] == 0
    assert duplicate["raw_statement"]["absolute_error_mean_among_answered"] > 0
    assert runs["results"]["known_within_change"]["methods"]["uncertainty_gate"]["alert_rate"] == 1
