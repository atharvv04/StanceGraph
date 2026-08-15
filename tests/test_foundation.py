from datetime import date

import duckdb
import pytest
from pydantic import ValidationError

from stancegraph.cli import export_parquet
from stancegraph.corpus import Corpus, annotation_sample
from stancegraph.schema import RoleAssignment, StanceObservation


PAIR = {"id": "o1", "statement_id": "s1", "issue_id": "i1", "evidence_ids": ["e1"]}


@pytest.mark.parametrize("rating", [-2, -1, 0, 1, 2])
def test_ordinal_scale(rating):
    record = StanceObservation(**PAIR, rating=rating, annotation_status="human")
    assert record.rating == rating
    assert record.epsilon_reason is None


@pytest.mark.parametrize("reason", ["irrelevant", "ambiguous", "insufficient_context", "unclear_target"])
def test_epsilon_has_no_numeric_rating(reason):
    record = StanceObservation(**PAIR, epsilon_reason=reason, annotation_status="human")
    assert record.rating is None
    assert record.epsilon_reason == reason


@pytest.mark.parametrize("fields", [
    {"rating": 0},
    {"rating": 3, "annotation_status": "human"},
    {"rating": 1.0, "annotation_status": "human"},
    {"rating": True, "annotation_status": "human"},
    {"rating": 0, "epsilon_reason": "irrelevant", "annotation_status": "human"},
    {"annotation_status": "machine"},
])
def test_invalid_ratings(fields):
    with pytest.raises(ValidationError):
        StanceObservation(**PAIR, **fields)


@pytest.fixture
def synthetic():
    return {
        "cutoff": "2025-01-31",
        "organizations": [{"id": "org", "name": "Synthetic organization"}],
        "persons": [{"id": "p1", "name": "Example Actor", "evidence_ids": ["e1"]}],
        "roles": [{"id": "r1", "organization_id": "org", "title": "Spokesperson"}],
        "role_assignments": [{"id": "ra", "role_id": "r1", "person_id": "p1",
                              "valid_from": "2025-01-03", "valid_until": "2025-01-22",
                              "evidence_ids": ["e1"], "end_evidence_ids": ["e2"]}],
        "documents": [{"id": "d1", "url": "https://example.org/synthetic", "title": "Fixture",
                       "publisher": "Example", "language": "en", "source_type": "official",
                       "published_on": "2025-01-04", "available_on": "2025-01-10",
                       "retrieved_at": "2025-02-01T00:00:00Z", "access_method": "lawful_local_import"}],
        "evidence": [{"id": "e1", "document_id": "d1", "locator": "Synthetic page",
                      "evidence_summary": "Synthetic evidence", "available_on": "2025-01-10"},
                     {"id": "e2", "document_id": "d1", "locator": "Synthetic end notice",
                      "evidence_summary": "Synthetic end", "available_on": "2025-01-23"}],
        "statements": [{"id": "s1", "organization_id": "org", "person_id": "p1",
                        "occurred_on": "2025-01-03", "summary": "Synthetic statement",
                        "evidence_ids": ["e1"], "attribution": "direct_quotation"}],
        "issues": [{"id": "i1", "title": "Example Issue", "proposition": "Example target"},
                   {"id": "i2", "title": "Other Issue", "proposition": "Other target"}],
        "observations": [PAIR, {**PAIR, "id": "o2", "issue_id": "i2", "rating": -2,
                                "annotation_status": "human", "available_on": "2025-01-15"}],
        "relationships": [],
        "external_events": [{"id": "ev", "title": "Synthetic event", "occurred_on": "2025-01-05",
                             "issue_ids": ["i1"], "evidence_ids": ["e1"]}],
    }


def test_snapshot_prevents_backdating_evidence_and_annotation(synthetic):
    corpus = Corpus.model_validate(synthetic)
    before = corpus.snapshot_ids(date(2025, 1, 9))
    assert all(not rows for rows in before.values())
    when_available = corpus.snapshot_ids(date(2025, 1, 10))
    assert when_available["statements"] == ["s1"]
    assert when_available["role_assignments"] == ["ra"]
    assert when_available["external_events"] == ["ev"]
    assert when_available["observations"] == []
    assert corpus.snapshot_ids(date(2025, 1, 15))["observations"] == ["o2"]
    assert corpus.snapshot_ids(date(2025, 1, 22))["role_assignments"] == ["ra"]
    assert corpus.snapshot_ids(date(2025, 1, 23))["role_assignments"] == []


def test_provenance_guard(synthetic):
    synthetic["evidence"][0]["available_on"] = "2025-01-09"
    with pytest.raises(ValidationError, match="precedes document availability"):
        Corpus.model_validate(synthetic)


def test_structure_uses_its_own_release_and_end_evidence(synthetic):
    synthetic["relationships"] = [{
        "id": "s-edge", "organization_id": "org", "source_person_id": "p1",
        "target_organization_id": "org", "relation": "committee_membership",
        "occurred_on": "2025-01-05", "valid_until": "2025-01-22",
        "evidence_ids": ["e1"], "end_evidence_ids": ["e2"],
    }]
    corpus = Corpus.model_validate(synthetic)
    assert corpus.snapshot_ids(date(2025, 1, 9))["relationships"] == []
    assert corpus.snapshot_ids(date(2025, 1, 10))["relationships"] == ["s-edge"]
    assert corpus.snapshot_ids(date(2025, 1, 22))["relationships"] == ["s-edge"]
    assert corpus.snapshot_ids(date(2025, 1, 23))["relationships"] == []


def test_invalid_role_dates():
    with pytest.raises(ValidationError, match="half-open"):
        RoleAssignment(id="ra", role_id="r", person_id="p", valid_from="2025-01-03",
                       valid_until="2025-01-03", evidence_ids=["e1"], end_evidence_ids=["e2"])


def test_multiple_targets_and_pending_annotation_sheet(synthetic):
    corpus = Corpus.model_validate(synthetic)
    assert len(corpus.observations) == 2
    sample = list(annotation_sample(corpus, limit=80))
    assert [row["pair_id"] for row in sample] == ["o1"]
    assert sample[0]["rating"] == sample[0]["epsilon_reason"] == ""


def test_parquet_types_and_round_trip(synthetic, tmp_path):
    corpus = Corpus.model_validate(synthetic)
    export_parquet(corpus, tmp_path)
    with duckdb.connect() as connection:
        records = connection.execute(
            "SELECT id, rating, typeof(available_on) FROM read_parquet(?) ORDER BY id",
            [str(tmp_path / "observations.parquet")],
        ).fetchall()
        assert records == [("o1", None, "DATE"), ("o2", -2, "DATE")]
        assert connection.execute("SELECT count(*) FROM read_parquet(?)",
                                  [str(tmp_path / "relationships.parquet")]).fetchone() == (0,)
