"""Native human annotations for retrospective public discourse releases."""

from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from itertools import combinations
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ReferenceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    actor_id: str
    actor_kind: Literal["person", "organization"]
    claim_id: str
    document_id: str | None = None
    publisher: str | None = None
    day: date
    date_semantics: Literal["debate_occurrence", "recorded_news_event_date"]
    upstream_day: date | None = None
    date_correction_source: str | None = None
    organization: str | None = None
    party_code: str | None = None
    actor_category: str | None = None
    native_label: str
    coder_reference: str | None = None
    locator: str
    source_url: str | None = None
    passage_sha256: str | None = None


class ReferenceWindow(BaseModel):
    id: str
    start: date
    stop: date


class ReferenceCorpus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    dataset_id: str
    source_url: str
    source_version: str
    source_hashes: dict[str, str]
    license: str
    retrieved_on: date
    label_available_on: date | None = None
    language: str
    annotation_origin: Literal["published_human"] = "published_human"
    labels: dict[str, Literal["support", "opposition"]]
    claims: dict[str, str]
    windows: list[ReferenceWindow]
    records: list[ReferenceRecord]

    @model_validator(mode="after")
    def check_records(self):
        if set(self.labels.values()) != {"support", "opposition"}:
            raise ValueError("a reference corpus requires both directional label definitions")
        if len({row.id for row in self.records}) != len(self.records):
            raise ValueError("duplicate upstream observation IDs")
        if any(row.claim_id not in self.claims or row.native_label not in self.labels for row in self.records):
            raise ValueError("unknown reference claim or native label")
        windows = self.windows
        if (len({w.id for w in windows}) != len(windows)
                or any(w.start >= w.stop for w in windows)
                or any(b.start != a.stop for a, b in zip(windows, windows[1:]))):
            raise ValueError("use unique, contiguous, ordered half-open reference windows")
        return self

    @property
    def support_labels(self) -> frozenset[str]:
        return frozenset(label for label, direction in self.labels.items() if direction == "support")


def group_windows(corpus: ReferenceCorpus):
    by_claim = defaultdict(list)
    for row in corpus.records:
        by_claim[row.claim_id].append(row)
    return {
        claim: [[row for row in by_claim[claim] if w.start <= row.day < w.stop] for w in corpus.windows]
        for claim in sorted(corpus.claims)
    }


def eligibility(corpus: ReferenceCorpus, *, min_codes: int = 8, min_actors: int = 3, min_overlap: int = 2):
    panels = []
    for claim, groups in group_windows(corpus).items():
        for index, (a, b) in enumerate(zip(groups, groups[1:])):
            actors_a, actors_b = ({row.actor_id for row in group} for group in (a, b))
            if min(len(a), len(b)) >= min_codes and min(len(actors_a), len(actors_b)) >= min_actors:
                if len(actors_a & actors_b) >= min_overlap:
                    panels.append((claim, index, a, b))
    claims = sorted({p[0] for p in panels}, key=lambda k: sha256(f"{corpus.dataset_id}:{k}".encode()).digest())
    return panels, {claim: ("development" if index % 2 == 0 else "evaluation")
                    for index, claim in enumerate(claims)}


def coverage(corpus: ReferenceCorpus):
    rows = corpus.records
    recurrence = defaultdict(set)
    actor_claim_counts = Counter((r.actor_id, r.claim_id) for r in rows)
    cells = []
    for claim, groups in group_windows(corpus).items():
        for w, group in zip(corpus.windows, groups):
            for actor, count in sorted(Counter(r.actor_id for r in group).items()):
                cells.append({"actor_id": actor, "claim_id": claim, "window_id": w.id, "count": count})
                recurrence[actor, claim].add(w.id)
    panels, splits = eligibility(corpus)
    return {
        "observations": len(rows), "actors": len({r.actor_id for r in rows}),
        "actors_by_kind": dict(Counter(kind for _, kind in {(r.actor_id, r.actor_kind) for r in rows})),
        "organizations": len({r.organization for r in rows if r.organization}),
        "claims": len({r.claim_id for r in rows}),
        "days": len({r.day for r in rows}),
        "first_day": min((r.day for r in rows), default=None),
        "last_day": max((r.day for r in rows), default=None),
        "documents": len({r.document_id for r in rows if r.document_id}),
        "publishers": len({r.publisher for r in rows if r.publisher}),
        "label_counts": dict(Counter(r.native_label for r in rows)),
        "actor_claim_pairs": len(actor_claim_counts),
        "repeated_actor_claim_pairs": sum(v > 1 for v in actor_claim_counts.values()),
        "multiwindow_actor_claim_pairs": sum(len(v) > 1 for v in recurrence.values()),
        "adjacent_actor_claim_recurrences": sum(
            a.id in ws and b.id in ws for ws in recurrence.values() for a, b in zip(corpus.windows, corpus.windows[1:])),
        "actor_claim_window_cells": cells,
        "missing": {field: sum(getattr(r, field) is None for r in rows)
                    for field in ("organization", "party_code", "document_id", "publisher", "source_url",
                                  "passage_sha256", "coder_reference")},
        "out_of_window_observations": sum(not any(w.start <= r.day < w.stop for w in corpus.windows) for r in rows),
        "document_date_corrections": len({r.document_id for r in rows if r.date_correction_source}),
        "independent_structural_edges": 0,
        "eligible_panels": [
            {"claim_id": c, "first": corpus.windows[i].id, "second": corpus.windows[i+1].id,
             "split": splits[c], "codes": [len(a), len(b)],
             "continuing": len({r.actor_id for r in a} & {r.actor_id for r in b})}
            for c, i, a, b in panels],
    }


def signed_edges(rows):
    """Observed actor–claim–native-label counts, with distinct signs on the same dyad."""
    return Counter((r.actor_id, r.claim_id, r.native_label) for r in rows)


def alignment_edges(rows, *, opposing=False):
    """Count shared directional claims once per sign combination per actor pair."""
    authors = defaultdict(set)
    for r in rows:
        authors[r.claim_id, r.native_label].add(r.actor_id)
    pairs = Counter()
    if not opposing:
        for cohort in authors.values():
            pairs.update(combinations(sorted(cohort), 2))
        return pairs
    by_claim = defaultdict(list)
    for (claim, _), cohort in authors.items():
        by_claim[claim].append(cohort)
    for cohorts in by_claim.values():
        if len(cohorts) == 2:
            pairs.update(tuple(sorted((a, b))) for a in cohorts[0] for b in cohorts[1] if a != b)
    return pairs
