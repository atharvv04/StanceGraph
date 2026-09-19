"""Descriptive ordinal measurement on canonical, attributable public statements."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from itertools import combinations
from math import isfinite
from typing import Iterable, Literal, Mapping

from .corpus import Corpus, attributable

RATINGS = (-2, -1, 0, 1, 2)
THRESHOLDS = (-1, 0, 1, 2)
Origin = Literal["human", "ai", "human_reviewed_ai", "machine"]
Policy = Literal["statement", "equal_actor", "role_aware", "official_only"]


@dataclass(frozen=True, slots=True)
class Measurement:
    observation_id: str
    statement_id: str
    organization_id: str
    actor_id: str
    issue_id: str
    day: date
    rating: int
    origin: Origin
    publisher: str
    document_id: str
    official: bool = False
    organization_voice: bool = False
    roles: tuple[str, ...] = ()
    duplicate_group: str | None = None

    def __post_init__(self):
        if type(self.rating) is not int or self.rating not in RATINGS:
            raise ValueError("a measurement requires one of the five ordinal scores")


def roles_at(corpus: Corpus, person_id: str, organization_id: str, day: date,
             evidence_cutoff: date) -> tuple[str, ...]:
    """Use independently documented intervals or exact-day observed assignments."""
    tables = corpus.tables()
    return _roles_at(corpus, tables, person_id, organization_id, day, evidence_cutoff)


def _roles_at(corpus, tables, person_id, organization_id, day, evidence_cutoff):
    evidence = tables["evidence"]
    def known(ids):
        return any(evidence[key].available_on is not None and
                   evidence[key].available_on <= evidence_cutoff for key in ids)

    result = set()
    for row in corpus.role_assignments:
        if row.person_id != person_id or tables["roles"][row.role_id].organization_id != organization_id:
            continue
        if not known(row.evidence_ids):
            continue
        if row.valid_from is None:
            if row.observed_on == day:
                result.add(row.role_id)
        elif row.valid_from <= day and (row.valid_until is None or day < row.valid_until
                                       or not known(row.end_evidence_ids)):
            result.add(row.role_id)
    return tuple(sorted(result))


def measurements(corpus: Corpus, *, origin: Origin, as_of: date | None = None,
                 reviewed_through: date | None = None, axis: Literal["occurrence", "availability"] = "occurrence",
                 disputed_groups: Iterable[str] = ()) -> tuple[list[Measurement], dict[str, int]]:
    if axis not in ("occurrence", "availability"):
        raise ValueError("unknown temporal axis")
    if as_of is not None and reviewed_through is not None:
        raise ValueError("retrospective label cutoff and historical snapshots are separate")
    tables = corpus.tables()
    available = {key: set(values) for key, values in corpus.snapshot_ids(as_of or corpus.cutoff).items()}
    tally = Counter()
    rows = []
    for item in corpus.observations:
        statement = tables["statements"][item.statement_id]
        if item.annotation_status != origin:
            tally["other_origin_or_pending"] += 1
            continue
        if (as_of is not None and item.id not in available["observations"]) or (
                reviewed_through is not None and
                (item.available_on is None or item.available_on > reviewed_through)):
            tally["label_unavailable"] += 1
            continue
        if item.rating is None:
            tally[f"epsilon:{item.epsilon_reason}"] += 1
            continue
        if not attributable(statement) or statement.id not in available["statements"]:
            tally["attribution_unavailable"] += 1
            continue
        refs = [tables["evidence"][key] for key in item.evidence_ids if key in available["evidence"]]
        if not refs:
            tally["evidence_unavailable"] += 1
            continue
        # Availability axis uses the earliest eligible source for this canonical statement.
        first_public = min(
            tables["evidence"][key].available_on for key in statement.evidence_ids
            if key in available["evidence"]
        )
        day = statement.occurred_on if axis == "occurrence" else first_public
        if day is None:
            tally["date_unknown"] += 1
            continue
        ref = min(refs, key=lambda row: (row.available_on, row.id))
        document = tables["documents"][ref.document_id]
        role_ids = (_roles_at(corpus, tables, statement.person_id, statement.organization_id,
                              statement.occurred_on, as_of or corpus.cutoff)
                    if statement.person_id and statement.occurred_on else ())
        rows.append(Measurement(
            item.id, statement.id, statement.organization_id,
            statement.person_id or statement.organization_id,
            item.issue_id, day, item.rating, origin, document.publisher, document.id,
            document.source_type == "official", statement.organization_voice, role_ids,
            statement.duplicate_group,
        ))
    retained, duplicate_audit = canonicalize(rows, disputed_groups)
    tally.update(duplicate_audit)
    tally["numeric_measurements"] = len(retained)
    return retained, dict(tally)


def canonicalize(rows: Iterable[Measurement], disputed_groups: Iterable[str] = ()):
    disputed = set(disputed_groups)
    groups = defaultdict(list)
    tally = Counter()
    for row in rows:
        if row.duplicate_group in disputed:
            tally["disputed_version_pair"] += 1
            continue
        groups[(row.organization_id, row.actor_id, row.issue_id,
                row.duplicate_group or row.statement_id, row.origin)].append(row)
    kept = []
    for duplicates in groups.values():
        if len({row.rating for row in duplicates}) != 1:
            tally["conflicting_duplicate_pair"] += len(duplicates)
            continue
        kept.append(min(duplicates, key=lambda row: (row.day, row.observation_id, row.document_id)))
        tally["duplicate_pair"] += len(duplicates) - 1
    return sorted(kept, key=lambda row: (row.day, row.observation_id)), dict(tally)


def actor_profiles(rows: Iterable[Measurement], policy: Policy = "statement",
                   role_factors: Mapping[str, float] | None = None):
    rows = list(rows)
    if policy not in {"statement", "equal_actor", "role_aware", "official_only"}:
        raise ValueError("unknown aggregation policy")
    if role_factors is not None and policy != "role_aware":
        raise ValueError("role factors apply only to the role-aware policy")
    if len({(row.organization_id, row.issue_id, row.origin) for row in rows}) > 1:
        raise ValueError("aggregate one organization, issue and label origin at a time")
    factors = role_factors or {}
    if any(not isfinite(value) or value <= 0 for value in factors.values()):
        raise ValueError("role factors must be positive finite values")
    groups = defaultdict(list)
    for row in rows:
        if policy != "official_only" or row.official:
            groups[row.actor_id].append(row)
    profiles = {}
    for actor, items in sorted(groups.items()):
        weights = [sum(factors.get(role, 1.0) for role in row.roles) / len(row.roles)
                   if policy == "role_aware" and row.roles else 1.0 for row in items]
        counts = {rating: sum(weight for row, weight in zip(items, weights) if row.rating == rating)
                  for rating in RATINGS}
        total = sum(weights)
        profiles[actor] = {
            "distribution": [value / total for value in counts.values()],
            "weight": total / len(items) if policy == "role_aware" else
                      1.0 if policy == "equal_actor" else total,
            "evidence": len({row.statement_id for row in items}),
            "documents": sorted({row.document_id for row in items}),
            "publishers": sorted({row.publisher for row in items}),
            "roles": sorted({role for row in items for role in row.roles}),
        }
    return profiles


def aggregate(rows: Iterable[Measurement], policy: Policy = "statement",
              role_factors: Mapping[str, float] | None = None):
    profiles = actor_profiles(rows, policy, role_factors)
    if not profiles:
        return {"actors": 0, "evidence": 0, "documents": 0, "distribution": None,
                "mean_score": None, "disagreement_tv": None}
    total = sum(row["weight"] for row in profiles.values())
    dist = [sum(p["weight"] * p["distribution"][i] for p in profiles.values()) / total
            for i in range(len(RATINGS))]
    distances = [sum(abs(x - y) for x, y in zip(a["distribution"], b["distribution"])) / 2
                 for a, b in combinations(profiles.values(), 2)]
    return {
        "actors": len(profiles),
        "evidence": sum(profile["evidence"] for profile in profiles.values()),
        "documents": len({doc for p in profiles.values() for doc in p["documents"]}),
        "distribution": dict(zip(RATINGS, dist)),
        "mean_score": sum(rating * value for rating, value in zip(RATINGS, dist)),
        "disagreement_tv": sum(distances) / len(distances) if distances else None,
        "actor_profiles": profiles,
    }


def monthly(rows: Iterable[Measurement], role_factors: Mapping[str, float] | None = None):
    groups = defaultdict(list)
    for row in rows:
        key = (row.organization_id, row.issue_id, row.day.isoformat()[:7], row.origin)
        groups[(*key, "organization", row.organization_id)].append(row)
        if not row.organization_voice:
            groups[(*key, "person", row.actor_id)].append(row)
        for role in row.roles:
            groups[(*key, "role", role)].append(row)
    return [
        {"organization_id": org, "issue_id": issue, "month": month, "label_origin": origin,
         "level": level, "entity": entity, "policies": {
             policy: aggregate(items, policy, role_factors if policy == "role_aware" else None)
             for policy in ("statement", "equal_actor", "role_aware", "official_only")
         }}
        for (org, issue, month, origin, level, entity), items in sorted(groups.items())
    ]
