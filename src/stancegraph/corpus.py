from collections import Counter, defaultdict, deque
from datetime import date
from typing import TypeVar

from pydantic import BaseModel, ConfigDict, model_validator

from .schema import (
    Attribution, Document, ExternalEvent, Issue, OfficialAccount, Organization, Person, Provenance,
    Record, Role, RoleAssignment, StanceObservation, Statement, StructuralRelationship,
)

T = TypeVar("T", bound=Record)


def index(records: list[T]) -> dict[str, T]:
    result = {record.id: record for record in records}
    if len(result) != len(records):
        raise ValueError("duplicate record ID")
    return result


def require(keys, records, label):
    for key in keys:
        if key is not None and key not in records:
            raise ValueError(f"unknown {label} ID {key}")


class Corpus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cutoff: date
    organizations: list[Organization]
    persons: list[Person]
    roles: list[Role]
    role_assignments: list[RoleAssignment]
    documents: list[Document]
    evidence: list[Provenance]
    statements: list[Statement]
    issues: list[Issue]
    observations: list[StanceObservation]
    relationships: list[StructuralRelationship]
    external_events: list[ExternalEvent]
    official_accounts: list[OfficialAccount] = []

    @model_validator(mode="after")
    def validate_links(self):
        tables = self.tables()
        organizations = tables["organizations"]
        persons = tables["persons"]
        roles = tables["roles"]
        documents = tables["documents"]
        evidence = tables["evidence"]
        statements = tables["statements"]
        issues = tables["issues"]
        for collection in (
            self.persons, self.role_assignments, self.statements, self.observations,
            self.relationships, self.external_events, self.official_accounts,
        ):
            for row in collection:
                require(row.evidence_ids, evidence, "evidence")
        for document in self.documents:
            if document.published_on and document.published_on > self.cutoff:
                raise ValueError(f"document published after corpus cutoff: {document.id}")
            if document.published_on and document.available_on and document.published_on > document.available_on:
                raise ValueError(f"availability precedes publication: {document.id}")
        for row in self.evidence:
            require([row.document_id], documents, "document")
            document = documents[row.document_id]
            first_available = document.available_on or document.published_on
            if first_available and row.available_on and row.available_on < first_available:
                raise ValueError(f"evidence precedes document availability: {row.id}")
        for row in self.roles:
            require([row.organization_id], organizations, "organization")
        for row in self.organizations:
            require([row.parent_id], organizations, "parent organization")
        for row in self.official_accounts:
            require([row.organization_id], organizations, "account organization")
        for row in self.role_assignments:
            require([row.person_id], persons, "person")
            require([row.role_id], roles, "role")
            require(row.end_evidence_ids, evidence, "role end evidence")
        for row in self.statements:
            require([row.person_id], persons, "person")
            require([row.organization_id], organizations, "organization")
            require([row.account_id], tables["official_accounts"], "official account")
            if row.account_id and tables["official_accounts"][row.account_id].organization_id != row.organization_id:
                raise ValueError(f"account belongs to a different organization: {row.id}")
        for row in self.observations:
            require([row.statement_id], statements, "statement")
            require([row.issue_id], issues, "issue")
            if not set(row.evidence_ids).issubset(statements[row.statement_id].evidence_ids):
                raise ValueError(f"stance evidence must be linked to its canonical statement: {row.id}")
        pairs = {(row.statement_id, row.issue_id) for row in self.observations}
        if len(pairs) != len(self.observations):
            raise ValueError("duplicate statement–issue pair")
        for row in self.relationships:
            require([row.source_person_id, row.target_person_id], persons, "person")
            require([row.organization_id, row.target_organization_id], organizations, "organization")
            require([row.target_document_id], documents, "document")
            require(row.end_evidence_ids, evidence, "relationship end evidence")
        for row in self.external_events:
            require(row.issue_ids, issues, "issue")
        return self

    def tables(self):
        return {
            name: index(getattr(self, name))
            for name in type(self).model_fields if name != "cutoff"
        }

    def snapshot_ids(self, cutoff: date):
        """Return eligible facts as of the end of cutoff day in the corpus calendar."""
        if cutoff > self.cutoff:
            raise ValueError("snapshot cutoff exceeds corpus cutoff")
        available = {row.id for row in self.evidence
                     if row.available_on and row.available_on <= cutoff}
        evidence_documents = {row.document_id for row in self.evidence if row.id in available}
        available_documents = evidence_documents | {
            row.id for row in self.documents if row.available_on and row.available_on <= cutoff
        }

        def supported(row):
            return bool(set(row.evidence_ids) & available)

        persons = {row.id for row in self.persons if supported(row)}
        statements = {row.id for row in self.statements if supported(row)
                      and not row.uncertain_speaker
                      and (row.person_id in persons or row.organization_voice)
                      and (row.occurred_on is None or row.occurred_on <= cutoff)}
        return {
            "evidence": sorted(available),
            "official_accounts": sorted(row.id for row in self.official_accounts if supported(row)),
            "persons": sorted(persons),
            "statements": sorted(statements),
            "observations": sorted(row.id for row in self.observations
                                   if row.statement_id in statements and supported(row)
                                   and row.available_on and row.available_on <= cutoff),
            "role_assignments": sorted(
                row.id for row in self.role_assignments
                if row.person_id in persons and supported(row) and
                ((row.valid_from and row.valid_from <= cutoff and
                  (row.valid_until is None or cutoff < row.valid_until
                   or not set(row.end_evidence_ids) & available))
                 or (row.valid_from is None and row.observed_on == cutoff))
            ),
            "relationships": sorted(
                row.id for row in self.relationships
                if supported(row) and row.source_person_id in persons
                and (row.target_person_id is None or row.target_person_id in persons)
                and (row.target_document_id is None or row.target_document_id in available_documents)
                and row.occurred_on and row.occurred_on <= cutoff
                and (row.valid_until is None or cutoff < row.valid_until
                     or not set(row.end_evidence_ids) & available)
            ),
            "external_events": sorted(
                row.id for row in self.external_events
                if supported(row) and row.occurred_on and row.occurred_on <= cutoff
            ),
        }


def observed_on(statement, evidence, documents):
    dates = [evidence[key].available_on for key in statement.evidence_ids if evidence[key].available_on]
    if not dates:
        dates = [documents[evidence[key].document_id].published_on for key in statement.evidence_ids
                 if documents[evidence[key].document_id].published_on]
    return min(dates, default=None)


def attributable(statement):
    return not statement.uncertain_speaker and statement.attribution != Attribution.JOURNALIST_COMMENTARY


def audit(corpus, discovery):
    tables = corpus.tables()
    evidence, documents, statements = (tables[key] for key in ("evidence", "documents", "statements"))
    selected = [row for row in corpus.statements if attributable(row)]
    by_actor_month, by_actor_issue = defaultdict(Counter), defaultdict(Counter)
    by_issue_month = defaultdict(Counter)
    weeks, months = Counter(), Counter()
    dates = {row.id: observed_on(row, evidence, documents) for row in selected}
    for row in selected:
        day = dates[row.id]
        if day:
            year, week, _ = day.isocalendar()
            weeks[f"{year}-W{week:02}"] += 1
            months[day.isoformat()[:7]] += 1
            by_actor_month[row.person_id or row.organization_id][day.isoformat()[:7]] += 1
    for row in corpus.observations:
        statement = statements[row.statement_id]
        if attributable(statement):
            by_actor_issue[statement.person_id or statement.organization_id][row.issue_id] += 1
            if dates[statement.id]:
                by_issue_month[row.issue_id][dates[statement.id].isoformat()[:7]] += 1
    interactions = defaultdict(set)
    for row in corpus.relationships:
        if row.target_person_id and row.occurred_on:
            pair = tuple(sorted((row.source_person_id, row.target_person_id)))
            interactions[pair].add(row.occurred_on)
    body_hashes = Counter(row.body_sha256 for row in corpus.documents if row.body_sha256)
    groups = Counter(row.duplicate_group for row in selected if row.duplicate_group)
    return {
        "cutoff": corpus.cutoff,
        "discovered_urls": len(discovery),
        "discovery_status": dict(Counter(row["status"] for row in discovery)),
        "retrieved_documents": sum(row["retrieval"] in {"http", "public_index", "lawful_local_import"}
                                   for row in discovery),
        "processed_documents": len(documents),
        "rejected_documents": sum(row["status"] == "rejected" for row in discovery),
        "processed_access_methods": dict(Counter(row.access_method for row in corpus.documents)),
        "source_types": dict(Counter(row.source_type for row in corpus.documents)),
        "publishers": dict(Counter(row.publisher for row in corpus.documents)),
        "languages": dict(Counter(row.language for row in corpus.documents)),
        "canonical_attributable_statements": len(selected),
        "unknown_occurrence_dates": sum(row.occurred_on is None for row in selected),
        "uncertain_or_non_attributable_records": len(corpus.statements) - len(selected),
        "uncertain_non_commentary_speakers": sum(
            row.uncertain_speaker and row.attribution != Attribution.JOURNALIST_COMMENTARY
            for row in corpus.statements
        ),
        "unknown_observation_dates": sum(day is None for day in dates.values()),
        "documents_without_verified_availability": sum(row.available_on is None for row in corpus.documents),
        "attribution_types": dict(Counter(row.attribution for row in corpus.statements)),
        "evidence_variants": dict(Counter(row.variant for row in corpus.evidence)),
        "document_variant_flags": dict(Counter(row.duplicate_kind for row in corpus.documents if row.duplicate_kind)),
        "identical_body_hash_groups": sum(count > 1 for count in body_hashes.values()),
        "potential_statement_duplicate_groups": {key: count for key, count in groups.items() if count > 1},
        "verified_people": {row.id: row.name for row in corpus.persons},
        "role_assignments": dict(Counter(tables["roles"][row.role_id].title for row in corpus.role_assignments)),
        "people_with_statements": dict(Counter(row.person_id for row in selected if row.person_id)),
        "actor_by_month": dict(by_actor_month),
        "actor_by_issue": dict(by_actor_issue),
        "issue_by_month": dict(by_issue_month),
        "weekly": dict(sorted(weeks.items())),
        "monthly": dict(sorted(months.items())),
        "relationship_types": dict(Counter(row.relation for row in corpus.relationships)),
        "person_pair_count": len(interactions),
        "repeated_person_interactions": {"/".join(pair): sorted(days) for pair, days in interactions.items()
                                         if len(days) > 1},
        "external_events": len(corpus.external_events),
        "annotation_candidates": len(corpus.observations),
    }


def annotation_sample(corpus, limit):
    tables = corpus.tables()
    queues = defaultdict(deque)
    for row in sorted(corpus.observations, key=lambda item: item.id):
        statement = tables["statements"][row.statement_id]
        if row.annotation_status != "pending" or not attributable(statement):
            continue
        day = observed_on(statement, tables["evidence"], tables["documents"])
        refs = [tables["evidence"][key] for key in row.evidence_ids]
        docs = [tables["documents"][ref.document_id] for ref in refs]
        issue = tables["issues"][row.issue_id]
        actor = (tables["persons"][statement.person_id].name if statement.person_id else
                 tables["organizations"][statement.organization_id].name)
        stratum = (row.issue_id, day.isoformat()[:7] if day else "unknown", actor,
                   docs[0].language, docs[0].source_type)
        queues[stratum].append({
            "pair_id": row.id, "statement_id": statement.id, "issue": issue.title,
            "target_proposition": issue.proposition, "speaker": actor,
            "availability_or_publication_day": day, "attribution": statement.attribution,
            "language": docs[0].language, "source_type": docs[0].source_type,
            "researcher_summary": statement.summary, "source_url": str(docs[0].url),
            "source_locator": refs[0].locator, "duplicate_group": statement.duplicate_group,
            "rating": "", "epsilon_reason": "", "annotator": "", "notes": "",
        })
    while queues and limit:
        for stratum in sorted(queues):
            yield queues[stratum].popleft()
            limit -= 1
            if not queues[stratum]:
                del queues[stratum]
            if not limit:
                break
