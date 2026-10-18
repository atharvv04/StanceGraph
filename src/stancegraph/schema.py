from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, HttpUrl, model_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(min_length=1)


class Organization(Record):
    name: str
    founded_on: date | None = None
    parent_id: str | None = None


class Person(Record):
    name: str
    # Identity evidence can postdate the first report of a statement.
    evidence_ids: list[str] = Field(min_length=1)


class Role(Record):
    organization_id: str
    title: str


class OfficialAccount(Record):
    organization_id: str
    channel: Literal["website", "social"]
    url: HttpUrl
    evidence_ids: list[str] = Field(min_length=1)


class Provenance(Record):
    document_id: str
    locator: str = Field(min_length=1)
    evidence_summary: str = Field(min_length=1)
    available_on: date | None = None
    variant: Literal["primary", "exact_repeat", "reported_repeat", "translation", "corroboration"] = "primary"


class RoleAssignment(Record):
    role_id: str
    person_id: str
    valid_from: date | None = None
    valid_until: date | None = None  # exclusive
    observed_on: date | None = None
    evidence_ids: list[str] = Field(min_length=1)
    end_evidence_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_interval(self):
        if (self.valid_until is not None) != bool(self.end_evidence_ids):
            raise ValueError("record a role end together with its own availability evidence")
        if self.valid_from and self.valid_until and self.valid_from >= self.valid_until:
            raise ValueError("role validity must be a nonempty half-open interval")
        if self.observed_on and (
            (self.valid_from and self.observed_on < self.valid_from)
            or (self.valid_until and self.observed_on >= self.valid_until)
        ):
            raise ValueError("role observation must fall within the claimed validity")
        return self


class Document(Record):
    url: HttpUrl
    title: str
    publisher: str
    language: str
    source_type: Literal["official", "news", "public_social", "public_record"]
    published_on: date | None = None
    available_on: date | None = None
    retrieved_at: AwareDatetime
    access_method: Literal["http", "public_index", "lawful_local_import"]
    body_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    duplicate_cluster: str | None = None
    duplicate_kind: Literal["same_page", "translation", "syndication", "possible_syndication"] | None = None


class Attribution(StrEnum):
    DIRECT_QUOTATION = "direct_quotation"
    REPORTED_PARAPHRASE = "reported_paraphrase"
    OFFICIAL_TEXT = "official_text"
    JOURNALIST_COMMENTARY = "journalist_commentary"


class Statement(Record):
    organization_id: str
    person_id: str | None = None
    organization_voice: bool = False
    occurred_on: date | None = None
    summary: str
    evidence_ids: list[str] = Field(min_length=1)
    attribution: Attribution
    uncertain_speaker: bool = False
    duplicate_group: str | None = None
    account_id: str | None = None

    @model_validator(mode="after")
    def validate_speaker(self):
        attributed = int(self.person_id is not None) + int(self.organization_voice)
        if attributed > 1 or (not attributed and not self.uncertain_speaker):
            raise ValueError("identify one speaker or explicitly mark attribution uncertain")
        if self.attribution == Attribution.JOURNALIST_COMMENTARY and attributed:
            raise ValueError("journalist commentary cannot be attributed to the organization")
        if self.account_id and not self.organization_voice:
            raise ValueError("an official account must speak as the organization")
        return self


class Issue(Record):
    title: str
    proposition: str


class EpsilonReason(StrEnum):
    IRRELEVANT = "irrelevant"
    AMBIGUOUS = "ambiguous"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    UNCLEAR_TARGET = "unclear_target"


class StanceObservation(Record):
    statement_id: str
    issue_id: str
    rating: int | None = Field(default=None, strict=True, ge=-2, le=2)
    zero_subtype: Literal["neutral", "mixed"] | None = None
    epsilon_reason: EpsilonReason | None = None
    annotation_status: Literal["pending", "human", "machine", "ai", "human_reviewed_ai"] = "pending"
    evidence_ids: list[str] = Field(min_length=1)
    available_on: date | None = None
    review_id: str | None = None
    review_packet_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_rating(self):
        values = int(self.rating is not None) + int(self.epsilon_reason is not None)
        if values != int(self.annotation_status != "pending"):
            raise ValueError("pending labels must be empty; completed labels require one rating or epsilon")
        if self.zero_subtype is not None and self.rating != 0:
            raise ValueError("zero subtype requires a numeric rating of zero")
        if self.annotation_status == "pending" and self.available_on is not None:
            raise ValueError("a pending rating has no availability date")
        if self.annotation_status in {"ai", "human_reviewed_ai"}:
            if not self.review_id or not self.available_on:
                raise ValueError("AI-assisted labels require review provenance and availability")
            if self.rating == 0 and self.zero_subtype is None:
                raise ValueError("AI-assisted zero requires a neutral or mixed subtype")
        return self


class StructuralRelationship(Record):
    organization_id: str
    source_person_id: str
    target_person_id: str | None = None
    target_organization_id: str | None = None
    target_document_id: str | None = None
    relation: Literal["committee_membership", "zonal_assignment", "joint_press_briefing",
                      "coorganizer", "cosponsor", "cosignatory", "direct_interaction",
                      "joint_public_action", "party_affiliation"]
    occurred_on: date | None = None
    valid_until: date | None = None
    evidence_ids: list[str] = Field(min_length=1)
    end_evidence_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_relation(self):
        if sum(value is not None for value in (
            self.target_person_id, self.target_organization_id, self.target_document_id
        )) != 1:
            raise ValueError("choose exactly one structural endpoint")
        if self.source_person_id == self.target_person_id:
            raise ValueError("self relationships are unsupported")
        if self.relation == "cosignatory" and self.target_document_id is None:
            raise ValueError("cosignature requires a document endpoint")
        if self.relation in {"committee_membership", "zonal_assignment", "party_affiliation"} and self.target_organization_id is None:
            raise ValueError("organizational membership requires an organization endpoint")
        if (self.valid_until is not None) != bool(self.end_evidence_ids):
            raise ValueError("record a relationship end together with its own availability evidence")
        if self.occurred_on and self.valid_until and self.occurred_on >= self.valid_until:
            raise ValueError("relationship validity must be a nonempty half-open interval")
        return self


class ExternalEvent(Record):
    title: str
    occurred_on: date | None = None
    issue_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(min_length=1)
