"""Typed statement–proposition inputs and distinct prediction outcomes."""

from dataclasses import dataclass
from typing import Iterable, Literal, Mapping, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .schema import EpsilonReason


class InferenceInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: str = Field(min_length=1)
    target: str = Field(min_length=1)
    context: str = ""
    language: str | None = None
    attribution: Literal["confirmed", "uncertain", "unknown"] = "unknown"
    text_kind: Literal["verbatim", "reported_paraphrase", "researcher_summary", "benchmark_text"]


class InferenceResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["ordinal", "epsilon", "native_class", "abstain"]
    model_version: str = Field(min_length=1)
    label_space: str = Field(min_length=1)
    rating: int | None = Field(default=None, strict=True, ge=-2, le=2)
    zero_subtype: Literal["neutral", "mixed"] | None = None
    epsilon_reason: EpsilonReason | None = None
    native_label: str | None = None
    abstention_reason: Literal["uncertain_attribution", "low_score", "unsupported_language",
                               "unresolved_target", "unsupported_label_space"] | None = None
    score: float | None = Field(default=None, ge=0, le=1)
    score_kind: Literal["uncalibrated", "heldout_calibrated"] | None = None

    @model_validator(mode="after")
    def consistent(self):
        values = {"ordinal": self.rating, "epsilon": self.epsilon_reason,
                  "native_class": self.native_label, "abstain": self.abstention_reason}
        if any((value is not None) != (key == self.outcome) for key, value in values.items()):
            raise ValueError("prediction content must match its outcome")
        if (self.outcome == "ordinal" and self.rating == 0) != (self.zero_subtype is not None):
            raise ValueError("ordinal zero requires a neutral or mixed subtype")
        if (self.score is None) != (self.score_kind is None):
            raise ValueError("score semantics must be explicit")
        return self


class StanceModel(Protocol):
    def predict(self, item: InferenceInput) -> InferenceResult: ...


class ProbabilisticTextClassifier(Protocol):
    classes_: Iterable[str]

    def predict_proba(self, values: list[str]): ...


@dataclass(frozen=True, slots=True)
class NativeTextModel:
    classifier: ProbabilisticTextClassifier
    model_version: str
    label_space: str
    include_target: bool = True
    minimum_score: float = 0.0
    validated_languages: tuple[str, ...] = ("en",)

    def __post_init__(self):
        if not 0 <= self.minimum_score <= 1:
            raise ValueError("minimum_score must be between zero and one")

    def predict(self, item: InferenceInput) -> InferenceResult:
        base = {"model_version": self.model_version, "label_space": self.label_space}
        if item.attribution == "uncertain":
            return InferenceResult(outcome="abstain", abstention_reason="uncertain_attribution", **base)
        if item.language and item.language not in self.validated_languages:
            return InferenceResult(outcome="abstain", abstention_reason="unsupported_language", **base)
        scores = self.classifier.predict_proba([benchmark_input(item, include_target=self.include_target)])[0]
        classes = list(self.classifier.classes_)
        key = max(range(len(classes)), key=lambda index: scores[index])
        score = float(scores[key])
        metadata = {**base, "score": score, "score_kind": "uncalibrated"}
        if score < self.minimum_score:
            return InferenceResult(outcome="abstain", abstention_reason="low_score", **metadata)
        return InferenceResult(outcome="native_class", native_label=str(classes[key]), **metadata)


def nli_decision(item: InferenceInput, scores: Mapping[str, float], *,
                 model_version: str, minimum_score: float = 0.70) -> InferenceResult:
    """Interpret explicitly named NLI scores as native NLI classes or abstain."""
    if set(scores) != {"entailment", "contradiction", "neutral"}:
        raise ValueError("use the checkpoint's documented entailment, contradiction and neutral mapping")
    if any(not 0 <= value <= 1 for value in scores.values()) or not 0 <= minimum_score <= 1:
        raise ValueError("NLI scores and decision threshold must be probabilities")
    settings = {"model_version": model_version, "label_space": "NLI"}
    if item.attribution == "uncertain":
        return InferenceResult(outcome="abstain", abstention_reason="uncertain_attribution", **settings)
    label = max(sorted(scores), key=scores.__getitem__)
    metadata = {**settings, "score": scores[label], "score_kind": "uncalibrated"}
    if scores[label] < minimum_score:
        return InferenceResult(outcome="abstain", abstention_reason="low_score", **metadata)
    return InferenceResult(outcome="native_class", native_label=label, **metadata)


def benchmark_input(item: InferenceInput, *, include_target: bool) -> str:
    text = " ".join((item.text, item.context)).strip()
    return f"{item.target} [target_end] {text}" if include_target else text
