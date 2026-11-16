"""Small deterministic interactive perturbations on fully synthetic records."""

from dataclasses import replace
from random import Random

from pydantic import BaseModel, ConfigDict, Field

from .change import TransitionSettings, decompose, transition
from .measurement import canonicalize
from .robustness import synthetic_periods


class LabParameters(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = Field(default=617, ge=0, le=2**32 - 1, strict=True)
    reobserved_actor_replacements: int = Field(default=0, ge=0, le=8, strict=True)
    contribution_multiplier: int = Field(default=1, ge=1, le=6, strict=True)
    copies_per_selected_statement: int = Field(default=0, ge=0, le=6, strict=True)
    missing_fraction: float = Field(default=0.0, ge=0.0, le=.90, allow_inf_nan=False)
    rating_noise_probability: float = Field(default=0.0, ge=0.0, le=.60, allow_inf_nan=False)
    known_change_actors: int = Field(default=0, ge=0, le=8, strict=True)
    change_margin: float = Field(default=.20, ge=.05, le=.45, allow_inf_nan=False)


def run_lab(settings: LabParameters, *, include_trace: bool = False):
    profiles = {f"fixture-{i}": (1, 2, 2) if i < 4 else (-2, -1, -1) for i in range(8)}
    rng = Random(settings.seed)
    first, followup = synthetic_periods(profiles, rng, 0)
    actors = sorted({row.actor_id for row in first})
    affected = set(actors[-settings.known_change_actors:]) if settings.known_change_actors else set()
    # Preserve the initial/deliberate phase before adding any observation-process changes.
    ideal_after = [replace(row, rating=2 if row.rating < 1 else -2) if row.actor_id in affected else row
                   for row in followup]
    reference = decompose(first, ideal_after, "equal_actor")["metrics"]["p_ge_1"]["matched_equal_change"]
    switched = set(rng.sample(actors, settings.reobserved_actor_replacements))
    measured = [
        replace(row, actor_id=f"newly-visible-{row.actor_id}", rating=-row.rating)
        if row.actor_id in switched else row for row in ideal_after
    ]
    trace = []
    if include_trace:
        trace.extend(trace_changes(followup, ideal_after, "injected_change"))
        trace.extend(trace_changes(ideal_after, measured, "speaker_replacement"))
    weighted = [row for row in measured if row.actor_id == actors[0]]
    added = [replace(row, observation_id=f"{row.observation_id}-speech-{n}",
                     statement_id=f"{row.statement_id}-speech-{n}",
                     document_id=f"{row.document_id}-speech-{n}")
             for row in weighted for n in range(1, settings.contribution_multiplier)]
    measured.extend(added)
    kept = [row for row in measured if rng.random() >= settings.missing_fraction]
    noisy = [replace(row, rating=-row.rating) if rng.random() < settings.rating_noise_probability
             else row for row in kept]
    if include_trace:
        trace.extend(trace_changes([], added, "extra_contribution"))
        trace.extend(trace_changes(measured, kept, "removed"))
        trace.extend(trace_changes(kept, noisy, "label_change"))
    measured = noisy
    repeated = [row for row in measured if row.rating > 0]
    copies = [replace(row, observation_id=f"{row.observation_id}-copy-{n}")
              for row in repeated for n in range(settings.copies_per_selected_statement)]
    measured.extend(copies)
    if include_trace:
        trace.extend(trace_changes([], copies, "duplicate"))
    canonical, removed = canonicalize(measured)
    computed = {
        "raw_statements": decompose(first, measured), "canonical_statements": decompose(first, canonical),
        "equal_actor": decompose(first, canonical, "equal_actor"),
    }
    for result in computed.values():
        for field in ("profiles_first", "profiles_second"):
            del result[field]
    reviewed = transition(first, canonical, TransitionSettings(
        margin=settings.change_margin, seed=settings.seed, bootstrap_trials=200))
    return {
        "schema_version": "1.1", "data_kind": "synthetic_demonstration", "parameters": settings.model_dump(),
        "reference_matched_support_shift": reference, "changed_fixture_actors": sorted(affected),
        "counts": {"first": len(first), "second_raw": len(measured), "second_canonical": len(canonical),
                   "deduplication": removed},
        "methods": computed, "assessment": reviewed,
        "interpretation": "Replacements change which synthetic speakers are observed; membership was not inferred.",
        **({"trace": trace} if include_trace else {}),
    }


def trace_changes(before, after, stage):
    """Describe actual synthetic rows at adjacent steps in the execution order."""
    a = {row.observation_id: (row.actor_id, row.rating) for row in before}
    b = {row.observation_id: (row.actor_id, row.rating) for row in after}
    return [{"id": key, "stage": stage, "before": a.get(key), "after": b.get(key)}
            for key in sorted(a.keys() | b.keys()) if a.get(key) != b.get(key)]
