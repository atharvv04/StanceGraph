"""Export audited research data and serve local graph/evidence queries."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date
from pathlib import Path

from .change import decompose, events_near, transition
from .cli import write_json
from .corpus import Corpus
from .descriptive import actor_timeline, attention
from .measurement import measurements, monthly
from .projections import projection, stance_similarity
from .robustness import run_robustness


def source_bundle(corpus: Corpus, statement_id: str, *, as_of: date | None = None):
    tables = corpus.tables()
    row = tables["statements"][statement_id]
    eligible = corpus.snapshot_ids(as_of) if as_of else None
    if eligible is not None and statement_id not in eligible["statements"]:
        return None
    def present(field, key):
        return eligible is None or key in eligible[field]

    evidence = [tables["evidence"][key] for key in row.evidence_ids if present("evidence", key)]
    statement = row.model_dump(mode="json")
    statement["evidence_ids"] = [ref.id for ref in evidence]
    if row.account_id and not present("official_accounts", row.account_id):
        statement["account_id"] = None
    return {
        "schema_version": "1.0", "as_of": as_of.isoformat() if as_of else None,
        "statement": statement,
        "evidence": [{**ref.model_dump(mode="json"),
                      "document": tables["documents"][ref.document_id].model_dump(mode="json")}
                     for ref in evidence],
        "measurements": [{**pair.model_dump(mode="json"),
                          "evidence_ids": [key for key in pair.evidence_ids if present("evidence", key)]}
                         for pair in corpus.observations
                         if pair.statement_id == statement_id and present("observations", pair.id)],
    }


def month_sequence(first, last):
    year, month = map(int, first.split("-"))
    while f"{year:04d}-{month:02d}" <= last:
        yield f"{year:04d}-{month:02d}"
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def comparisons(rows, corpus, role_factors=None):
    between = defaultdict(list)
    for row in rows:
        between[row.organization_id, row.issue_id].append(row)
    result = []
    for (org, issue), items in sorted(between.items()):
        groups = defaultdict(list)
        for row in items:
            groups[row.day.isoformat()[:7]].append(row)
        months = list(month_sequence(min(groups), max(groups)))
        for first, second in zip(months, months[1:]):
            a, b = groups.get(first, []), groups.get(second, [])
            assessed = transition(a, b)
            events = (events_near(corpus, issue, date.fromisoformat(second + "-01"), as_of=corpus.cutoff)
                      if assessed["status"] in {"evidence_supported_change", "composition_associated_change"} else [])
            result.append({
                "organization_id": org, "issue_id": issue, "months": [first, second],
                "counts": [len(a), len(b)], "assessment": assessed, "events": events,
                "decomposition": {
                    method: result_compact(decompose(a, b, method, role_factors if method == "role_aware" else None))
                    for method in ("statement", "equal_actor", "role_aware", "official_only")
                },
            })
    return result


def result_compact(comparison):
    return {k: v for k, v in comparison.items() if k not in {"profiles_first", "profiles_second"}}


def export(corpus: Corpus, out: Path, origin, disputed, role_factors=None):
    rows, exclusions = measurements(corpus, origin=origin, disputed_groups=disputed)
    alternative, alt_exclusions = measurements(corpus, origin=origin, axis="availability",
                                               disputed_groups=disputed)
    trajectory = monthly(rows, role_factors)
    changes = comparisons(rows, corpus, role_factors)
    sensitivity = comparisons(alternative, corpus, role_factors)
    all_graph = projection(corpus)
    structure = projection(corpus, structural=True)
    known = projection(corpus, as_of=corpus.cutoff)
    by_org = defaultdict(list)
    for row in rows:
        by_org[row.organization_id].append(row)
    sim = {"projection": "descriptive_stance_similarity",
           "projections_by_organization": {org: stance_similarity(items) for org, items in sorted(by_org.items())}}
    dyad_days = defaultdict(set)
    for item in corpus.relationships:
        if item.target_person_id and item.occurred_on:
            dyad = tuple(sorted((item.source_person_id, item.target_person_id)))
            dyad_days[dyad].add(item.occurred_on)
    exports = {
        "corpus_overview": {
            "corpus_cutoff": corpus.cutoff, "label_origin": origin,
            "entity_counts": {k: len(v) for k, v in corpus.tables().items()},
            "published_label_statuses": dict(Counter(row.annotation_status for row in corpus.observations)),
            "measurement_exclusions_and_counts": exclusions,
            "availability_axis_exclusions_and_counts": alt_exclusions,
            "documents_by_source_type": dict(Counter(doc.source_type for doc in corpus.documents)),
            "documents_by_language": dict(Counter(doc.language for doc in corpus.documents)),
            "assessment_counts": dict(Counter(row["assessment"]["status"] for row in changes)),
            "role_factors": role_factors or {},
            "evidence_scope": "observed_public_discourse", "disputed_groups": disputed,
            "structural_dyads": len(dyad_days),
            "structural_dyads_on_multiple_dates": sum(len(days) > 1 for days in dyad_days.values()),
            "community_detection": {"status": "not_run", "reason": "requires a separate coverage assessment"},
        },
        "graph_retrospective": all_graph, "graph_as_of_corpus_cutoff": known,
        "graph_documented_structure": structure, "graph_stance_similarity": sim,
        "issue_attention": attention(corpus, collapse_versions=True), "actor_timeline": actor_timeline(corpus),
        "measurements": [asdict(row) for row in rows], "monthly_trajectories": trajectory,
        "window_comparisons": changes, "availability_axis_comparisons": sensitivity,
        "source_evidence": [source_bundle(corpus, statement.id) for statement in corpus.statements],
    }
    for name, content in exports.items():
        write_json(out / f"{name}.json", {
            "schema_version": "1.0", "data_kind": "observed_corpus",
            "label_origin": origin, "content": content,
        })
    return rows, exports["corpus_overview"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    describe = commands.add_parser("describe")
    describe.add_argument("output", type=Path)
    describe.add_argument("--origin", choices=["ai", "human", "machine", "human_reviewed_ai"], required=True)
    describe.add_argument("--disputed-group", action="append", default=[])
    describe.add_argument("--role-factor", action="append", default=[], metavar="ROLE_ID=WEIGHT")
    describe.add_argument("--controlled-trials", type=int, default=0)
    query = commands.add_parser("query")
    query.add_argument("output", type=Path)
    query.add_argument("--statement")
    query.add_argument("--as-of", type=date.fromisoformat)
    query.add_argument("--structural", action="store_true")
    args = parser.parse_args()
    corpus = Corpus.model_validate_json(args.corpus.read_bytes())
    if args.command == "query":
        if args.statement and args.structural:
            parser.error("select a statement evidence query or a structural graph")
        payload = (source_bundle(corpus, args.statement, as_of=args.as_of) if args.statement
                   else projection(corpus, as_of=args.as_of, structural=args.structural))
        write_json(args.output, payload)
        return
    factors = {key: float(value) for key, value in (entry.split("=", 1) for entry in args.role_factor)}
    if factors.keys() - corpus.tables()["roles"].keys():
        parser.error("role factors must refer to known role IDs")
    rows, summary = export(corpus, args.output, args.origin, args.disputed_group, factors)
    if args.controlled_trials:
        write_json(args.output / "controlled_robustness.json", run_robustness(
            [row for row in rows if not row.organization_voice], trials=args.controlled_trials))
    print(summary)


if __name__ == "__main__":
    main()
