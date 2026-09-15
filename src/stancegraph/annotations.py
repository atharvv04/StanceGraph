"""Independent human review packets and explicit adjudication."""

import argparse
import csv
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .corpus import Corpus, attributable
from .schema import EpsilonReason


EDITABLE = (
    "rating", "zero_subtype", "epsilon_reason", "attribution_check", "evidence_source_id",
    "evidence_span", "evidence_locator", "notes",
)


class Judgment(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    rating: int | None = Field(default=None, strict=True, ge=-2, le=2)
    zero_subtype: Literal["neutral", "mixed"] | None = None
    epsilon_reason: EpsilonReason | None = None
    attribution_check: Literal["confirmed", "uncertain", "incorrect", "unverifiable"]
    evidence_source_id: str = Field(min_length=1)
    evidence_span: str = Field(max_length=300)
    evidence_locator: str = Field(min_length=1)
    notes: str = ""

    @model_validator(mode="after")
    def validate_review(self):
        if (self.rating is None) == (self.epsilon_reason is None):
            raise ValueError("provide exactly one rating or epsilon reason")
        if (self.rating == 0) != (self.zero_subtype is not None):
            raise ValueError("zero requires neutral or mixed; other ratings leave subtype blank")
        if self.rating is not None and (self.attribution_check != "confirmed" or not self.evidence_span):
            raise ValueError("numeric ratings require confirmed attribution and supporting source text")
        if self.attribution_check != "confirmed" and self.epsilon_reason != EpsilonReason.INSUFFICIENT_CONTEXT:
            raise ValueError("unverified attribution requires insufficient_context and an explanation")
        if self.epsilon_reason is not None and not self.notes:
            raise ValueError("explain why the stance is unusable")
        return self


def excel_text(value):
    """Protect CSV text originating outside the annotation workflow from formula execution."""
    value = str(value or "")
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")) else value


def read_sheet(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = tuple(reader.fieldnames or ())
        if len(columns) != len(set(columns)) or "pair_id" not in columns:
            raise ValueError(f"invalid CSV header in {path}")
        rows = {}
        for row in reader:
            if None in row or None in row.values() or not row["pair_id"] or row["pair_id"] in rows:
                raise ValueError(f"malformed row or duplicate pair ID on line {reader.line_num}")
            rows[row["pair_id"]] = row
    return columns, rows


def write_sheet(path, rows):
    if not rows:
        raise ValueError("no annotation rows to export")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def packet(corpus, context, version, pilot_ids):
    tables = corpus.tables()
    issue_rules = context["issues"]
    statements = tables["statements"]
    rows = []
    corpus_hash = corpus_fingerprint(corpus)
    for pair in sorted(corpus.observations, key=lambda item: item.id):
        statement = statements[pair.statement_id]
        if pair.annotation_status != "pending" or (pair.id not in pilot_ids and not attributable(statement)):
            continue
        issue = tables["issues"][pair.issue_id]
        rule = issue_rules[issue.id]
        refs = [tables["evidence"][key] for key in statement.evidence_ids]
        docs = [tables["documents"][ref.document_id] for ref in refs]
        excerpt = context.get("statements", {}).get(statement.id, {})
        excerpt_source = excerpt.get("source_id", "")
        if excerpt_source and excerpt_source not in {doc.id for doc in docs}:
            raise ValueError(f"unlinked excerpt source for {statement.id}")
        if bool(excerpt_source) != bool(excerpt.get("text")):
            raise ValueError(f"source excerpt must identify both its text and source for {statement.id}")
        actor = (tables["persons"][statement.person_id].name if statement.person_id else
                 tables["organizations"][statement.organization_id].name)
        fields = {
            "pair_id": pair.id, "dataset_version": version, "corpus_sha256": corpus_hash,
            "batch": "milestone_0" if pair.id in pilot_ids else "targeted_extension",
            "statement_id": statement.id, "issue_id": issue.id, "issue": issue.title,
            "target_proposition": rule["proposition"], "labeling_boundary": rule["boundary"],
            "speaker": actor, "statement_attribution": statement.attribution,
            "attribution_requires_confirmation": "yes" if statement.uncertain_speaker else "",
            "occurred_on": statement.occurred_on, "source_available_on": refs[0].available_on,
            "statement_text": excerpt.get("text") or statement.summary,
            "text_kind": "source_excerpt" if excerpt_source else "researcher_summary_check_source",
            "excerpt_source_id": excerpt_source,
            "context": excerpt.get("context") or refs[0].evidence_summary,
            "pair_review_note": context.get("pair_notes", {}).get(pair.id, ""),
            "source_language": docs[0].language, "primary_source_id": docs[0].id,
            "primary_source_url": str(docs[0].url), "source_locator": refs[0].locator,
            "other_sources": " | ".join(dict.fromkeys(
                f"{doc.id} {str(doc.url)}" for doc in docs[1:] if doc.id != docs[0].id)),
            "duplicate_group": statement.duplicate_group,
        }
        rows.append({**{key: excel_text(value) for key, value in fields.items()},
                     **dict.fromkeys(EDITABLE, "")})
    if pilot_ids - {row["pair_id"] for row in rows}:
        raise ValueError("pending pilot pairs are missing from the reviewed packet")
    return rows


def parse_judgment(row):
    fields = {key: row[key].strip() for key in EDITABLE}
    if not any(fields.values()):
        return None
    value = fields["rating"]
    if value and value not in {"-2", "-1", "0", "1", "2", "+1", "+2"}:
        raise ValueError("rating must be a whole number from -2 to +2")
    fields["rating"] = int(value) if value else None
    fields["zero_subtype"] = fields["zero_subtype"] or None
    fields["epsilon_reason"] = fields["epsilon_reason"] or None
    result = Judgment.model_validate(fields)
    allowed = {row["primary_source_id"], *(item.split()[0] for item in row["other_sources"].split(" | ") if item)}
    if result.evidence_source_id not in allowed:
        raise ValueError("choose an evidence source ID listed on the packet row")
    return result.model_dump(mode="json")


def import_sheet(template, submitted):
    ref_columns, reference = read_sheet(template)
    columns, rows = read_sheet(submitted)
    if columns != ref_columns or rows.keys() != reference.keys():
        raise ValueError("preserve the packet columns and all unique pair IDs")
    readonly = set(ref_columns) - set(EDITABLE)
    reviews = {}
    problems = []
    for key, row in rows.items():
        try:
            if any(row[name] != reference[key][name] for name in readonly):
                raise ValueError("a protected packet field changed; re-open the CSV with text columns")
            judgment = parse_judgment(row)
            if judgment is not None:
                reviews[key] = judgment
        except (ValueError, ValidationError) as exc:
            problems.append(f"{key}: {exc}")
    if problems:
        raise ValueError("\n".join(problems))
    return reviews


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def corpus_fingerprint(corpus):
    fields = {"official_accounts"} if not corpus.official_accounts else set()
    return sha256(corpus.model_dump_json(exclude_none=True, exclude=fields).encode()).hexdigest()


def export_comparison(template, first, second):
    _, rows = read_sheet(template)
    if not first["reviewer"] or not second["reviewer"] or first["reviewer"] == second["reviewer"]:
        raise ValueError("two distinct reviewers are required")
    digest = file_hash(template)
    if any(review.get("stage") != "review" or review["template_sha256"] != digest
           or set(review["reviews"]) != set(rows)
           for review in (first, second)):
        raise ValueError("complete both independent reviews against the same frozen packet")
    result = []
    for key, row in rows.items():
        decisions = {
            f"{label}_{field}": str(value) if field == "rating" and value is not None else excel_text(value)
            for label, review in (("a", first), ("b", second))
            for field, value in Judgment.model_validate(review["reviews"][key]).model_dump(mode="json").items()
        }
        result.append({**{name: value for name, value in row.items() if name not in EDITABLE},
                       **decisions, **dict.fromkeys(EDITABLE, "")})
    return result


def publish(corpus, comparison, adjudication):
    columns, rows = read_sheet(comparison)
    corpus_hash = corpus_fingerprint(corpus)
    if (not {"a_rating", "b_rating"}.issubset(columns) or
        any(row["corpus_sha256"] != corpus_hash for row in rows.values()) or
        adjudication.get("stage") != "adjudicate" or
        adjudication["template_sha256"] != file_hash(comparison) or
        set(adjudication["reviews"]) != set(rows)):
        raise ValueError("publish only complete adjudication against the matching corpus and comparison")
    tables = corpus.tables()
    if not set(rows).issubset(tables["observations"]):
        raise ValueError("comparison includes pair IDs outside the corpus")
    content = corpus.model_dump(mode="json")
    for row in content["observations"]:
        if row["id"] not in rows:
            continue
        if row["annotation_status"] != "pending":
            raise ValueError(f"review would replace an existing label: {row['id']}")
        judgment = Judgment.model_validate(adjudication["reviews"][row["id"]])
        statement = tables["statements"][row["statement_id"]]
        if statement.uncertain_speaker and judgment.rating is not None:
            raise ValueError(f"resolve underlying attribution before publishing a rating: {row['id']}")
        evidence = [key for key in statement.evidence_ids
                    if tables["evidence"][key].document_id == judgment.evidence_source_id]
        if not evidence:
            raise ValueError(f"adjudication references unrelated evidence: {row['id']}")
        row.update(annotation_status="human", available_on=adjudication["reviewed_on"],
                   rating=judgment.rating, zero_subtype=judgment.zero_subtype,
                   epsilon_reason=judgment.epsilon_reason, evidence_ids=evidence)
    return Corpus.model_validate(content)


def publish_human_reviewed_ai(corpus, template, completed, *, reviewed_on: date, human_review_code: str):
    """Apply an identified human review to a separate copy of completed AI observations."""
    if not human_review_code.strip():
        raise ValueError("identify the human review event with a nonempty code")
    reviews = import_sheet(template, completed)
    if not reviews:
        raise ValueError("no human decisions to apply")
    tables = corpus.tables()
    if reviews.keys() - tables["observations"].keys():
        raise ValueError("human review includes unknown observation IDs")
    _, rows = read_sheet(template)
    digest = file_hash(completed)
    packet_digest = file_hash(template)
    content = corpus.model_dump()
    for record in content["observations"]:
        key = record["id"]
        if key not in reviews:
            continue
        original = tables["observations"][key]
        row = rows[key]
        if row["statement_id"] != original.statement_id or row["issue_id"] != original.issue_id:
            raise ValueError(f"the frozen statement–issue identity differs: {key}")
        if original.annotation_status != "ai" or reviewed_on < original.available_on:
            raise ValueError(f"human review requires an available AI-assessed pair: {key}")
        if original.review_packet_sha256 and original.review_packet_sha256 != packet_digest:
            raise ValueError(f"human review template is not the AI assessment's frozen packet: {key}")
        judgment = Judgment.model_validate(reviews[key])
        statement = tables["statements"][original.statement_id]
        if statement.uncertain_speaker and judgment.rating is not None:
            raise ValueError(f"resolve underlying attribution before publishing a rating: {key}")
        selected = [ref for ref in statement.evidence_ids
                    if tables["evidence"][ref].document_id == judgment.evidence_source_id]
        if not selected:
            raise ValueError(f"human review references unrelated evidence: {key}")
        record.update(
            annotation_status="human_reviewed_ai", available_on=reviewed_on,
            rating=judgment.rating, zero_subtype=judgment.zero_subtype,
            epsilon_reason=judgment.epsilon_reason, evidence_ids=selected,
            review_id=f"human-review:{human_review_code}:{digest}:{original.review_id}",
        )
    return Corpus.model_validate(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("export")
    for name in ("corpus", "context", "pilot", "output"):
        create.add_argument(name, type=Path)
    create.add_argument("--version", required=True)
    for name in ("review", "adjudicate"):
        ingest = sub.add_parser(name)
        for path in ("template", "submitted", "output"):
            ingest.add_argument(path, type=Path)
        ingest.add_argument("--reviewer", required=True)
        ingest.add_argument("--date", type=date.fromisoformat, required=True)
    compare = sub.add_parser("compare")
    for name in ("template", "first", "second", "output"):
        compare.add_argument(name, type=Path)
    final = sub.add_parser("publish")
    for name in ("corpus", "comparison", "adjudication", "output"):
        final.add_argument(name, type=Path)
    assisted = sub.add_parser("publish-human-reviewed-ai")
    for name in ("corpus", "template", "submitted", "output"):
        assisted.add_argument(name, type=Path)
    assisted.add_argument("--reviewer", required=True)
    assisted.add_argument("--date", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    if args.command == "export":
        corpus = Corpus.model_validate_json(args.corpus.read_bytes())
        context = json.loads(args.context.read_text(encoding="utf-8-sig"))
        _, original = read_sheet(args.pilot)
        rows = packet(corpus, context, args.version, set(original))
        write_sheet(args.output, rows)
        print(f"Exported {len(rows)} pending pairs ({len(original)} from Milestone 0)")
        return
    if args.command == "compare":
        first, second = (json.loads(path.read_text(encoding="utf-8")) for path in (args.first, args.second))
        write_sheet(args.output, export_comparison(args.template, first, second))
        return
    if args.command in {"publish", "publish-human-reviewed-ai"}:
        corpus = Corpus.model_validate_json(args.corpus.read_bytes())
        if args.command == "publish":
            decisions = json.loads(args.adjudication.read_text(encoding="utf-8"))
            result = publish(corpus, args.comparison, decisions)
        else:
            result = publish_human_reviewed_ai(
                corpus, args.template, args.submitted, reviewed_on=args.date, human_review_code=args.reviewer)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(result.model_dump_json(indent=2, exclude_none=True) + "\n")
        return
    template_columns, baseline = read_sheet(args.template)
    is_comparison = {"a_rating", "b_rating"}.issubset(template_columns)
    if is_comparison != (args.command == "adjudicate"):
        raise ValueError("independent review and adjudication require their respective templates")
    reviews = import_sheet(args.template, args.submitted)
    if args.command == "adjudicate" and set(reviews) != set(baseline):
        raise ValueError("finish every adjudication row before publishing")
    if not args.reviewer.strip():
        raise ValueError("provide a nonempty reviewer code")
    if args.output.exists():
        raise FileExistsError(f"choose a new output to preserve the prior review: {args.output}")
    record = {"stage": args.command, "reviewer": args.reviewer.strip(), "reviewed_on": args.date.isoformat(),
              "template_sha256": file_hash(args.template), "reviews": reviews}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(f"Validated {len(reviews)} human rows; {len(baseline) - len(reviews)} pending")


if __name__ == "__main__":
    main()
