"""Build the source-first review, then compare and release the retrospective AI labels."""

import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path
import re
from urllib.parse import urlparse

from stancegraph.annotations import (
    EDITABLE, corpus_fingerprint, excel_text, file_hash, import_sheet, parse_judgment,
    read_sheet, write_sheet,
)
from stancegraph.cli import write_json
from stancegraph.corpus import Corpus
from stancegraph.schema import StanceObservation


ANCHORS = {
    "s001-judiciary": "post-retirement Chief Justices",
    "s003-women": "50% reservation",
    "s005-defection": "lifetime ban",
    "s007-women": "Cabinet positions",
    "s008-expression": "call fellow citizens",
    "s009-expression": "will express their dissent",
    "s010-expression": "Nobody’s family",
    "s016-redress": "justice and relief",
    "s027-exam": "justice",
    "s033-exam": "holistic education reform",
    "s034-fees": "stop its commercialisation",
    "s037-schools": "conduct social audits",
    "s041-expression": "स्टूडेंट्स पर लगे",
    "s041-redress": "एफआईआर",
    "s044-schools": "स्कूलों की स्थिति सुधारने",
    "s045-schools": "सरकारी स्कूलों को",
    "s047-vote": "nationwide agitation",
    "s052-expression": "respect our right",
    "s052-vote": "Every citizen",
    "s054-vote": "the voting rights",
    "s056-expression": "crush dissent",
    "s059-youth": "raise their voices",
    "s060-vote": "extended support",
    "s061-vote": "free and fair",
    "s063-youth": "an entire generation",
    "s064-participation": "Adding one more",
    "s065-vote": "necessary to ensure",
    "s066-expression": "allowed to criticise",
    "s068-vote": "they appeared cheerful",
    "s069-schools": "to set the school",
    "s070-expression": "to make sure the volunteers",
    "s071-schools": "people at the ground",
    "s073-participation": "Our focus right now",
    "s079-redress": "एक करोड़ के मुआवजे",
    "s080-exam": "the responsibility and accountability",
    "s081-expression": "all the cases to be retrieved",
    "s081-redress": "all the cases to be retrieved",
    "s082-youth": "go to the most village",
    "s084-vote": "is working entirely",
    "s085-expression": "Thousands of peaceful",
}
INDEX_EDITION_URLS = {
    "d121": ("https://www.loksatta.com/desh-videsh/"
             "cockroach-janta-party-protest-update-ashutosh-ranka-latest-statement-on-political-"
             "agitation-kvg-85-6262162/lite/"),
}


def snapshot_files(work):
    names = ("http", "http-all", "http-add", "m1-cjp-http", "m2-cjp-http")
    return {p.stem: p for name in names for p in (work / name / "snapshots").glob("*.txt")}


def excerpt(text, anchor):
    start = text.casefold().find(anchor.casefold()) if anchor else 0
    if start < 0:
        raise ValueError(f"could not locate evidence anchor {anchor!r}")
    matches = list(re.finditer(r"\S+", text))
    first = next(i for i, word in enumerate(matches) if word.end() > start)
    first = max(0, first - 4)
    return text[matches[first].start():matches[min(first + 19, len(matches) - 1)].end()]


def prepare(template, output, work, reviewed_on):
    _, packet = read_sheet(template)
    capture_file = output / "public_index_spans.json"
    public = json.loads(capture_file.read_text(encoding="utf-8"))
    files = snapshot_files(work)
    manual = output / "independent_decisions.tsv"
    rows, links = [], {}
    for record in manual.read_text(encoding="utf-8-sig").splitlines():
        pair, decision, source, line, rationale = record.split("\t")
        protected = packet[pair]
        index_capture = public.get(source, {}).get(line)
        if index_capture:
            span = index_capture
            locator = f"Publisher page in public index, line {line}"
            receipt = capture_file
        else:
            receipt = files[source]
            body = receipt.read_text(encoding="utf-8-sig").splitlines()[int(line) - 1]
            span = excerpt(body, ANCHORS.get(pair))
            locator = f"Extracted source text, line {line}"
        reason = decision[2:] if decision.startswith("e:") else ""
        values = dict.fromkeys(EDITABLE, "")
        values.update(
            rating="" if reason else decision, epsilon_reason=reason,
            attribution_check="uncertain" if protected["attribution_requires_confirmation"] else "confirmed",
            evidence_source_id=source, evidence_span=excel_text(span),
            evidence_locator=locator, notes=rationale,
        )
        rows.append({**protected, **values})
        links[pair] = {"source_id": source, "exact_span": span, "locator": locator,
                       "capture": receipt.as_posix(), "sha256": file_hash(receipt),
                       "indexed": bool(index_capture),
                       "edition_url": INDEX_EDITION_URLS.get(source)}
    if len(packet) != len(rows) or set(packet) != {row["pair_id"] for row in rows}:
        raise ValueError("source-first decisions must cover all frozen packet rows once")
    sheet = output / "independent_ai_review.csv"
    if sheet.exists():
        if list(read_sheet(sheet)[1].values()) != rows:
            raise ValueError("frozen source-first CSV differs from the evidence inputs")
    else:
        write_sheet(sheet, rows)
    import_sheet(template, sheet)
    write_json(output / "independent_ai_receipt.json", {
        "stage": "source_first_ai_review", "label_origin": "ai", "reviewed_on": reviewed_on,
        "model_identity": "OpenAI Codex assistant, GPT-6 family; exact serving checkpoint unavailable",
        "template_sha256": file_hash(template), "review_sha256": file_hash(sheet), "links": links,
    })


def signature(judgment):
    return (judgment["rating"], judgment["zero_subtype"], judgment["epsilon_reason"])


def agreement(a, b):
    ids = sorted(a.keys() & b.keys())
    pairs = [(signature(a[key]), signature(b[key])) for key in ids]
    counts_a, counts_b = (Counter(pair[i] for pair in pairs) for i in (0, 1))
    n = len(ids)
    exact = sum(first == second for first, second in pairs)
    expected = sum(counts_a[v] * counts_b[v] for v in counts_a) / n**2 if n else None
    numeric = [(x[0], y[0]) for x, y in pairs if x[0] is not None and y[0] is not None]
    return {
        "overlap": n, "exact": exact, "exact_fraction": exact / n if n else None,
        "cohen_kappa": (exact / n - expected) / (1 - expected) if n and expected < 1 else None,
        "ordinal_overlap": len(numeric),
        "ordinal_mae": sum(abs(x - y) for x, y in numeric) / len(numeric) if numeric else None,
        "epsilon_agreement": sum((x[0] is None) == (y[0] is None) for x, y in pairs),
        "epsilon_matrix_numeric_epsilon": [[sum((x[0] is None) == i and (y[0] is None) == j
                                                  for x, y in pairs) for j in (False, True)]
                                          for i in (False, True)],
        "attribution_agreement": sum(a[key]["attribution_check"] == b[key]["attribution_check"] for key in ids),
        "disagreements": [key for key in ids if signature(a[key]) != signature(b[key])],
    }


def load_prior(template, path):
    columns, frozen = read_sheet(template)
    incoming, proposed = read_sheet(path)
    if incoming != columns or proposed.keys() != frozen.keys():
        raise ValueError(f"supplied sheet identities differ from the frozen packet: {path}")
    invalid = {}
    valid = {}
    candidates = {}
    for key, row in proposed.items():
        if any(row[field] != frozen[key][field] for field in columns if field not in EDITABLE):
            raise ValueError(f"protected packet field changed: {key}")
        try:
            judge = parse_judgment(row)
            if judge is not None:
                valid[key] = judge
        except ValueError as exc:
            invalid[key] = str(exc)
        rating = row["rating"].strip()
        epsilon = row["epsilon_reason"].strip()
        subtype = row["zero_subtype"].strip()
        if not rating and not epsilon:
            continue
        if (bool(rating) == bool(epsilon) or
                rating and rating not in {"-2", "-1", "0", "1", "2", "+1", "+2"} or
                epsilon and epsilon not in {"irrelevant", "ambiguous", "insufficient_context", "unclear_target"} or
                (rating == "0") != (subtype in {"neutral", "mixed"})):
            raise ValueError(f"invalid candidate rating/epsilon/subtype: {key}")
        candidates[key] = {
            "rating": int(rating) if rating else None, "zero_subtype": subtype or None,
            "epsilon_reason": epsilon or None, "attribution_check": row["attribution_check"] or None,
        }
    return valid, invalid, candidates


def release(root, output, work):
    template = root / "annotation_packet.csv"
    sheet = output / "independent_ai_review.csv"
    receipt_path = output / "independent_ai_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if file_hash(sheet) != receipt["review_sha256"] or file_hash(template) != receipt["template_sha256"]:
        raise ValueError("source-first decisions or packet changed after preparation")
    independent = import_sheet(template, sheet)
    _, frozen = read_sheet(template)
    corpus = Corpus.model_validate_json((root.parent / "corpus.json").read_bytes())
    if {row["corpus_sha256"] for row in frozen.values()} != {corpus_fingerprint(corpus)}:
        raise ValueError("annotation packet references a different corpus")
    draft_file = root / "stancegraph_ai_annotation_draft.csv"
    checked_file = root / "stancegraph_ai_source_checked.csv"
    draft, draft_invalid, draft_candidates = load_prior(template, draft_file)
    checked, checked_invalid, _ = load_prior(template, checked_file)
    comparisons = {"draft": agreement(independent, draft_candidates),
                   "source_checked": agreement(independent, checked)}
    files = snapshot_files(work)
    indexed = json.loads((output / "public_index_spans.json").read_text(encoding="utf-8"))
    prior_spans = {}
    for name, reviews in (("draft", draft), ("source_checked", checked)):
        prior_spans[name] = {}
        for key, review in reviews.items():
            source = review["evidence_source_id"]
            span = review["evidence_span"].lstrip("'")
            texts = list(indexed.get(source, {}).values())
            if source in files:
                texts.append(files[source].read_text(encoding="utf-8-sig"))
            prior_spans[name][key] = ("empty" if not span else "unavailable" if not texts else
                                      "matched" if any(" ".join(span.split()) in " ".join(t.split())
                                                       for t in texts) else "unmatched")
    tables = corpus.tables()
    rows = []
    observations = []
    for item in corpus.observations:
        if item.id not in independent:
            observations.append(item)
            continue
        review = independent[item.id]
        link = receipt["links"][item.id]
        statement = tables["statements"][item.statement_id]
        if statement.uncertain_speaker and review["rating"] is not None:
            raise ValueError(f"unresolved underlying attribution: {item.id}")
        relevant = [key for key in statement.evidence_ids
                    if tables["evidence"][key].document_id == review["evidence_source_id"]]
        if not relevant or file_hash(Path(link["capture"])) != link["sha256"]:
            raise ValueError(f"source evidence changed or is not linked: {item.id}")
        number = link["locator"].split()[-1]
        if link["indexed"]:
            exact = indexed[link["source_id"]][number] == link["exact_span"]
        else:
            original_lines = Path(link["capture"]).read_text(encoding="utf-8-sig").splitlines()
            exact = link["exact_span"] in original_lines[int(number) - 1]
        if not exact or review["evidence_span"] != excel_text(link["exact_span"]):
            raise ValueError(f"invalid exact source span: {item.id}")
        label = item.model_dump()
        label.update(
            {key: review[key] for key in ("rating", "zero_subtype", "epsilon_reason")},
            annotation_status="ai", available_on=receipt["reviewed_on"], evidence_ids=relevant,
            review_id=f"cjp-m2-source-first:{receipt['review_sha256'][:16]}:{item.id}",
            review_packet_sha256=receipt["template_sha256"],
        )
        observations.append(StanceObservation.model_validate(label))
        rows.append({
            **{key: value for key, value in frozen[item.id].items() if key not in EDITABLE},
            **{key: (str(value) if key == "rating" and value is not None else excel_text(value))
               for key, value in review.items()},
            "label_origin": "ai", "reviewed_on": receipt["reviewed_on"],
            "evidence_rendering": "exact_source_passage_may_include_reporter_narration",
            "decision_lineage": label["review_id"],
            "draft_category": display(draft_candidates.get(item.id)),
            "source_checked_category": display(checked.get(item.id)),
            "adjudication": "Source-first decision retained after comparison; " + review["notes"],
            "draft_disagrees": item.id in comparisons["draft"]["disagreements"],
            "checked_disagrees": item.id in comparisons["source_checked"]["disagreements"],
        })
    content = corpus.model_dump()
    organization = next((item.id for item in corpus.organizations if item.id == "cjp"), None)
    if organization is not None:
        account_url = "https://www.cockroachjantaparty.org/"
        official_docs = {doc.id for doc in corpus.documents if doc.source_type == "official"
                         and urlparse(str(doc.url)).hostname == urlparse(account_url).hostname}
        refs = [ref.id for ref in corpus.evidence if ref.document_id in official_docs]
        if refs:
            account = "cjp-public-website"
            content["official_accounts"] = [{"id": account, "organization_id": organization,
                                               "channel": "website", "url": account_url, "evidence_ids": refs}]
            for statement in content["statements"]:
                if (statement["organization_id"] == organization and statement["organization_voice"]
                        and bool(set(statement["evidence_ids"]) & set(refs))):
                    statement["account_id"] = account
    released = Corpus.model_validate({**content, "observations": observations})
    target = output / "adjudicated_ai_review.csv"
    if target.exists():
        if list(read_sheet(target)[1].values()) != [{k: str(v) for k, v in row.items()} for row in rows]:
            raise ValueError("adjudicated release exists with different content")
    else:
        write_sheet(target, rows)
    write_json(output.parent / "corpus_ai.json", released.model_dump(mode="json"))
    write_json(output / "review_audit.json", {
        "input_sha256": {p.name: file_hash(p) for p in (template, sheet, draft_file, checked_file)},
        "comparisons": comparisons, "prior_invalid": {"draft": draft_invalid, "source_checked": checked_invalid},
        "prior_spans": prior_spans, "prior_span_totals": {k: dict(Counter(v.values())) for k, v in prior_spans.items()},
        "final_count": len(rows), "ratings": dict(Counter(
            j["rating"] for j in independent.values() if j["rating"] is not None)),
        "epsilon": dict(Counter(j["epsilon_reason"] for j in independent.values() if j["epsilon_reason"])),
        "source_checked_sensitivity_by_issue": {
            issue: agreement(
                {key: j for key, j in independent.items() if frozen[key]["issue_id"] == issue}, checked)
            for issue in sorted({row["issue_id"] for row in frozen.values()})
        },
    })
    print(json.dumps({"final": len(rows), "comparisons": comparisons}, ensure_ascii=False))


def display(judgment):
    if judgment is None:
        return ""
    rating, subtype, epsilon = signature(judgment)
    return str(epsilon or subtype or rating)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "release"])
    parser.add_argument("--reviewed-on", default=date.today().isoformat())
    parser.add_argument("--input", type=Path, default=Path("data/cjp-m1/annotation"))
    parser.add_argument("--output", type=Path, default=Path("data/cjp-m2/annotation"))
    parser.add_argument("--work", type=Path, default=Path("work"))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.input / "annotation_packet.csv", args.output, args.work, args.reviewed_on)
    else:
        release(args.input, args.output, args.work)


if __name__ == "__main__":
    main()
