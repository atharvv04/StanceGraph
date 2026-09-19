import argparse
import csv
from datetime import date
import json
from pathlib import Path

from .corpus import Corpus, annotation_sample, audit


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
                    encoding="utf-8")


def read_discovery(path, corpus):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    ids = {row["id"] for row in rows}
    if len(ids) != len(rows):
        raise ValueError("discovery IDs must be unique")
    if {row["id"] for row in rows if row["status"] == "processed"} != {
        row.id for row in corpus.documents
    }:
        raise ValueError("processed discovery entries must match corpus documents")
    return rows


def duck_type(field):
    if "anyOf" in field:
        return duck_type(next(item for item in field["anyOf"] if item.get("type") != "null"))
    if "type" not in field and "$ref" in field:
        return "VARCHAR"  # string enums
    if field["type"] == "array":
        return duck_type(field["items"]) + "[]"
    if field.get("format") == "date-time":
        return "TIMESTAMPTZ"
    if field.get("format") == "date":
        return "DATE"
    return {"string": "VARCHAR", "integer": "INTEGER", "boolean": "BOOLEAN"}[field["type"]]


def export_parquet(corpus, output):
    import duckdb

    with duckdb.connect() as connection:
        for name, field in type(corpus).model_fields.items():
            if name == "cutoff":
                continue
            record_model = field.annotation.__args__[0]
            fields = record_model.model_json_schema()["properties"]
            columns = ", ".join(f'"{key}" {duck_type(spec)}' for key, spec in fields.items())
            connection.execute(f'CREATE TABLE "{name}" ({columns})')
            records = getattr(corpus, name)
            if records:
                values = [tuple(record.model_dump(mode="json")[key] for key in fields)
                          for record in records]
                placeholders = ", ".join("?" for _ in fields)
                connection.executemany(f'INSERT INTO "{name}" VALUES ({placeholders})', values)
            connection.execute(f'COPY "{name}" TO (?) (FORMAT PARQUET)',
                               [str(output / f"{name}.parquet")])


def main():
    parser = argparse.ArgumentParser(description="Validate and audit a StanceGraph corpus.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "snapshot", "audit"):
        command = commands.add_parser(name)
        command.add_argument("corpus", type=Path)
        if name == "snapshot":
            command.add_argument("cutoff", type=date.fromisoformat)
        if name == "audit":
            command.add_argument("discovery", type=Path)
            command.add_argument("output", type=Path)
            command.add_argument("--annotation-limit", type=int, default=80, choices=range(1, 101),
                                 metavar="1..100")
    args = parser.parse_args()
    corpus = Corpus.model_validate_json(args.corpus.read_bytes())
    if args.command == "validate":
        print("Valid corpus", corpus.cutoff)
    elif args.command == "snapshot":
        print(json.dumps(corpus.snapshot_ids(args.cutoff), indent=2))
    else:
        discovery = read_discovery(args.discovery, corpus)
        args.output.mkdir(parents=True, exist_ok=True)
        sample = list(annotation_sample(corpus, args.annotation_limit))
        result = audit(corpus, discovery)
        result["annotation_sample_rows"] = len(sample)
        write_json(args.output / "audit.json", result)
        with (args.output / "annotation_sample.csv").open("w", encoding="utf-8", newline="") as stream:
            if sample:
                writer = csv.DictWriter(stream, fieldnames=sample[0].keys())
                writer.writeheader()
                writer.writerows(sample)
        export_parquet(corpus, args.output)
        print(f"{result['processed_documents']} documents, "
              f"{result['canonical_attributable_statements']} attributable statements, "
              f"{len(sample)} pending annotation pairs")


if __name__ == "__main__":
    main()
