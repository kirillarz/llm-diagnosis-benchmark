"""Evaluate diagnostic model responses against a fixed dataset snapshot."""

import argparse
import csv
import json
import re
import sys
from decimal import Decimal
from pathlib import Path


RAW_FIELDS = (
    "id", "model", "top1", "top2", "top3", "raw_response", "latency_ms",
    "cost_usd", "status",
)
TOP_FIELDS = ("top1", "top2", "top3")
STATUSES = ("ok", "abstained", "parse_error", "api_error")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def reject_json_constant(value):
    raise ValueError(f"{value} is not a JSON value")


def read_dataset(path, limit):
    references = {}
    with path.open("rb") as source:
        for line_number, raw_line in enumerate(source, 1):
            location = f"{path}:{line_number}"
            if not raw_line.strip():
                raise ValueError(f"{location}: blank JSONL line")
            try:
                record = json.loads(raw_line.decode("utf-8"), parse_constant=reject_json_constant)
            except ValueError as error:
                raise ValueError(f"{location}: invalid JSON: {error}") from error
            if not isinstance(record, dict):
                raise ValueError(f"{location}: expected a JSON object")
            for field in ("id", "input_text", "output_text"):
                value = record.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{location}: {field} must be a non-empty string")
            case_id = record["id"]
            if case_id in references:
                raise ValueError(f"{location}: duplicate id {case_id!r}")
            references[case_id] = record["output_text"]
    return dict(list(references.items())[:limit]) if limit is not None else references


def csv_rows(path, required_fields):
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source, strict=True)
        line_number = 1
        try:
            header = next(reader, [])
            missing = [field for field in required_fields if field not in header]
            if missing:
                raise ValueError(f"{path}:1: missing CSV columns: {', '.join(missing)}")
            if len(set(header)) != len(header):
                raise ValueError(f"{path}:1: duplicate CSV column names")

            while True:
                line_number = reader.line_num + 1
                cells = next(reader, None)
                if cells is None:
                    break
                location = f"{path}:{line_number}"
                if len(cells) != len(header):
                    raise ValueError(f"{location}: expected {len(header)} CSV cells")
                yield location, dict(zip(header, cells))
        except (csv.Error, UnicodeError) as error:
            raise ValueError(f"{path}:{line_number}: invalid CSV: {error}") from error


def read_measurements(row, location):
    latency = row["latency_ms"]
    cost = row["cost_usd"]
    if latency and not re.fullmatch(r"[0-9]+", latency):
        raise ValueError(f"{location}: latency_ms must be a non-negative integer")
    if cost and not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", cost):
        raise ValueError(f"{location}: cost_usd must be a non-negative decimal")
    return int(latency) if latency else None, Decimal(cost) if cost else None


def read_raw(path, references):
    model = None
    rows = {}
    for location, row in csv_rows(path, RAW_FIELDS):
        row_model = row["model"]
        case_id = row["id"]
        status = row["status"]
        hypotheses = tuple(row[field] for field in TOP_FIELDS)
        if not row_model or any(character.isspace() for character in row_model):
            raise ValueError(f"{location}: invalid model identifier")
        if model is None:
            model = row_model
        if row_model != model:
            raise ValueError(f"{location}: expected model {model!r}, got {row_model!r}")
        if case_id not in references:
            raise ValueError(f"{location}: id {case_id!r} is not in the selected dataset")
        if case_id in rows:
            raise ValueError(f"{location}: duplicate key {(case_id, model)!r}")
        if status not in STATUSES:
            raise ValueError(f"{location}: invalid status {status!r}")
        if status == "ok":
            if not hypotheses[0] or (hypotheses[2] and not hypotheses[1]):
                raise ValueError(f"{location}: hypotheses must start at top1 and have no gaps")
            if any(value and not value.strip() for value in hypotheses):
                raise ValueError(f"{location}: hypotheses must not contain only whitespace")
        elif any(hypotheses):
            raise ValueError(f"{location}: hypotheses must be empty for status {status!r}")
        latency, cost = read_measurements(row, location)
        rows[case_id] = {
            "status": status,
            "hypotheses": hypotheses,
            "latency_ms": latency,
            "cost_usd": cost,
        }
    if model is None:
        raise ValueError(f"{path}: expected at least one diagnostic row")
    return model, rows


def read_diagnostics(paths, references):
    diagnostics = {}
    model_paths = {}
    for path in paths:
        model, rows = read_raw(path, references)
        if model in diagnostics:
            raise ValueError(f"{path}: model {model!r} is already present in {model_paths[model]}")
        diagnostics[model] = rows
        model_paths[model] = path
    return diagnostics, model_paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset.jsonl"))
    parser.add_argument("--raw", action="append", type=Path, required=True)
    parser.add_argument("--limit", type=positive_int)
    parser.add_argument("--metrics", type=Path, default=Path("results/metrics.csv"))
    args = parser.parse_args(argv)

    try:
        references = read_dataset(args.dataset, args.limit)
        diagnostics, _ = read_diagnostics(args.raw, references)
    except (ValueError, OSError) as error:
        print(f"Evaluation error: {error}", file=sys.stderr)
        return 1
    print(f"Validated {len(references)} cases and {len(diagnostics)} diagnostic models.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
