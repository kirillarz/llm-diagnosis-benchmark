"""Evaluate diagnostic model responses against a fixed dataset snapshot."""

import argparse
import csv
import json
import os
import re
import sys
import tempfile
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import median


RAW_FIELDS = (
    "id", "model", "top1", "top2", "top3", "raw_response", "latency_ms",
    "cost_usd", "status",
)
TOP_FIELDS = ("top1", "top2", "top3")
STATUSES = ("ok", "abstained", "parse_error", "api_error")
REVIEW_FIELDS = ("reference", "hypothesis", "decision")
METRICS_FIELDS = (
    "model", "scoring_mode", "n_expected", "n_ok", "n_abstained",
    "n_parse_error", "n_api_error", "n_missing", "n_common", "top1_accuracy",
    "top3_accuracy", "mrr_at_3", "abstention_rate", "n_latency",
    "latency_median_ms", "n_cost", "cost_total_usd",
)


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


def normalize(value):
    return " ".join(value.split()).casefold()


def read_review(path):
    decisions = {}
    if path is None:
        return decisions
    for location, row in csv_rows(path, REVIEW_FIELDS):
        pair = normalize(row["reference"]), normalize(row["hypothesis"])
        if not all(pair):
            raise ValueError(f"{location}: reference and hypothesis must be non-empty")
        if pair in decisions:
            raise ValueError(f"{location}: duplicate review pair {pair!r}")
        decision = row["decision"]
        if decision not in ("match", "no_match"):
            raise ValueError(f"{location}: invalid review decision {decision!r}")
        decisions[pair] = decision
    return decisions


def common_cases(references, diagnostics):
    return [
        case_id for case_id in references
        if all(case_id in rows and rows[case_id]["status"] in ("ok", "abstained")
               for rows in diagnostics.values())
    ]


def compare_hypotheses(reference, hypotheses):
    normalized_reference = normalize(reference)
    exact_rank = None
    candidates = []
    seen = set()
    for rank, hypothesis in enumerate(hypotheses, 1):
        normalized = normalize(hypothesis)
        candidate = None
        if normalized and normalized not in seen:
            seen.add(normalized)
            if normalized == normalized_reference:
                exact_rank = rank
            else:
                candidate = hypothesis
        candidates.append(candidate)
    return exact_rank, candidates


def match_rank(reference, exact_rank, candidates, decisions):
    normalized_reference = normalize(reference)
    for rank, candidate in enumerate(candidates, 1):
        if rank == exact_rank:
            return rank
        if candidate is not None and decisions.get((normalized_reference, normalize(candidate))) == "match":
            return rank
    return None


def compare_cases(references, diagnostics, common, decisions):
    ranks = {}
    for model, rows in diagnostics.items():
        for case_id in common:
            row = rows[case_id]
            if row["status"] == "ok":
                reference = references[case_id]
                exact_rank, candidates = compare_hypotheses(reference, row["hypotheses"])
                ranks[case_id, model] = match_rank(reference, exact_rank, candidates, decisions)
    return ranks


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def model_metrics(diagnostics, common, ranks, n_expected, scoring_mode):
    for model, rows in diagnostics.items():
        counts = Counter(row["status"] for row in rows.values())
        match_ranks = [ranks[case_id, model] for case_id in common if ranks.get((case_id, model))]
        latencies = [row["latency_ms"] for row in rows.values() if row["latency_ms"] is not None]
        costs = [row["cost_usd"] for row in rows.values() if row["cost_usd"] is not None]
        n_common = len(common)
        yield (
            model, scoring_mode, n_expected, *(counts[status] for status in STATUSES),
            n_expected - len(rows), n_common,
            ratio(match_ranks.count(1), n_common),
            ratio(len(match_ranks), n_common),
            ratio(sum(1 / rank for rank in match_ranks), n_common),
            ratio(counts["abstained"], counts["ok"] + counts["abstained"]),
            len(latencies), median(latencies) if latencies else None,
            len(costs), format(sum(costs), "f") if costs else None,
        )


def check_metrics_path(path):
    if path.exists() and (not path.is_file() or path.stat().st_size):
        raise ValueError(f"{path}: metrics destination is already in use; choose a new path")


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, mode="w", encoding="utf-8", newline="", delete=False
        ) as destination:
            temporary_path = Path(destination.name)
            writer = csv.writer(destination)
            writer.writerow(header)
            writer.writerows(rows)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset.jsonl"))
    parser.add_argument("--raw", action="append", type=Path, required=True)
    parser.add_argument("--limit", type=positive_int)
    parser.add_argument("--metrics", type=Path, default=Path("results/metrics.csv"))
    parser.add_argument("--review", type=Path)
    args = parser.parse_args(argv)

    try:
        references = read_dataset(args.dataset, args.limit)
        diagnostics, _ = read_diagnostics(args.raw, references)
        decisions = read_review(args.review)
        check_metrics_path(args.metrics)
        common = common_cases(references, diagnostics)
        ranks = compare_cases(references, diagnostics, common, decisions)
        metrics = model_metrics(diagnostics, common, ranks, len(references), "rules")
        write_csv(args.metrics, METRICS_FIELDS, metrics)
    except (ValueError, OSError) as error:
        print(f"Evaluation error: {error}", file=sys.stderr)
        return 1
    print(f"Wrote metrics for {len(diagnostics)} models on {len(common)} common cases: {args.metrics}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
